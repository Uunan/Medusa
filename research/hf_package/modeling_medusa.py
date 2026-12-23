"""HuggingFace PreTrainedModel implementation of Medusa Sem-Fusion.

Loads Gemma 2 + Qwen 3.5 text backbones and the semantic hidden-state router from a SINGLE
`model.safetensors` file and executes the exact Round 4 `sem-fusion` inference algorithm:
  1. Gemma head prefill + l_out-14 semantic routing (reusing Gemma KV cache when Gemma wins)
  2. Donor prefill (capped to donor_max_bytes; skipped on long prompts > donor_max_bytes)
  3. Z-scored entropy-calibrated exact UTF-8 cross-tokenizer prefix probability fusion
"""
import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
from transformers import (
    Gemma2Config,
    Gemma2ForCausalLM,
    PreTrainedModel,
    Qwen3_5ForCausalLM,
    Qwen3_5TextConfig,
)
from transformers.modeling_outputs import CausalLMOutputWithPast

from .configuration_medusa import MedusaSemFusionConfig


class SemanticRouterHead(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(hidden_size, dtype=torch.float32))
        self.register_buffer("weights", torch.zeros(hidden_size, dtype=torch.float32))

    def technical_prob(self, hidden: torch.Tensor, bias: float) -> float:
        h = hidden.to(dtype=torch.float32, device=self.mean.device)
        z = float(bias + torch.dot(h - self.mean, self.weights).item())
        z = max(-30.0, min(30.0, z))
        return 1.0 / (1.0 + math.exp(-z))


def _is_stop_or_ws(stop: bool, s: str) -> bool:
    return stop or (s.strip() == "")


def _is_donor_stop(stop: bool, s: str, step: int) -> bool:
    t = s.strip()
    return stop or (t == "") or (step > 0 and all(ch == "`" for ch in t))


def _clean_piece(raw: str, step: int) -> str:
    if step == 0:
        return raw.lstrip(" \t\n\r`")
    return raw


def prefix_compat(rec: str, don: str) -> float:
    if not rec or not don:
        return 0.0
    rl = rec.lower()
    dl = don.lower()
    if rl == dl or dl.startswith(rl):
        return 1.0
    if rl.startswith(dl):
        return max(0.25, min(1.0, len(dl) / len(rl)))
    return 0.0


def adaptive_beta(
    rec_ent: float,
    don_ent: float,
    rec_p1: float,
    don_p1: float,
    rec_stats: Tuple[float, float],
    don_stats: Tuple[float, float],
    max_beta: float,
) -> float:
    if max_beta <= 0.0 or rec_p1 >= 0.97:
        return 0.0
    zr = (rec_ent - rec_stats[0]) / max(rec_stats[1], 0.1)
    zd = (don_ent - don_stats[0]) / max(don_stats[1], 0.1)
    advantage = 1.0 / (1.0 + math.exp(-(zr - zd) * 1.2))
    unc = max(0.0, min(1.0, 1.0 - rec_p1))
    don_conf = max(0.0, min(1.0, don_p1))
    gate = max(0.0, min(1.0, unc * 2.2)) * (0.35 + 0.65 * don_conf)
    return max(0.0, min(max_beta, max_beta * advantage * gate))


def _top_distribution(logits_1d: torch.Tensor, k: int) -> Tuple[List[Tuple[int, float]], float]:
    l = logits_1d.to(dtype=torch.float64)
    l = l - l.max()
    log_probs = torch.log_softmax(l, dim=-1)
    probs = torch.exp(log_probs)
    ent = float(-(probs * log_probs).sum().item())
    ent = max(0.0, ent)
    k = min(k, l.numel())
    vals, ids = torch.topk(probs, k=k)
    return [(int(i), float(p)) for i, p in zip(ids.tolist(), vals.tolist())], ent


def _fuse_candidates(
    rec_cands: List[Tuple[int, float, bool, str]],
    don_cands: List[Tuple[int, float, bool, str]],
    step: int,
    beta: float,
    eps: float,
) -> int:
    default_id = -1 if rec_cands[0][2] else rec_cands[0][0]
    if beta <= 1e-6:
        return default_id
    don_stop_mass = sum(p for _, p, stop, text in don_cands if _is_donor_stop(stop, text, step))
    best_id = default_id
    best_score = -1e30
    for cid, prob, stop, text in rec_cands:
        if _is_stop_or_ws(stop, text):
            don_mass = don_stop_mass
        else:
            don_mass = 0.0
            for _, dp, dstop, dtext in don_cands:
                if _is_donor_stop(dstop, dtext, step):
                    continue
                w = prefix_compat(text, dtext)
                if w > 0.0:
                    don_mass += w * dp
        score = (1.0 - beta) * math.log(prob + eps) + beta * math.log(don_mass + eps)
        if score > best_score:
            best_score = score
            best_id = -1 if stop else cid
    return best_id


class MedusaSemFusionForCausalLM(PreTrainedModel):
    config_class = MedusaSemFusionConfig
    _keep_in_fp32_modules = ["router"]
    _no_split_modules = ["Gemma2DecoderLayer", "Qwen3_5DecoderLayer"]
    _tied_weights_keys = {
        "gemma.lm_head.weight": "gemma.model.embed_tokens.weight",
        "qwen.lm_head.weight": "qwen.model.embed_tokens.weight",
    }

    def __init__(self, config: MedusaSemFusionConfig):
        super().__init__(config)
        g_cfg = Gemma2Config(**config.gemma_config)
        q_cfg = Qwen3_5TextConfig(**config.qwen_config)
        self.gemma = Gemma2ForCausalLM(g_cfg)
        self.qwen = Qwen3_5ForCausalLM(q_cfg)
        self.router = SemanticRouterHead(g_cfg.hidden_size)
        self.post_init()

    def _submodel_device(self, is_gemma: bool) -> torch.device:
        sub = self.gemma if is_gemma else self.qwen
        return sub.model.embed_tokens.weight.device

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        use_qwen: bool = False,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        target_device = self._submodel_device(not use_qwen)
        if input_ids.device != target_device:
            input_ids = input_ids.to(target_device)
        if attention_mask is not None and attention_mask.device != target_device:
            attention_mask = attention_mask.to(target_device)
        if use_qwen:
            return self.qwen(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
        return self.gemma(input_ids=input_ids, attention_mask=attention_mask, **kwargs)

    @torch.no_grad()
    def generate_text(
        self,
        prompt: str,
        tokenizer,
        max_new_tokens: int = 240,
        return_details: bool = False,
    ):
        """Run exact Medusa Sem-Fusion (semantic hidden-state routing + UTF-8 prefix fusion)."""
        g_device = self._submodel_device(True)
        q_device = self._submodel_device(False)
        prompt_bytes = len(prompt.encode("utf-8"))
        g_ids = tokenizer.encode_prompt_gemma(prompt)

        # 1. Semantic hidden-state routing via Gemma head (l_out-K)
        if prompt_bytes > self.config.donor_max_bytes or len(g_ids) < 2:
            use_qwen = False
            routing_prob = 0.0
            g_head_past = None
        else:
            head_t = torch.tensor([g_ids[:-1]], dtype=torch.long, device=g_device)
            g_head_out = self.gemma(input_ids=head_t, output_hidden_states=True, use_cache=True)
            layer_slot = min(self.config.router_layer_index + 1, len(g_head_out.hidden_states) - 1)
            h_route = g_head_out.hidden_states[layer_slot][0, -1, :]
            routing_prob = self.router.technical_prob(h_route, self.config.router_bias)
            use_qwen = routing_prob >= 0.5
            g_head_past = g_head_out.past_key_values

        rec_is_gemma = not use_qwen
        rec_model = self.gemma if rec_is_gemma else self.qwen
        don_model = self.qwen if rec_is_gemma else self.gemma
        rec_device = g_device if rec_is_gemma else q_device
        don_device = q_device if rec_is_gemma else g_device
        rec_stats = (
            (self.config.g_ent_mean, self.config.g_ent_std)
            if rec_is_gemma
            else (self.config.q_ent_mean, self.config.q_ent_std)
        )
        don_stats = (
            (self.config.q_ent_mean, self.config.q_ent_std)
            if rec_is_gemma
            else (self.config.g_ent_mean, self.config.g_ent_std)
        )

        # 2. Receiver prefill (reusing Gemma head KV cache when Gemma is chosen)
        if rec_is_gemma and g_head_past is not None:
            last_t = torch.tensor([[g_ids[-1]]], dtype=torch.long, device=rec_device)
            rec_out = rec_model(input_ids=last_t, past_key_values=g_head_past, use_cache=True)
        else:
            r_ids = g_ids if rec_is_gemma else tokenizer.encode_prompt_qwen(prompt)
            rec_out = rec_model(
                input_ids=torch.tensor([r_ids], dtype=torch.long, device=rec_device),
                use_cache=True,
            )
        rec_logits = rec_out.logits[0, -1, :]
        rec_past = rec_out.past_key_values

        # 3. Donor prefill (reusing Gemma head KV cache when Qwen is receiver; skipped on >donor_max_bytes)
        can_fuse = prompt_bytes <= self.config.donor_max_bytes
        don_logits = None
        don_past = None
        if can_fuse:
            if not rec_is_gemma and g_head_past is not None:
                last_t = torch.tensor([[g_ids[-1]]], dtype=torch.long, device=don_device)
                don_out = don_model(input_ids=last_t, past_key_values=g_head_past, use_cache=True)
            else:
                d_ids = tokenizer.encode_prompt_qwen(prompt) if rec_is_gemma else g_ids
                don_out = don_model(
                    input_ids=torch.tensor([d_ids], dtype=torch.long, device=don_device),
                    use_cache=True,
                )
            don_logits = don_out.logits[0, -1, :]
            don_past = don_out.past_key_values

        def choose_step(step_idx: int, r_log: torch.Tensor, d_log: torch.Tensor, d_past):
            if step_idx == 0:
                top1, _ = _top_distribution(d_log, 1)
                if top1 and top1[0][1] > 0.4 and not tokenizer.is_terminal(not rec_is_gemma, top1[0][0]):
                    piece = tokenizer.decode_piece(not rec_is_gemma, top1[0][0]).strip()
                    if piece and all(ch == "`" for ch in piece):
                        step_d = don_model(
                            input_ids=torch.tensor([[top1[0][0]]], dtype=torch.long, device=don_device),
                            past_key_values=d_past,
                            use_cache=True,
                        )
                        d_log = step_d.logits[0, -1, :]
                        d_past = step_d.past_key_values

            r_pairs, r_ent = _top_distribution(r_log, 32)
            d_pairs, d_ent = _top_distribution(d_log, 64)
            rc = []
            for tid, prob in r_pairs:
                stop = tokenizer.is_terminal(rec_is_gemma, tid)
                txt = "" if stop else _clean_piece(tokenizer.decode_piece(rec_is_gemma, tid), step_idx)
                rc.append((tid, prob, stop, txt))
            dc = []
            for tid, prob in d_pairs:
                stop = tokenizer.is_terminal(not rec_is_gemma, tid)
                txt = "" if stop else _clean_piece(tokenizer.decode_piece(not rec_is_gemma, tid), step_idx)
                dc.append((tid, prob, stop, txt))
            r_p1 = rc[0][1] if rc else 1.0
            d_p1 = dc[0][1] if dc else 0.0
            eff_r_p1 = min(0.35, r_p1) if (step_idx == 0 and rc and not rc[0][2] and rc[0][3] == "") else r_p1
            beta = adaptive_beta(r_ent, d_ent, eff_r_p1, d_p1, rec_stats, don_stats, self.config.max_beta)
            pick = _fuse_candidates(rc, dc, step_idx, beta, self.config.eps)
            return pick, beta, d_log, d_past

        # 4. Autoregressive decoding with confidence-calibrated UTF-8 prefix fusion
        raw_t = int(torch.argmax(rec_logits).item())
        if tokenizer.is_terminal(rec_is_gemma, raw_t):
            raw_t = -1
        changes = 0
        first_beta = 0.0
        fusing = can_fuse and raw_t >= 0
        if fusing:
            tok_id, first_beta, don_logits, don_past = choose_step(0, rec_logits, don_logits, don_past)
            if tok_id != raw_t:
                changes += 1
        else:
            tok_id = raw_t

        gen_ids: List[int] = []
        steps = 0
        while tok_id >= 0 and steps < max_new_tokens:
            piece = tokenizer.decode_piece(rec_is_gemma, tok_id)
            gen_ids.append(tok_id)
            steps += 1
            if steps >= max_new_tokens:
                break
            rec_out = rec_model(
                input_ids=torch.tensor([[tok_id]], dtype=torch.long, device=rec_device),
                past_key_values=rec_past,
                use_cache=True,
            )
            rec_logits = rec_out.logits[0, -1, :]
            rec_past = rec_out.past_key_values
            raw_t = int(torch.argmax(rec_logits).item())
            if tokenizer.is_terminal(rec_is_gemma, raw_t):
                tok_id = -1
                break
            tok_id = raw_t
            if fusing and steps < self.config.max_fuse_steps:
                feed = piece.lstrip("`") if steps == 1 else piece
                if feed:
                    peer_ids = tokenizer.transcode(not rec_is_gemma, feed)
                    if peer_ids is None:
                        fusing = False
                    elif peer_ids:
                        don_out = don_model(
                            input_ids=torch.tensor([peer_ids], dtype=torch.long, device=don_device),
                            past_key_values=don_past,
                            use_cache=True,
                        )
                        don_logits = don_out.logits[0, -1, :]
                        don_past = don_out.past_key_values
                        if tokenizer.is_terminal(not rec_is_gemma, int(torch.argmax(don_logits).item())):
                            fusing = False
                if fusing:
                    new_t, _, don_logits, don_past = choose_step(steps, rec_logits, don_logits, don_past)
                    if new_t != tok_id:
                        changes += 1
                    tok_id = new_t

        text = tokenizer.decode_ids(rec_is_gemma, gen_ids)
        if return_details:
            return {
                "text": text,
                "receiver": "gemma" if rec_is_gemma else "qwen",
                "routing_prob": routing_prob,
                "fusion_beta": first_beta,
                "changes": changes,
                "tokens": steps,
            }
        return text
