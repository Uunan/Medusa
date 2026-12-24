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


def _strip_outer_inline_code(text: str) -> str:
    s = text.strip()
    if len(s) >= 2 and s.startswith("`") and s.endswith("`") and not s.startswith("```") and "\n" not in s:
        return s[1:-1].strip()
    return text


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
    def _rollout_greedy(
        self,
        is_gemma: bool,
        init_logits: torch.Tensor,
        init_past,
        tokenizer,
        limit: int,
    ):
        """Greedily decode up to `limit` tokens from an existing prefilled KV cache."""
        sub = self.gemma if is_gemma else self.qwen
        dev = self._submodel_device(is_gemma)
        gen_ids: List[int] = []
        past = init_past
        tok_id = int(torch.argmax(init_logits).item())
        if tokenizer.is_terminal(is_gemma, tok_id):
            return gen_ids, True, past, -1, ""

        finished = False
        while len(gen_ids) < limit:
            gen_ids.append(tok_id)
            out = sub(
                input_ids=torch.tensor([[tok_id]], dtype=torch.long, device=dev),
                past_key_values=past,
                use_cache=True,
            )
            past = out.past_key_values
            nxt = int(torch.argmax(out.logits[0, -1, :]).item())
            if tokenizer.is_terminal(is_gemma, nxt):
                finished = True
                tok_id = -1
                break
            tok_id = nxt

        text = tokenizer.decode_ids(is_gemma, gen_ids)
        return gen_ids, finished, past, tok_id, text

    @torch.no_grad()
    def _score_candidate(
        self,
        is_gemma: bool,
        prompt_ids: List[int],
        cand_text: str,
        include_eog: bool,
        tokenizer,
    ) -> float:
        """Compute scale-balanced log-likelihood of `cand_text` under one backbone (single parallel pass).

        Clamps per-token log-probabilities at -8.0 nats to neutralize Gemma-2's logit softcapping (30.0)
        vs Qwen-3.5's uncapped logits, uses smoothed UTF-8 byte normalization (n_bytes + 4)^alpha to
        avoid penalizing 1-byte answers, and adds a worst-token term to catch boilerplate-diluted errors.
        """
        if not cand_text or not cand_text.strip():
            return -1e9
        tok = tokenizer.gemma_tok if is_gemma else tokenizer.qwen_tok
        cand_ids = tok.encode(cand_text, add_special_tokens=False).ids
        if not cand_ids:
            return -1e9

        sub = self.gemma if is_gemma else self.qwen
        dev = self._submodel_device(is_gemma)
        full_ids = prompt_ids + cand_ids
        out = sub(input_ids=torch.tensor([full_ids], dtype=torch.long, device=dev), use_cache=False)
        logits = out.logits[0]
        p_len = len(prompt_ids)
        c_len = len(cand_ids)

        pred = logits[p_len - 1 : p_len - 1 + c_len, :].to(dtype=torch.float64)
        log_probs = torch.log_softmax(pred, dim=-1)
        idx = torch.tensor(cand_ids, dtype=torch.long, device=pred.device)
        tok_lps = log_probs[torch.arange(c_len, device=pred.device), idx]
        clamped = torch.clamp(tok_lps, min=-8.0)
        total_ll = float(clamped.sum().item())
        worst_lp = float(clamped.min().item())

        if include_eog:
            eog_set = tokenizer.gemma_eog_ids if is_gemma else tokenizer.qwen_eog_ids
            end_lp = torch.log_softmax(logits[p_len + c_len - 1, :].to(dtype=torch.float64), dim=-1)
            valid_eog = [i for i in sorted(eog_set) if 0 <= i < end_lp.numel()]
            if valid_eog:
                eog_val = max(-8.0, float(torch.logsumexp(end_lp[valid_eog], dim=-1).item()))
                total_ll += eog_val
                worst_lp = min(worst_lp, eog_val)

        alpha = max(0.0, float(getattr(self.config, "length_penalty", 0.5)))
        if alpha == 0.0:
            return total_ll
        n_bytes = len(cand_text.encode("utf-8"))
        denom = (n_bytes + 4.0) ** alpha
        return (total_ll / denom) + 0.25 * worst_lp

    @torch.no_grad()
    def generate_text(
        self,
        prompt: str,
        tokenizer,
        max_new_tokens: int = 240,
        return_details: bool = False,
    ):
        """Run Medusa Sem-Fusion with EOG-safe UTF-8 prefix fusion and mutual cross-verification."""
        g_device = self._submodel_device(True)
        q_device = self._submodel_device(False)
        prompt_bytes = len(prompt.encode("utf-8"))
        g_ids = tokenizer.encode_prompt_gemma(prompt)
        can_fuse = prompt_bytes <= self.config.donor_max_bytes and len(g_ids) >= 2

        # 1. Gemma head prefill + semantic routing (l_out-K)
        if not can_fuse:
            use_qwen = False
            routing_prob = 0.0
            g_out = self.gemma(
                input_ids=torch.tensor([g_ids], dtype=torch.long, device=g_device),
                use_cache=True,
            )
            g_logits = g_out.logits[0, -1, :]
            g_past = g_out.past_key_values
            q_ids = None
            q_logits = None
            q_past = None
        else:
            head_t = torch.tensor([g_ids[:-1]], dtype=torch.long, device=g_device)
            g_head_out = self.gemma(input_ids=head_t, output_hidden_states=True, use_cache=True)
            layer_slot = min(self.config.router_layer_index + 1, len(g_head_out.hidden_states) - 1)
            h_route = g_head_out.hidden_states[layer_slot][0, -1, :]
            routing_prob = self.router.technical_prob(h_route, self.config.router_bias)
            use_qwen = routing_prob >= 0.5

            # Finish Gemma's final prompt token reusing head KV cache
            g_last = torch.tensor([[g_ids[-1]]], dtype=torch.long, device=g_device)
            g_out = self.gemma(input_ids=g_last, past_key_values=g_head_out.past_key_values, use_cache=True)
            g_logits = g_out.logits[0, -1, :]
            g_past = g_out.past_key_values

            # Prefill Qwen backbone
            q_ids = tokenizer.encode_prompt_qwen(prompt)
            q_out = self.qwen(
                input_ids=torch.tensor([q_ids], dtype=torch.long, device=q_device),
                use_cache=True,
            )
            q_logits = q_out.logits[0, -1, :]
            q_past = q_out.past_key_values

        # 2. Mutual Cross-Verification Path (default ON when both backbones are active):
        #    Rolls out both backbones up to `verify_max_tokens` so even mid-answer disagreements
        #    (e.g. "1990" vs "1920" or "[2, 4, 6]" vs "[0, 2, 4]") are caught and jointly scored.
        verify_enabled = bool(getattr(self.config, "verify_disagreement", True))
        if can_fuse and verify_enabled and max_new_tokens > 0:
            v_lim = max(1, min(max_new_tokens, int(getattr(self.config, "verify_max_tokens", 48))))
            g_gen_ids, g_done, g_end_past, g_next_tok, g_raw = self._rollout_greedy(
                True, g_logits, g_past, tokenizer, v_lim
            )
            q_gen_ids, q_done, q_end_past, q_next_tok, q_raw = self._rollout_greedy(
                False, q_logits, q_past, tokenizer, v_lim
            )

            # Strip stray inline markdown backticks when the peer answered without backticks
            g_cand = _strip_outer_inline_code(g_raw) if not q_raw.strip().startswith("`") else g_raw
            q_cand = _strip_outer_inline_code(q_raw) if not g_raw.strip().startswith("`") else q_raw

            w_q = 0.38 + 0.16 * routing_prob
            w_g = 1.0 - w_q

            if g_cand.strip().lower() == q_cand.strip().lower() and g_cand.strip():
                pick_qwen = use_qwen if (g_cand == g_raw and q_cand == q_raw) else (q_cand == q_raw)
                score_g_cand = 0.0
                score_q_cand = 0.0
                verified = False
            else:
                include_eog = g_done and q_done
                s_gg = self._score_candidate(True, g_ids, g_cand, include_eog, tokenizer)
                s_qg = self._score_candidate(False, q_ids, g_cand, include_eog, tokenizer)
                s_gq = self._score_candidate(True, g_ids, q_cand, include_eog, tokenizer)
                s_qq = self._score_candidate(False, q_ids, q_cand, include_eog, tokenizer)
                score_g_cand = w_g * s_gg + w_q * s_qg
                score_q_cand = w_g * s_gq + w_q * s_qq
                pick_qwen = score_q_cand > score_g_cand
                verified = True

            win_is_gemma = not pick_qwen
            win_ids = list(g_gen_ids if win_is_gemma else q_gen_ids)
            win_done = g_done if win_is_gemma else q_done
            win_past = g_end_past if win_is_gemma else q_end_past
            win_next = g_next_tok if win_is_gemma else q_next_tok
            win_raw = g_raw if win_is_gemma else q_raw
            win_cand = g_cand if win_is_gemma else q_cand

            # Seamlessly continue if winning answer is longer than verify_max_tokens
            if not win_done and win_next >= 0 and len(win_ids) < max_new_tokens:
                sub = self.gemma if win_is_gemma else self.qwen
                dev = self._submodel_device(win_is_gemma)
                cur = win_next
                while cur >= 0 and len(win_ids) < max_new_tokens:
                    win_ids.append(cur)
                    if len(win_ids) >= max_new_tokens:
                        break
                    step_out = sub(
                        input_ids=torch.tensor([[cur]], dtype=torch.long, device=dev),
                        past_key_values=win_past,
                        use_cache=True,
                    )
                    win_past = step_out.past_key_values
                    nxt = int(torch.argmax(step_out.logits[0, -1, :]).item())
                    cur = -1 if tokenizer.is_terminal(win_is_gemma, nxt) else nxt
                text = tokenizer.decode_ids(win_is_gemma, win_ids)
            else:
                text = win_cand if win_cand != win_raw else win_raw

            changed = int((pick_qwen != use_qwen) or (win_cand != win_raw))
            if return_details:
                return {
                    "text": text,
                    "receiver": "gemma" if win_is_gemma else "qwen",
                    "routing_prob": routing_prob,
                    "fusion_beta": 0.0,
                    "changes": changed,
                    "tokens": len(win_ids),
                    "mode": "cross_verify" if verified else "dual_agree",
                    "verified": verified,
                    "score_gemma_cand": score_g_cand,
                    "score_qwen_cand": score_q_cand,
                }
            return text

        # 3B. Fast Path (Step-0 Agreement or single-backbone fallback) with EOG-safe UTF-8 prefix fusion
        rec_is_gemma = not use_qwen
        rec_model = self.gemma if rec_is_gemma else self.qwen
        don_model = self.qwen if rec_is_gemma else self.gemma
        rec_device = g_device if rec_is_gemma else q_device
        don_device = q_device if rec_is_gemma else g_device
        rec_logits = g_logits if rec_is_gemma else q_logits
        rec_past = g_past if rec_is_gemma else q_past
        don_logits = q_logits if rec_is_gemma else g_logits
        don_past = q_past if rec_is_gemma else g_past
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

        # 4. Autoregressive decoding with EOG-safe UTF-8 prefix fusion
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
                don_wants_stop = False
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
                        don_wants_stop = tokenizer.is_terminal(
                            not rec_is_gemma, int(torch.argmax(don_logits).item())
                        )
                if fusing:
                    new_t, _, don_logits, don_past = choose_step(steps, rec_logits, don_logits, don_past)
                    if new_t != tok_id:
                        changes += 1
                    tok_id = new_t
                    if don_wants_stop:
                        fusing = False

        text = tokenizer.decode_ids(rec_is_gemma, gen_ids)
        if return_details:
            return {
                "text": text,
                "receiver": "gemma" if rec_is_gemma else "qwen",
                "routing_prob": routing_prob,
                "fusion_beta": first_beta,
                "changes": changes,
                "tokens": steps,
                "mode": "agree_fusion",
                "verified": False,
            }
        return text
