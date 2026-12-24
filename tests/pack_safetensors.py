"""End-to-end test for Medusa single-safetensors + single-tokenizer packaging.

Builds a tiny synthetic Gemma2 + Qwen3.5 + semantic router directory, packs it via
`research/pack_safetensors.py`, verifies that ONLY ONE `model.safetensors` and ONLY ONE
`tokenizer.json` exist, loads via `AutoTokenizer.from_pretrained(..., trust_remote_code=True)`
and `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)`, and exercises BOTH
routing branches + UTF-8 cross-tokenizer prefix fusion.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Gemma2Config,
    Gemma2ForCausalLM,
    Qwen3_5ForCausalLM,
    Qwen3_5TextConfig,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
from pack_safetensors import pack


def make_tiny_tokenizer(vocab_words):
    vocab = {w: i for i, w in enumerate(vocab_words)}
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    return tok


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        g_dir = root / "gemma"
        q_dir = root / "qwen"
        out_dir = root / "medusa-pkg"
        g_dir.mkdir()
        q_dir.mkdir()

        g_words = [
            "<pad>", "<eos>", "<bos>", "<unk>", "<start_of_turn>", "<end_of_turn>",
            "user", "model", "hello", "world", "rust", "code", "x", "+", "y", "42",
        ]
        q_words = [
            "<pad>", "<unk>", "<|im_start|>", "<|im_end|>", "<|endoftext|>",
            "user", "assistant", "<think>", "</think>", "hello", "world", "rust", "code", "x", "+", "y", "42",
        ]
        # Pad vocabs to 32 tokens
        while len(g_words) < 32:
            g_words.append(f"gtok{len(g_words)}")
        while len(q_words) < 32:
            q_words.append(f"qtok{len(q_words)}")

        make_tiny_tokenizer(g_words).save(str(g_dir / "tokenizer.json"))
        make_tiny_tokenizer(q_words).save(str(q_dir / "tokenizer.json"))

        g_cfg = Gemma2Config(
            vocab_size=32,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            eos_token_id=1,
            bos_token_id=2,
        )
        q_cfg = Qwen3_5TextConfig(
            vocab_size=32,
            hidden_size=24,
            intermediate_size=48,
            num_hidden_layers=4,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=12,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            linear_key_head_dim=12,
            linear_value_head_dim=12,
            linear_conv_kernel_dim=4,
            layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            eos_token_id=3,
            tie_word_embeddings=True,
        )
        (g_dir / "config.json").write_text(json.dumps(g_cfg.to_dict()), encoding="utf-8")
        (q_dir / "config.json").write_text(json.dumps({"text_config": q_cfg.to_dict()}), encoding="utf-8")

        torch.manual_seed(7)
        gm = Gemma2ForCausalLM(g_cfg)
        qm = Qwen3_5ForCausalLM(q_cfg)
        g_sd = {k: v.contiguous() for k, v in gm.state_dict().items() if k != "lm_head.weight"}
        # Mirror real qwen3.5-2b key layout (`model.language_model.*`) + dummy visual/mtp keys to ensure exclusion
        q_sd = {
            ("model.language_model." + k[len("model.") :]): v.contiguous()
            for k, v in qm.state_dict().items()
            if k != "lm_head.weight"
        }
        q_sd["model.visual.dummy"] = torch.zeros(4)
        q_sd["mtp.dummy"] = torch.zeros(4)
        save_file(g_sd, str(g_dir / "model.safetensors"))
        save_file(q_sd, str(q_dir / "model.safetensors"))

        router_path = root / "router.json"
        router_obj = {
            "layer": "l_out-1",
            "mean": np.zeros(32, dtype=np.float32).tolist(),
            "weights": np.zeros(32, dtype=np.float32).tolist(),
            "bias": -5.0,  # Forces Gemma routing initially
            "g_ent_mean": 1.0,
            "g_ent_std": 0.5,
            "q_ent_mean": 1.0,
            "q_ent_std": 0.5,
        }
        router_path.write_text(json.dumps(router_obj), encoding="utf-8")

        info = pack(g_dir, q_dir, router_path, out_dir)
        assert [p.name for p in out_dir.glob("*.safetensors")] == ["model.safetensors"]
        assert sorted(p.name for p in out_dir.glob("*tokenizer*.json")) == [
            "tokenizer.json",
            "tokenizer_config.json",
        ]
        assert not (out_dir / "tokenizers").exists()
        assert (out_dir / "NOTICE").is_file()
        assert "Gemma Terms of Use" in (out_dir / "NOTICE").read_text(encoding="utf-8")
        card_text = (out_dir / "README.md").read_text(encoding="utf-8")
        assert "license: gemma" in card_text and "<h1>Medusa</h1>" in card_text and "Medusa 5B" in card_text
        assert (out_dir / "medusa.png").is_file()
        assert info["tensor_count"] == len(g_sd) + (len(q_sd) - 2) + 2

        tok = AutoTokenizer.from_pretrained(str(out_dir), trust_remote_code=True)
        model, load_info = AutoModelForCausalLM.from_pretrained(
            str(out_dir), trust_remote_code=True, output_loading_info=True
        )
        assert not load_info["missing_keys"], f"missing keys: {load_info['missing_keys']}"
        assert not load_info["unexpected_keys"], f"unexpected keys: {load_info['unexpected_keys']}"
        model.eval()

        # Verify bit-exact weights and tied lm_head storage
        assert model.gemma.lm_head.weight.data_ptr() == model.gemma.model.embed_tokens.weight.data_ptr()
        assert model.qwen.lm_head.weight.data_ptr() == model.qwen.model.embed_tokens.weight.data_ptr()
        for k, v in gm.state_dict().items():
            assert torch.equal(model.gemma.state_dict()[k], v), f"Gemma weight mismatch on {k}"
        for k, v in qm.state_dict().items():
            assert torch.equal(model.qwen.state_dict()[k], v), f"Qwen weight mismatch on {k}"

        # Verify unified tokenizer interface, dynamic EOG detection & disjoint decode
        assert tok.vocab_size == 64
        assert tok.gemma_eog_ids == {1, 5}, f"unexpected gemma_eog_ids: {tok.gemma_eog_ids}"
        assert tok.qwen_eog_ids == {3, 4}, f"unexpected qwen_eog_ids: {tok.qwen_eog_ids}"
        assert tok.decode([8, 9]) == "hello world"
        assert tok.decode([32 + 9, 32 + 10]) == "hello world"

        # 1. Verify _score_candidate exact mathematical parity vs step-by-step log-probs (zero off-by-one)
        g_prompt_ids = tok.encode_prompt_gemma("hello world")
        cand = "rust code"
        cand_ids = tok.gemma_tok.encode(cand, add_special_tokens=False).ids
        orig_lp = model.config.length_penalty
        model.config.length_penalty = 0.0
        par_ll = model._score_candidate(True, g_prompt_ids, cand, include_eog=True, tokenizer=tok)
        model.config.length_penalty = orig_lp
        with torch.no_grad():
            seq = list(g_prompt_ids)
            ref_ll = 0.0
            for cid in cand_ids:
                out = model.gemma(input_ids=torch.tensor([seq], dtype=torch.long), use_cache=False)
                ref_ll += float(torch.log_softmax(out.logits[0, -1, :].to(torch.float64), dim=-1)[cid].item())
                seq.append(cid)
            out = model.gemma(input_ids=torch.tensor([seq], dtype=torch.long), use_cache=False)
            eog_lp = torch.log_softmax(out.logits[0, -1, :].to(torch.float64), dim=-1)
            ref_ll += float(torch.logsumexp(eog_lp[sorted(tok.gemma_eog_ids)], dim=-1).item())
        assert abs(par_ll - ref_ll) < 1e-4, f"scoring parity mismatch: {par_ll} vs {ref_ll}"

        # 2. Verify inline backtick stripping helper preserves fenced blocks
        from hf_package.modeling_medusa import _strip_outer_inline_code
        assert _strip_outer_inline_code("`(x + y) / 2`") == "(x + y) / 2"
        fenced = "```rust\nlet x = 1;\n```"
        assert _strip_outer_inline_code(fenced) == fenced

        # 3. Test default Mutual Cross-Verification (verify_disagreement=True) + seamless continuation
        model.config.verify_max_tokens = 2
        res_mv = model.generate_text("hello world", tok, max_new_tokens=5, return_details=True)
        assert res_mv["mode"] in ("cross_verify", "dual_agree")
        assert res_mv["tokens"] <= 5 and isinstance(res_mv["text"], str)

        # 4. Test prefix-fusion mode (verify_disagreement=False) on BOTH Gemma & Qwen branches
        model.config.verify_disagreement = False
        res_g = model.generate_text("hello world", tok, max_new_tokens=5, return_details=True)
        assert res_g["receiver"] == "gemma" and res_g["routing_prob"] < 0.1 and res_g["mode"] == "agree_fusion"
        model.config.router_bias = 5.0
        res_q = model.generate_text("rust code x + y", tok, max_new_tokens=5, return_details=True)
        assert res_q["receiver"] == "qwen" and res_q["routing_prob"] > 0.9 and res_q["mode"] == "agree_fusion"
        model.config.verify_disagreement = True
        model.config.router_bias = -5.0

        # 5. Long prompt (> donor_max_bytes) routes directly to Gemma without donor
        model.config.donor_max_bytes = 64
        long_prompt = "hello world " * 20
        res_long = model.generate_text(long_prompt, tok, max_new_tokens=3, return_details=True)
        assert res_long["receiver"] == "gemma" and not res_long["verified"] and res_long["fusion_beta"] == 0.0

        # 6. Verify save_pretrained preserves single tokenizer.json
        re_dir = root / "resaved_tok"
        tok.save_pretrained(str(re_dir))
        assert (re_dir / "tokenizer.json").is_file()

        print("pack_safetensors.py E2E OK:", res_mv, "|", res_g, "|", res_q)


if __name__ == "__main__":
    main()
