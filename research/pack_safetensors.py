"""Stream-package Medusa Sem-Fusion into a single `model.safetensors` + single `tokenizer.json`
HuggingFace-compatible model directory (trust_remote_code=True).

Never modifies source model directories and streams tensor bytes in 16 MiB chunks so peak RAM
stays under ~64 MiB even for an ~8+ GB combined BF16 safetensors file.
"""
import argparse
import glob
import json
import shutil
import struct
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from safetensors import safe_open

CHUNK_BYTES = 16 * 1024 * 1024


def read_safetensors_header(path: Path) -> Tuple[int, Dict]:
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
    data_start = 8 + header_len
    return data_start, header


def collect_sources(
    gemma_dir: Path, qwen_dir: Path, router: Dict
) -> Tuple[List[Tuple[str, str, List[int], int, Tuple]], Dict[str, bytes]]:
    """Return ordered list of tensor entries:
    (out_name, dtype, shape, nbytes, source_spec)
    where source_spec is ("file", Path, file_offset) or ("bytes", key).
    """
    entries = []
    inline_bytes: Dict[str, bytes] = {}

    # 1. Gemma 2 text weights
    g_files = sorted(Path(p) for p in glob.glob(str(gemma_dir / "*.safetensors")))
    assert g_files, f"No safetensors found in {gemma_dir}"
    for p in g_files:
        data_start, hdr = read_safetensors_header(p)
        for k, meta in sorted(hdr.items()):
            if k == "__metadata__":
                continue
            off0, off1 = meta["data_offsets"]
            out_name = f"gemma.{k}"
            entries.append((out_name, meta["dtype"], meta["shape"], off1 - off0, ("file", p, data_start + off0)))

    # 2. Qwen 3.5 text weights (exclude visual & mtp branches)
    q_files = sorted(Path(p) for p in glob.glob(str(qwen_dir / "*.safetensors")))
    assert q_files, f"No safetensors found in {qwen_dir}"
    for p in q_files:
        data_start, hdr = read_safetensors_header(p)
        for k, meta in sorted(hdr.items()):
            if k == "__metadata__":
                continue
            if "visual" in k or "mtp" in k:
                continue
            off0, off1 = meta["data_offsets"]
            if k.startswith("model.language_model."):
                out_name = "qwen.model." + k[len("model.language_model.") :]
            else:
                out_name = f"qwen.{k}"
            entries.append((out_name, meta["dtype"], meta["shape"], off1 - off0, ("file", p, data_start + off0)))

    # 3. Semantic router float32 buffers
    mean_arr = np.asarray(router["mean"], dtype="<f4")
    weights_arr = np.asarray(router["weights"], dtype="<f4")
    assert mean_arr.ndim == 1 and mean_arr.shape == weights_arr.shape
    inline_bytes["router.mean"] = mean_arr.tobytes()
    inline_bytes["router.weights"] = weights_arr.tobytes()
    entries.append(("router.mean", "F32", list(mean_arr.shape), len(inline_bytes["router.mean"]), ("bytes", "router.mean")))
    entries.append(("router.weights", "F32", list(weights_arr.shape), len(inline_bytes["router.weights"]), ("bytes", "router.weights")))

    # Verify uniqueness
    names = [e[0] for e in entries]
    assert len(names) == len(set(names)), "Duplicate tensor names detected!"
    return entries, inline_bytes


def write_streaming_safetensors(
    out_file: Path,
    entries: List[Tuple[str, str, List[int], int, Tuple]],
    inline_bytes: Dict[str, bytes],
    metadata: Dict[str, str],
) -> int:
    header: Dict = {"__metadata__": metadata}
    cursor = 0
    for name, dtype, shape, nbytes, _ in entries:
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [cursor, cursor + nbytes],
        }
        cursor += nbytes

    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    # Pad header with trailing ASCII spaces to 8-byte alignment (safetensors spec recommendation)
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad

    tmp_file = out_file.with_suffix(".safetensors.tmp")
    with tmp_file.open("wb") as dst:
        dst.write(struct.pack("<Q", len(header_bytes)))
        dst.write(header_bytes)
        open_handles: Dict[Path, object] = {}
        try:
            for _, _, _, nbytes, src in entries:
                if src[0] == "bytes":
                    data = inline_bytes[src[1]]
                    assert len(data) == nbytes
                    dst.write(data)
                else:
                    _, src_path, src_off = src
                    fh = open_handles.get(src_path)
                    if fh is None:
                        fh = src_path.open("rb")
                        open_handles[src_path] = fh
                    fh.seek(src_off)
                    rem = nbytes
                    while rem > 0:
                        chunk = fh.read(min(CHUNK_BYTES, rem))
                        if not chunk:
                            raise EOFError(f"Unexpected EOF reading {src_path}")
                        dst.write(chunk)
                        rem -= len(chunk)
        finally:
            for fh in open_handles.values():
                fh.close()
    tmp_file.replace(out_file)
    return 8 + len(header_bytes) + cursor


def build_single_tokenizer(gemma_dir: Path, qwen_dir: Path, out_dir: Path, g_vocab_size: int, q_vocab_size: int):
    g_tok = json.loads((gemma_dir / "tokenizer.json").read_text(encoding="utf-8"))
    q_tok = json.loads((qwen_dir / "tokenizer.json").read_text(encoding="utf-8"))
    g_cfg = json.loads((gemma_dir / "config.json").read_text(encoding="utf-8"))
    q_cfg = json.loads((qwen_dir / "config.json").read_text(encoding="utf-8"))
    q_tc = q_cfg.get("text_config", q_cfg)

    def _to_list(v):
        if v is None:
            return []
        return [int(x) for x in v] if isinstance(v, list) else [int(v)]

    def _find_token_ids(tok_json: Dict, names: Tuple[str, ...]) -> List[int]:
        found = []
        for a in tok_json.get("added_tokens", []):
            if a.get("content") in names and isinstance(a.get("id"), int):
                found.append(a["id"])
        vocab = tok_json.get("model", {}).get("vocab", {})
        if isinstance(vocab, dict):
            for n in names:
                if n in vocab and isinstance(vocab[n], int):
                    found.append(vocab[n])
        return found

    g_eog = sorted(
        set(_to_list(g_cfg.get("eos_token_id")) + _find_token_ids(g_tok, ("<eos>", "<end_of_turn>")))
    )
    q_eog = sorted(
        set(
            _to_list(q_tc.get("eos_token_id", q_cfg.get("eos_token_id")))
            + _find_token_ids(q_tok, ("<|endoftext|>", "<|im_end|>"))
        )
    )

    unified = {
        "format": "medusa_dual_tokenizer_v1",
        "added_tokens": [],
        "gemma_vocab_size": int(g_vocab_size),
        "qwen_vocab_size": int(q_vocab_size),
        "gemma_eog_ids": g_eog,
        "qwen_eog_ids": q_eog,
        "gemma": g_tok,
        "qwen": q_tok,
    }
    (out_dir / "tokenizer.json").write_text(
        json.dumps(unified, separators=(",", ":"), ensure_ascii=False), encoding="utf-8"
    )
    tok_cfg = {
        "tokenizer_class": "MedusaTokenizer",
        "auto_map": {
            "AutoTokenizer": ["tokenization_medusa.MedusaTokenizer", None],
        },
        "bos_token": "<bos>",
        "eos_token": "<eos>",
        "unk_token": "<unk>",
        "pad_token": "<pad>",
        "model_max_length": 4096,
    }
    (out_dir / "tokenizer_config.json").write_text(
        json.dumps(tok_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def pack(
    gemma_dir: Path,
    qwen_dir: Path,
    router_path: Path,
    out_dir: Path,
    max_beta: float = 0.55,
    max_fuse_steps: int = 32,
    donor_max_bytes: int = 4096,
    verify_disagreement: bool = True,
    verify_max_tokens: int = 48,
    length_penalty: float = 0.5,
    model_name: str = "Medusa 5B",
    repo_id: str = "Uunan/Medusa-5B",
):
    out_dir.mkdir(parents=True, exist_ok=True)
    router = json.loads(router_path.read_text(encoding="utf-8"))
    g_cfg = json.loads((gemma_dir / "config.json").read_text(encoding="utf-8"))
    q_raw = json.loads((qwen_dir / "config.json").read_text(encoding="utf-8"))
    q_tc = dict(q_raw.get("text_config", q_raw))
    q_tc.setdefault("tie_word_embeddings", True)

    entries, inline_bytes = collect_sources(gemma_dir, qwen_dir, router)
    out_st = out_dir / "model.safetensors"
    expected_bytes = write_streaming_safetensors(
        out_st,
        entries,
        inline_bytes,
        metadata={
            "format": "pt",
            "medusa_model": model_name,
            "medusa_profile": "sem-fusion",
            "medusa_router_layer": str(router["layer"]),
        },
    )
    actual_bytes = out_st.stat().st_size
    assert actual_bytes == expected_bytes, f"size mismatch: {actual_bytes} != {expected_bytes}"

    build_single_tokenizer(
        gemma_dir,
        qwen_dir,
        out_dir,
        g_vocab_size=int(g_cfg["vocab_size"]),
        q_vocab_size=int(q_tc["vocab_size"]),
    )

    dtype_map = {"BF16": "bfloat16", "F16": "float16", "F32": "float32"}
    inferred_dtype = dtype_map.get(entries[0][1], "bfloat16")
    config = {
        "model_type": "medusa_sem_fusion",
        "architectures": ["MedusaSemFusionForCausalLM"],
        "auto_map": {
            "AutoConfig": "configuration_medusa.MedusaSemFusionConfig",
            "AutoModelForCausalLM": "modeling_medusa.MedusaSemFusionForCausalLM",
        },
        "gemma_config": g_cfg,
        "qwen_config": q_tc,
        "router_layer": router["layer"],
        "router_bias": float(router["bias"]),
        "g_ent_mean": float(router["g_ent_mean"]),
        "g_ent_std": float(router["g_ent_std"]),
        "q_ent_mean": float(router["q_ent_mean"]),
        "q_ent_std": float(router["q_ent_std"]),
        "max_beta": float(max_beta),
        "max_fuse_steps": int(max_fuse_steps),
        "donor_max_bytes": int(donor_max_bytes),
        "eps": 0.005,
        "verify_disagreement": bool(verify_disagreement),
        "verify_max_tokens": int(verify_max_tokens),
        "length_penalty": float(length_penalty),
        "vocab_size": int(g_cfg["vocab_size"]) + int(q_tc["vocab_size"]),
        "hidden_size": int(g_cfg["hidden_size"]),
        "tie_word_embeddings": True,
        "dtype": inferred_dtype,
        "torch_dtype": inferred_dtype,
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    pkg_src = Path(__file__).resolve().parent / "hf_package"
    for fname in ("configuration_medusa.py", "modeling_medusa.py", "tokenization_medusa.py"):
        shutil.copy2(pkg_src / fname, out_dir / fname)

    repo_root = Path(__file__).resolve().parents[1]
    q_license = qwen_dir / "LICENSE"
    if q_license.is_file():
        shutil.copy2(q_license, out_dir / "LICENSE-APACHE-2.0")
    m_license = repo_root / "LICENSE"
    if m_license.is_file():
        shutil.copy2(m_license, out_dir / "LICENSE-MEDUSA-MIT")
    logo_src = repo_root / "medusa.png"
    has_logo = logo_src.is_file()
    if has_logo:
        shutil.copy2(logo_src, out_dir / "medusa.png")

    notice = (
        f"{model_name} — Third-Party Notices and Attribution\n\n"
        "1. Gemma 2 2B IT (google/gemma-2-2b-it)\n"
        "Gemma is provided under and subject to the Gemma Terms of Use found at\n"
        "ai.google.dev/gemma/terms.\n"
        "Use of the Gemma weights included in this distribution is also subject to the\n"
        "Gemma Prohibited Use Policy found at ai.google.dev/gemma/prohibited_use_policy.\n"
        "Built with Gemma.\n\n"
        "2. Qwen 3.5 2B (Qwen/Qwen3.5-2B)\n"
        "Qwen 3.5 2B text weights are licensed under the Apache License, Version 2.0\n"
        "(see LICENSE-APACHE-2.0). Vision and MTP branches were excluded when combining\n"
        "the text weights into this checkpoint.\n\n"
        "3. Medusa Loader Code\n"
        "configuration_medusa.py, modeling_medusa.py, and tokenization_medusa.py are\n"
        "licensed under the MIT License (see LICENSE-MEDUSA-MIT).\n\n"
        "Modification Notice:\n"
        "This distribution combines the weights of Gemma 2 2B IT and Qwen 3.5 2B (text)\n"
        "into a single model.safetensors file and a single tokenizer.json file. This is\n"
        "an independent community release and is not affiliated with or endorsed by\n"
        "Google or Alibaba Cloud / Qwen.\n"
    )
    (out_dir / "NOTICE").write_text(notice, encoding="utf-8")

    total_params = sum(int(np.prod(shape)) for _, _, shape, _, _ in entries)
    params_b = total_params / 1e9
    logo_block = (
        '<div align="center">\n'
        '  <img src="medusa.png" alt="Medusa" width="260" />\n'
        "  <h1>Medusa</h1>\n"
        f"  <p><strong>{model_name}</strong></p>\n"
        "</div>\n\n"
        if has_logo
        else (
            '<div align="center">\n'
            "  <h1>Medusa</h1>\n"
            f"  <p><strong>{model_name}</strong></p>\n"
            "</div>\n\n"
        )
    )
    card = (
        "---\n"
        "library_name: transformers\n"
        "pipeline_tag: text-generation\n"
        "license: gemma\n"
        "license_link: https://ai.google.dev/gemma/terms\n"
        "language:\n"
        "- en\n"
        "- tr\n"
        "- multilingual\n"
        "base_model:\n"
        "- google/gemma-2-2b-it\n"
        "- Qwen/Qwen3.5-2B\n"
        "tags:\n"
        "- medusa\n"
        "- gemma2\n"
        "- qwen3_5\n"
        "- merged\n"
        "- custom_code\n"
        "---\n\n"
        f"{logo_block}"
        f"**{model_name}** combines the weights of **Gemma 2 2B IT** (`google/gemma-2-2b-it`) "
        "and **Qwen 3.5 2B** (`Qwen/Qwen3.5-2B`, text backbone) into a single `model.safetensors` "
        "checkpoint and a single `tokenizer.json` file.\n\n"
        "## Model Details\n\n"
        "| Property | Value |\n"
        "|---|---|\n"
        f"| Model Name | {model_name} |\n"
        f"| Parameters | ~{params_b:.2f}B (`{total_params:,}`) |\n"
        f"| Precision | `{inferred_dtype}` |\n"
        "| Format | Single `model.safetensors` + Single `tokenizer.json` |\n"
        "| Combined Base Models | `google/gemma-2-2b-it` + `Qwen/Qwen3.5-2B` (text) |\n"
        "| Languages | Multilingual (including English and Turkish) |\n\n"
        "## Quick Start\n\n"
        "```bash\n"
        "pip install -U torch transformers safetensors tokenizers accelerate\n"
        "```\n\n"
        "```python\n"
        "import torch\n"
        "from transformers import AutoModelForCausalLM, AutoTokenizer\n\n"
        f'model_id = "{repo_id}"\n'
        "tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)\n"
        "model = AutoModelForCausalLM.from_pretrained(\n"
        "    model_id,\n"
        "    trust_remote_code=True,\n"
        "    dtype=torch.bfloat16,\n"
        '    device_map="auto",\n'
        ")\n\n"
        'print(model.generate_text("Explain recursion with a short Python example.", tokenizer))\n'
        "```\n\n"
        "> **Note:** Because this package uses a custom Hugging Face loader (`modeling_medusa.py` "
        "and `tokenization_medusa.py`), `trust_remote_code=True` is required. At least ~10 GB of "
        "GPU VRAM or system RAM is recommended for `bfloat16` inference.\n\n"
        "## License & Legal Notices\n\n"
        "- **Built with Gemma:** The Gemma 2 2B IT weights included in this model are provided under "
        "and subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms) and the "
        "[Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy). "
        "By downloading or using this model, you agree to comply with those terms and restrictions.\n"
        "- **Qwen 3.5 2B:** The Qwen 3.5 2B text weights are licensed under the "
        "[Apache License 2.0](LICENSE-APACHE-2.0).\n"
        "- **Medusa Loader Code:** The custom packaging and loader files (`*_medusa.py`) are "
        "licensed under the [MIT License](LICENSE-MEDUSA-MIT).\n"
        "- **Attribution & Disclaimer:** This repository combines the original text weights of "
        "`google/gemma-2-2b-it` and `Qwen/Qwen3.5-2B` into a single package (see [NOTICE](NOTICE)). "
        "This is an independent community release and is not affiliated with or endorsed by Google "
        "or Alibaba Cloud / Qwen.\n"
    )
    (out_dir / "README.md").write_text(card, encoding="utf-8")

    # Integrity verification via safetensors.safe_open
    with safe_open(str(out_st), framework="pt") as f:
        keys = set(f.keys())
        assert len(keys) == len(entries), f"key count mismatch: {len(keys)} != {len(entries)}"
        assert "router.mean" in keys and "router.weights" in keys
        rm = f.get_tensor("router.mean").numpy()
        rw = f.get_tensor("router.weights").numpy()
        assert np.allclose(rm, np.asarray(router["mean"], dtype=np.float32))
        assert np.allclose(rw, np.asarray(router["weights"], dtype=np.float32))

    return {
        "out_dir": str(out_dir),
        "model_name": model_name,
        "safetensors_file": str(out_st),
        "safetensors_bytes": actual_bytes,
        "tensor_count": len(entries),
        "total_params": total_params,
        "tokenizer_file": str(out_dir / "tokenizer.json"),
        "tokenizer_bytes": (out_dir / "tokenizer.json").stat().st_size,
    }


def main():
    ap = argparse.ArgumentParser(description="Package Medusa into a single model.safetensors + single tokenizer.json")
    ap.add_argument("--gemma-dir", type=Path, default=Path("gemma-2-2b-it"))
    ap.add_argument("--qwen-dir", type=Path, default=Path("qwen3.5-2b"))
    ap.add_argument("--router", type=Path, default=Path(".local/semantic-router.json"))
    ap.add_argument("--out", type=Path, default=Path(".local/medusa-5b"))
    ap.add_argument("--model-name", type=str, default="Medusa 5B")
    ap.add_argument("--repo-id", type=str, default="Uunan/Medusa-5B")
    ap.add_argument("--max-beta", type=float, default=0.55)
    ap.add_argument("--max-fuse-steps", type=int, default=32)
    ap.add_argument("--donor-max-bytes", type=int, default=4096)
    ap.add_argument("--verify-max-tokens", type=int, default=48)
    ap.add_argument("--length-penalty", type=float, default=0.5)
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()
    info = pack(
        args.gemma_dir,
        args.qwen_dir,
        args.router,
        args.out,
        max_beta=args.max_beta,
        max_fuse_steps=args.max_fuse_steps,
        donor_max_bytes=args.donor_max_bytes,
        verify_disagreement=not args.no_verify,
        verify_max_tokens=args.verify_max_tokens,
        length_penalty=args.length_penalty,
        model_name=args.model_name,
        repo_id=args.repo_id,
    )
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
