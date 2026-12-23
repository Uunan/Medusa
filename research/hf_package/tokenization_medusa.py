"""Unified single-file tokenizer for Medusa Sem-Fusion.

Reads a single `tokenizer.json` that embeds both fast Rust sub-tokenizers (`gemma` and `qwen`)
and exposes a single unified HuggingFace tokenizer interface using a disjoint virtual ID space:
  - [0, gemma_vocab_size)                     -> Gemma token IDs
  - [gemma_vocab_size, gemma_vocab_size+qwen) -> Qwen token IDs
"""
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from tokenizers import Tokenizer
from transformers import PreTrainedTokenizer


class MedusaTokenizer(PreTrainedTokenizer):
    vocab_files_names = {"vocab_file": "tokenizer.json"}
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(self, vocab_file: str, **kwargs):
        self._tokenizer_file = vocab_file
        payload = json.loads(Path(vocab_file).read_text(encoding="utf-8"))
        if payload.get("format") != "medusa_dual_tokenizer_v1":
            raise ValueError(f"Unsupported Medusa tokenizer format: {payload.get('format')!r}")

        self._raw_payload = payload
        self.gemma_tok = Tokenizer.from_str(json.dumps(payload["gemma"]))
        self.qwen_tok = Tokenizer.from_str(json.dumps(payload["qwen"]))

        self.gemma_vocab_size = int(payload["gemma_vocab_size"])
        self.qwen_vocab_size = int(payload["qwen_vocab_size"])
        self.gemma_eog_ids = set(int(x) for x in payload.get("gemma_eog_ids", [1, 107]))
        self.qwen_eog_ids = set(int(x) for x in payload.get("qwen_eog_ids", [248046, 248044]))

        # Cache decoded token strings lazily for fast cross-tokenizer prefix fusion.
        self._gemma_piece_cache: Dict[int, str] = {}
        self._qwen_piece_cache: Dict[int, str] = {}

        # Build lightweight unified token<->id view for PreTrainedTokenizerBase compatibility.
        self._gemma_vocab = self.gemma_tok.get_vocab()
        self._gemma_id_to_tok = {i: t for t, i in self._gemma_vocab.items()}
        self._qwen_vocab = self.qwen_tok.get_vocab()
        self._qwen_id_to_tok = {i: t for t, i in self._qwen_vocab.items()}

        kwargs.setdefault("bos_token", "<bos>")
        kwargs.setdefault("eos_token", "<eos>")
        kwargs.setdefault("unk_token", "<unk>")
        kwargs.setdefault("pad_token", "<pad>")
        super().__init__(**kwargs)

    @property
    def vocab_size(self) -> int:
        return self.gemma_vocab_size + self.qwen_vocab_size

    def get_vocab(self) -> Dict[str, int]:
        vocab = dict(self._gemma_vocab)
        offset = self.gemma_vocab_size
        for tok, idx in self._qwen_vocab.items():
            key = tok if tok not in vocab else f"<qwen:{tok}>"
            vocab[key] = offset + idx
        return vocab

    def _tokenize(self, text: str, **kwargs) -> List[str]:
        return self.gemma_tok.encode(text, add_special_tokens=False).tokens

    def _convert_token_to_id(self, token: str) -> int:
        if token in self._gemma_vocab:
            return self._gemma_vocab[token]
        if token.startswith("<qwen:") and token.endswith(">"):
            inner = token[6:-1]
            if inner in self._qwen_vocab:
                return self.gemma_vocab_size + self._qwen_vocab[inner]
        return self._gemma_vocab.get(self.unk_token, 0)

    def _convert_id_to_token(self, index: int) -> str:
        if index < self.gemma_vocab_size:
            return self._gemma_id_to_tok.get(index, self.unk_token)
        q_idx = index - self.gemma_vocab_size
        return self._qwen_id_to_tok.get(q_idx, self.unk_token)

    def convert_tokens_to_string(self, tokens: List[str]) -> str:
        ids = [self._convert_token_to_id(t) for t in tokens]
        return self.decode(ids, skip_special_tokens=True)

    def decode(self, token_ids, skip_special_tokens: bool = False, **kwargs) -> str:
        if hasattr(token_ids, "tolist"):
            token_ids = token_ids.tolist()
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        if not token_ids:
            return ""
        # Partition seamlessly by disjoint virtual ID range.
        if all(int(i) >= self.gemma_vocab_size for i in token_ids):
            q_ids = [int(i) - self.gemma_vocab_size for i in token_ids]
            return self.qwen_tok.decode(q_ids, skip_special_tokens=skip_special_tokens)
        if all(int(i) < self.gemma_vocab_size for i in token_ids):
            g_ids = [int(i) for i in token_ids]
            return self.gemma_tok.decode(g_ids, skip_special_tokens=skip_special_tokens)
        out = []
        for raw_id in token_ids:
            i = int(raw_id)
            if i < self.gemma_vocab_size:
                out.append(self.gemma_tok.decode([i], skip_special_tokens=skip_special_tokens))
            else:
                out.append(self.qwen_tok.decode([i - self.gemma_vocab_size], skip_special_tokens=skip_special_tokens))
        return "".join(out)

    # --- Medusa Sem-Fusion native dual-backbone helpers ---

    def format_prompt_gemma(self, prompt: str) -> str:
        return f"<bos><start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n"

    def format_prompt_qwen(self, prompt: str) -> str:
        return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def encode_prompt_gemma(self, prompt: str) -> List[int]:
        return self.gemma_tok.encode(self.format_prompt_gemma(prompt), add_special_tokens=False).ids

    def encode_prompt_qwen(self, prompt: str) -> List[int]:
        return self.qwen_tok.encode(self.format_prompt_qwen(prompt), add_special_tokens=False).ids

    def decode_piece(self, is_gemma: bool, token_id: int) -> str:
        cache = self._gemma_piece_cache if is_gemma else self._qwen_piece_cache
        if token_id in cache:
            return cache[token_id]
        tok = self.gemma_tok if is_gemma else self.qwen_tok
        text = tok.decode([token_id], skip_special_tokens=False)
        cache[token_id] = text
        return text

    def decode_ids(self, is_gemma: bool, token_ids: List[int]) -> str:
        if not token_ids:
            return ""
        tok = self.gemma_tok if is_gemma else self.qwen_tok
        return tok.decode(token_ids, skip_special_tokens=False)

    def is_terminal(self, is_gemma: bool, token_id: int) -> bool:
        return token_id in (self.gemma_eog_ids if is_gemma else self.qwen_eog_ids)

    def transcode(self, target_is_gemma: bool, text: str) -> Optional[List[int]]:
        """Encode UTF-8 text for the peer model and verify exact round-trip parity."""
        if not text:
            return []
        tok = self.gemma_tok if target_is_gemma else self.qwen_tok
        ids = tok.encode(text, add_special_tokens=False).ids
        if not ids:
            return None
        roundtrip = "".join(self.decode_piece(target_is_gemma, i) for i in ids)
        return ids if roundtrip == text else None

    def save_vocabulary(self, save_directory: str, filename_prefix: Optional[str] = None) -> Tuple[str]:
        os.makedirs(save_directory, exist_ok=True)
        fname = f"{filename_prefix}-tokenizer.json" if filename_prefix else "tokenizer.json"
        out_path = os.path.join(save_directory, fname)
        Path(out_path).write_text(json.dumps(self._raw_payload, ensure_ascii=False), encoding="utf-8")
        return (out_path,)
