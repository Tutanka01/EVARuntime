"""
Fabrique de GGUF synthétiques pour les tests du conseiller et des drafts.

Produit des en-têtes complets (métadonnées, vocabulaire, table des tenseurs)
sans aucun poids : `inspect_gguf` ne lit que l'en-tête, et `file_size` vient de
la taille réelle du fichier, que `pad_to` permet de simuler.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

from bootstrap import gguf_meta


def _u32(value: int) -> bytes:
    return struct.pack("<I", value)


def _u64(value: int) -> bytes:
    return struct.pack("<Q", value)


def _gstr(text: str) -> bytes:
    raw = text.encode("utf-8")
    return _u64(len(raw)) + raw


def kv_str(key: str, value: str) -> bytes:
    return _gstr(key) + _u32(gguf_meta._T_STRING) + _gstr(value)


def kv_u32(key: str, value: int) -> bytes:
    return _gstr(key) + _u32(gguf_meta._T_UINT32) + _u32(value)


def kv_i32(key: str, value: int) -> bytes:
    return _gstr(key) + _u32(gguf_meta._T_INT32) + struct.pack("<i", value)


def kv_f32(key: str, value: float) -> bytes:
    return _gstr(key) + _u32(gguf_meta._T_FLOAT32) + struct.pack("<f", value)


def kv_bool(key: str, value: bool) -> bytes:
    return _gstr(key) + _u32(gguf_meta._T_BOOL) + struct.pack("<B", int(value))


def kv_str_array(key: str, values: list[str]) -> bytes:
    body = b"".join(_gstr(v) for v in values)
    return _gstr(key) + _u32(gguf_meta._T_ARRAY) + _u32(gguf_meta._T_STRING) + _u64(len(values)) + body


def kv_bool_array(key: str, values: list[bool]) -> bytes:
    body = b"".join(struct.pack("<B", int(v)) for v in values)
    return _gstr(key) + _u32(gguf_meta._T_ARRAY) + _u32(gguf_meta._T_BOOL) + _u64(len(values)) + body


def tensor(name: str, dims: list[int], ggml_type: int = 8) -> bytes:
    """Entrée de table des tenseurs (Q8_0 par défaut)."""
    out = _gstr(name) + _u32(len(dims))
    for dim in dims:
        out += _u64(dim)
    return out + _u32(ggml_type) + _u64(0)


def vocab(n: int, *, prefix: str = "tok", changed: dict[int, str] | None = None) -> list[str]:
    tokens = [f"{prefix}{i}" for i in range(n)]
    for index, text in (changed or {}).items():
        tokens[index] = text
    return tokens


@dataclass
class Spec:
    """Description d'un modèle synthétique ; valeurs plausibles par défaut."""
    arch: str = "qwen3"
    name: str = "Synthetic 8B"
    basename: str | None = "Synthetic"
    size_label: str | None = "8B"
    organization: str | None = None
    base_model_url: str | None = None
    blocks: int = 36
    embd: int = 4096
    heads: int = 32
    heads_kv: int = 8
    key_length: int | None = 128
    ctx: int = 40960
    experts: int | None = None
    experts_used: int | None = None
    nextn: int | None = None
    sliding_window: int | None = None
    swa_pattern: int | None = None
    tokens: list[str] = field(default_factory=lambda: vocab(256))
    tokenizer_model: str = "gpt2"
    tokenizer_pre: str | None = "qwen2"
    bos: int | None = 1
    eos: int | None = 2
    add_bos: bool | None = None
    template: str | None = "{% if tools %}{% endif %}<think>{{ m }}</think>"
    sampling: dict[str, float] = field(default_factory=dict)
    tensors: list[bytes] | None = None
    pad_to: int = 0

    def kvs(self) -> list[bytes]:
        a = self.arch
        out = [
            kv_str("general.architecture", a),
            kv_str("general.name", self.name),
            kv_u32("general.file_type", 7),
            kv_u32(f"{a}.block_count", self.blocks),
            kv_u32(f"{a}.embedding_length", self.embd),
            kv_u32(f"{a}.context_length", self.ctx),
            kv_u32(f"{a}.attention.head_count", self.heads),
            kv_u32(f"{a}.attention.head_count_kv", self.heads_kv),
            kv_str("tokenizer.ggml.model", self.tokenizer_model),
            kv_str_array("tokenizer.ggml.tokens", self.tokens),
        ]
        if self.basename:
            out.append(kv_str("general.basename", self.basename))
        if self.size_label:
            out.append(kv_str("general.size_label", self.size_label))
        if self.organization:
            out.append(kv_str("general.organization", self.organization))
        if self.base_model_url:
            out.append(kv_u32("general.base_model.count", 1))
            out.append(kv_str("general.base_model.0.repo_url", self.base_model_url))
        if self.key_length:
            out.append(kv_u32(f"{a}.attention.key_length", self.key_length))
        if self.experts:
            out.append(kv_u32(f"{a}.expert_count", self.experts))
            out.append(kv_u32(f"{a}.expert_used_count", self.experts_used or 8))
        if self.nextn:
            out.append(kv_u32(f"{a}.nextn_predict_layers", self.nextn))
        if self.sliding_window:
            out.append(kv_u32(f"{a}.attention.sliding_window", self.sliding_window))
        if self.swa_pattern:
            out.append(kv_u32(f"{a}.attention.sliding_window_pattern", self.swa_pattern))
        if self.tokenizer_pre:
            out.append(kv_str("tokenizer.ggml.pre", self.tokenizer_pre))
        if self.bos is not None:
            out.append(kv_u32("tokenizer.ggml.bos_token_id", self.bos))
        if self.eos is not None:
            out.append(kv_u32("tokenizer.ggml.eos_token_id", self.eos))
        if self.add_bos is not None:
            out.append(kv_bool("tokenizer.ggml.add_bos_token", self.add_bos))
        if self.template:
            out.append(kv_str("tokenizer.chat_template", self.template))
        for key, value in self.sampling.items():
            if isinstance(value, int):
                out.append(kv_i32(f"general.sampling.{key}", value))
            else:
                out.append(kv_f32(f"general.sampling.{key}", value))
        return out

    def tensor_blobs(self) -> list[bytes]:
        if self.tensors is not None:
            return self.tensors
        blobs = [tensor("token_embd.weight", [self.embd, len(self.tokens)])]
        for i in range(self.blocks):
            blobs.append(tensor(f"blk.{i}.attn_k.weight", [self.embd, 1024]))
            if self.experts:
                blobs.append(tensor(f"blk.{i}.ffn_up_exps.weight", [self.embd, 256, self.experts]))
        return blobs

    def payload(self) -> bytes:
        kvs = self.kvs()
        tensors = self.tensor_blobs()
        head = b"GGUF" + _u32(3) + _u64(len(tensors)) + _u64(len(kvs))
        body = head + b"".join(kvs) + b"".join(tensors)
        if self.pad_to > len(body):
            body += b"\0" * (self.pad_to - len(body))
        return body

    def write(self, directory: Path, name: str = "model.gguf") -> Path:
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.payload())
        return path

    def header(self, tmp_path: Path, name: str = "model.gguf") -> gguf_meta.GgufHeader:
        return gguf_meta.inspect_gguf(self.write(tmp_path, name))
