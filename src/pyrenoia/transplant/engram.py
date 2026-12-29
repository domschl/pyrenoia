"""Frozen CPU-RAM Engram (PLE) lookup table, GPU bridge, and KV-cache-safe Qwen3 wrapper."""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import Qwen3ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

# Standard ggml IQ4_NL (type=20) 4-bit nonlinear quantization lookup table (32 elems / 18 bytes)
_KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)
_QK4_NL = 32
_IQ4_NL_BLOCK_BYTES = 18
_QK5_0 = 32
_Q5_0_BLOCK_BYTES = 22
_Q5_0_SHIFTS_LO = np.arange(16, dtype=np.uint32)
_Q5_0_SHIFTS_HI = np.arange(16, dtype=np.uint32) + 16


def dequantize_q5_0_rows(raw_bytes: np.ndarray) -> np.ndarray:
    """Dequantize ``Q5_0`` (type=6) byte rows ``[M, row_bytes]`` into ``float32`` ``[M, dim]``."""
    m, row_bytes = raw_bytes.shape
    if row_bytes % _Q5_0_BLOCK_BYTES != 0:
        raise ValueError(f"row_bytes={row_bytes} is not divisible by {_Q5_0_BLOCK_BYTES}")
    n_blocks = row_bytes // _Q5_0_BLOCK_BYTES
    blocks = raw_bytes.reshape(m, n_blocks, _Q5_0_BLOCK_BYTES)

    # Layout: 2-byte fp16 scale d, 4-byte uint32 high bits qh, 16-byte packed nibbles qs
    scales = np.ascontiguousarray(blocks[:, :, :2]).view(np.float16).astype(np.float32)
    qh = np.ascontiguousarray(blocks[:, :, 2:6]).view(np.uint32)  # [M, n_blocks, 1]
    qs = blocks[:, :, 6:]  # [M, n_blocks, 16]

    lo_bits = ((qh >> _Q5_0_SHIFTS_LO) & 1) << 4
    hi_bits = ((qh >> _Q5_0_SHIFTS_HI) & 1) << 4
    x0 = ((qs & 0x0F).astype(np.int32) | lo_bits.astype(np.int32)) - 16
    x1 = ((qs >> 4).astype(np.int32) | hi_bits.astype(np.int32)) - 16
    vals = np.concatenate([x0, x1], axis=-1).astype(np.float32) * scales
    return vals.reshape(m, n_blocks * _QK5_0)


def dequantize_iq4_nl_rows(raw_bytes: np.ndarray) -> np.ndarray:
    """Dequantize ``IQ4_NL`` byte rows ``[M, row_bytes]`` into ``float32`` ``[M, dim]``."""
    m, row_bytes = raw_bytes.shape
    if row_bytes % _IQ4_NL_BLOCK_BYTES != 0:
        raise ValueError(f"row_bytes={row_bytes} is not divisible by {_IQ4_NL_BLOCK_BYTES}")
    n_blocks = row_bytes // _IQ4_NL_BLOCK_BYTES
    blocks = raw_bytes.reshape(m, n_blocks, _IQ4_NL_BLOCK_BYTES)

    # First 2 bytes are fp16 scale d; remaining 16 bytes are packed low/high 4-bit indices
    scales = np.ascontiguousarray(blocks[:, :, :2]).view(np.float16).astype(np.float32)
    qs = blocks[:, :, 2:]
    lo = _KVALUES_IQ4NL[qs & 0x0F]
    hi = _KVALUES_IQ4NL[qs >> 4]
    vals = np.concatenate([lo, hi], axis=-1) * scales
    return vals.reshape(m, n_blocks * _QK4_NL)


def _gguf_read_str(f: Any) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def _gguf_read_val(f: Any, vtype: int, *, want: bool = True) -> Any:
    scalar_fmt = {
        0: ("<B", 1),
        1: ("<b", 1),
        2: ("<H", 2),
        3: ("<h", 2),
        4: ("<I", 4),
        5: ("<i", 4),
        6: ("<f", 4),
        7: ("<?", 1),
        10: ("<Q", 8),
        11: ("<q", 8),
        12: ("<d", 8),
    }
    if vtype in scalar_fmt:
        fmt, sz = scalar_fmt[vtype]
        return struct.unpack(fmt, f.read(sz))[0]
    if vtype == 8:
        return _gguf_read_str(f)
    if vtype == 9:
        et, ln = struct.unpack("<IQ", f.read(12))
        if not want and et in scalar_fmt:
            f.seek(scalar_fmt[et][1] * ln, 1)
            return None
        if not want and et == 8:
            for _ in range(ln):
                n = struct.unpack("<Q", f.read(8))[0]
                f.seek(n, 1)
            return None
        if et in scalar_fmt:
            fmt, sz = scalar_fmt[et]
            raw = f.read(sz * ln)
            return list(struct.unpack(f"<{ln}{fmt[1:]}", raw))
        return [_gguf_read_val(f, et, want=want) for _ in range(ln)]
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def compute_engram_ngram_hashes(
    token_ids: np.ndarray,
    *,
    ngram_size: int,
    heads_per_ngram: int,
    layer_multipliers: np.ndarray,
    head_offsets: np.ndarray,
    head_vocab_sizes: np.ndarray,
    eos_token_id: int,
    prev_tokens: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact ``llama.cpp`` ``qwen4exp`` multi-head n-gram hash indices.

    Returns ``(indices [B, T, n_heads], new_prev_tokens [B, ngram_size - 1])``.
    """
    bsz, seq_len = token_ids.shape
    n_prev = ngram_size - 1
    n_heads = n_prev * heads_per_ngram

    if prev_tokens is None:
        prev = np.full((bsz, n_prev), -1, dtype=np.int64)
    else:
        prev = np.asarray(prev_tokens, dtype=np.int64).copy()

    # Combine history + current tokens so predecessor s positions back is at col (n_prev + t - s)
    full = np.concatenate([prev, token_ids.astype(np.int64)], axis=1)
    idx_out = np.empty((bsz, seq_len, n_heads), dtype=np.int64)

    mults = np.asarray(layer_multipliers, dtype=np.uint64)
    offsets = np.asarray(head_offsets, dtype=np.int64)
    vsizes = np.asarray(head_vocab_sizes, dtype=np.uint64)
    u64_eos = np.uint64(eos_token_id)

    for t in range(seq_len):
        cur = full[:, n_prev + t].astype(np.uint64)
        cut = np.zeros(bsz, dtype=bool)
        mixed = cur * mults[0]

        for n in range(2, ngram_size + 1):
            s = n - 1
            pred = full[:, n_prev + t - s]
            cut = cut | (pred < 0) | (pred == eos_token_id)
            tok_s = np.where(cut, u64_eos, pred.astype(np.uint64))
            mixed = mixed ^ (tok_s * mults[s])

            base = (n - 2) * heads_per_ngram
            for g in range(heads_per_ngram):
                h_i = base + g
                idx_out[:, t, h_i] = (mixed % vsizes[h_i]).astype(np.int64) + offsets[h_i]

    new_prev = full[:, -n_prev:].copy()
    return idx_out, new_prev


class GGUFEngramTable:
    """Read-only mmap loader for a ``Qwen3.8-Flash-Next`` ``per_layer_token_embd.weight`` shard."""

    def __init__(
        self,
        engram_dir: str | Path,
        qwen3_tokenizer: Any,
        *,
        header_shard: str = "Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
        table_shard: str = "Qwen3.8-Flash-Next-UD-Q4_K_XL-00004-of-00004.gguf",
    ) -> None:
        base = Path(engram_dir).expanduser()
        if base.is_file():
            header_path = base
            table_path = base
        else:
            header_path = base / header_shard
            table_path = base / table_shard
        if not header_path.is_file():
            raise FileNotFoundError(f"GGUF header shard not found: {header_path}")
        if not table_path.is_file():
            raise FileNotFoundError(f"GGUF table shard not found: {table_path}")

        wanted_keys = {
            "qwen4exp.ple.ngram_size",
            "qwen4exp.ple.heads_per_ngram",
            "qwen4exp.ple.eos_token_id",
            "qwen4exp.embedding_length_per_layer_input",
            "qwen4exp.ple.layer_multipliers",
            "qwen4exp.ple.head_offsets",
            "qwen4exp.ple.head_vocab_sizes",
            "tokenizer.ggml.tokens",
        }
        meta: dict[str, Any] = {}
        with open(header_path, "rb") as f:
            magic, _ver, _n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
            if magic != b"GGUF":
                raise ValueError(f"Not a GGUF file: {header_path}")
            for _ in range(n_kv):
                k = _gguf_read_str(f)
                vt = struct.unpack("<I", f.read(4))[0]
                if k in wanted_keys:
                    meta[k] = _gguf_read_val(f, vt, want=True)
                else:
                    _gguf_read_val(f, vt, want=False)

        self.ngram_size = int(meta["qwen4exp.ple.ngram_size"])
        self.heads_per_ngram = int(meta["qwen4exp.ple.heads_per_ngram"])
        self.n_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.head_dim = int(meta["qwen4exp.embedding_length_per_layer_input"])
        self.engram_dim = self.n_heads * self.head_dim
        self.eos_token_id = int(meta["qwen4exp.ple.eos_token_id"])
        self.layer_multipliers = np.array(meta["qwen4exp.ple.layer_multipliers"], dtype=np.uint64)
        self.head_offsets = np.array(meta["qwen4exp.ple.head_offsets"], dtype=np.int64)
        self.head_vocab_sizes = np.array(meta["qwen4exp.ple.head_vocab_sizes"], dtype=np.uint64)

        # Build Qwen3 -> Qwen3.8 token ID remap via token string lookup
        q38_tokens: list[str] = meta["tokenizer.ggml.tokens"]
        q38_map = {tok: i for i, tok in enumerate(q38_tokens)}
        q3_vocab = int(getattr(qwen3_tokenizer, "vocab_size", 151936))
        remap_len = max(q3_vocab, 151936)
        self.remap = np.full(remap_len, self.eos_token_id, dtype=np.int64)
        matched = 0
        for i in range(q3_vocab):
            tok_str = qwen3_tokenizer.convert_ids_to_tokens(i)
            if tok_str is not None and tok_str in q38_map:
                self.remap[i] = q38_map[tok_str]
                matched += 1
        self.remap_match_count = matched

        # Parse table shard tensor offset & open read-only memmap
        with open(table_path, "rb") as f:
            magic, _ver, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
            if magic != b"GGUF":
                raise ValueError(f"Not a GGUF file: {table_path}")
            alignment = 32
            for _ in range(n_kv):
                k = _gguf_read_str(f)
                vt = struct.unpack("<I", f.read(4))[0]
                if k == "general.alignment":
                    alignment = int(_gguf_read_val(f, vt, want=True))
                else:
                    _gguf_read_val(f, vt, want=False)

            found = None
            for _ in range(n_tensors):
                name = _gguf_read_str(f)
                nd = struct.unpack("<I", f.read(4))[0]
                dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
                ttype, rel_off = struct.unpack("<IQ", f.read(12))
                if name == "per_layer_token_embd.weight":
                    found = (dims, ttype, rel_off)
            if found is None:
                raise KeyError(f"per_layer_token_embd.weight not found in {table_path}")
            dims, ttype, rel_off = found
            if ttype not in (6, 20):
                raise ValueError(f"Expected Q5_0 (type=6) or IQ4_NL (type=20), got type={ttype}")
            pos = f.tell()
            data_start = ((pos + alignment - 1) // alignment) * alignment
            data_offset = data_start + rel_off

        dim, n_rows = int(dims[0]), int(dims[1])
        if dim != self.head_dim:
            raise ValueError(f"Engram head_dim mismatch: header={self.head_dim}, tensor={dim}")
        self.quant_type = ttype
        if ttype == 6:
            row_bytes = (dim // _QK5_0) * _Q5_0_BLOCK_BYTES
        else:
            row_bytes = (dim // _QK4_NL) * _IQ4_NL_BLOCK_BYTES
        file_size = table_path.stat().st_size
        if data_offset + n_rows * row_bytes > file_size:
            raise ValueError(
                f"Engram tensor exceeds file size: offset={data_offset}, "
                f"bytes={n_rows * row_bytes}, file_size={file_size}"
            )
        self.n_rows = n_rows
        self.row_bytes = row_bytes
        self.table = np.memmap(
            table_path,
            dtype=np.uint8,
            mode="r",
            offset=data_offset,
            shape=(n_rows, row_bytes),
        )

    def lookup(
        self,
        input_ids: torch.Tensor,
        prev_tokens: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, np.ndarray]:
        """Hash ``input_ids [B, T]``, gather from CPU mmap, dequantize, return ``[B, T, D]``."""
        ids_np = input_ids.detach().cpu().numpy()
        ids_clipped = np.clip(ids_np, 0, len(self.remap) - 1)
        q38_ids = self.remap[ids_clipped]
        row_idx, new_prev = compute_engram_ngram_hashes(
            q38_ids,
            ngram_size=self.ngram_size,
            heads_per_ngram=self.heads_per_ngram,
            layer_multipliers=self.layer_multipliers,
            head_offsets=self.head_offsets,
            head_vocab_sizes=self.head_vocab_sizes,
            eos_token_id=self.eos_token_id,
            prev_tokens=prev_tokens,
        )
        bsz, seq_len, n_heads = row_idx.shape
        raw = self.table[row_idx.reshape(-1)]
        if self.quant_type == 6:
            deq = dequantize_q5_0_rows(raw).reshape(bsz, seq_len, n_heads * self.head_dim)
        else:
            deq = dequantize_iq4_nl_rows(raw).reshape(bsz, seq_len, n_heads * self.head_dim)
        return torch.from_numpy(deq).to(torch.bfloat16), new_prev


class InMemoryEngramTable:
    """Tiny in-memory ``float32`` Engram table with the same interface as ``GGUFEngramTable``."""

    def __init__(
        self,
        *,
        ngram_size: int = 3,
        heads_per_ngram: int = 2,
        head_dim: int = 8,
        head_vocab_size: int = 64,
        eos_token_id: int = 0,
        seed: int = 0,
    ) -> None:
        self.ngram_size = ngram_size
        self.heads_per_ngram = heads_per_ngram
        self.n_heads = (ngram_size - 1) * heads_per_ngram
        self.head_dim = head_dim
        self.engram_dim = self.n_heads * head_dim
        self.eos_token_id = eos_token_id
        self.layer_multipliers = np.array(
            [23703573157769, 20109073645365, 8052911324071][:ngram_size], dtype=np.uint64
        )
        self.head_offsets = np.array([h * head_vocab_size for h in range(self.n_heads)], dtype=np.int64)
        self.head_vocab_sizes = np.full(self.n_heads, head_vocab_size, dtype=np.uint64)
        rng = np.random.default_rng(seed)
        self.table = rng.standard_normal((self.n_heads * head_vocab_size, head_dim)).astype(
            np.float32
        )

    def lookup(
        self,
        input_ids: torch.Tensor,
        prev_tokens: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, np.ndarray]:
        ids_np = input_ids.detach().cpu().numpy().astype(np.int64)
        row_idx, new_prev = compute_engram_ngram_hashes(
            ids_np,
            ngram_size=self.ngram_size,
            heads_per_ngram=self.heads_per_ngram,
            layer_multipliers=self.layer_multipliers,
            head_offsets=self.head_offsets,
            head_vocab_sizes=self.head_vocab_sizes,
            eos_token_id=self.eos_token_id,
            prev_tokens=prev_tokens,
        )
        bsz, seq_len, n_heads = row_idx.shape
        vecs = self.table[row_idx.reshape(-1)].reshape(bsz, seq_len, n_heads * self.head_dim)
        return torch.from_numpy(vecs), new_prev


class EngramBridge(nn.Module):
    """Lightweight GPU-side projection, RMSNorm context gate, and causal Conv1d for Engram."""

    def __init__(
        self,
        engram_dim: int,
        hidden_size: int,
        *,
        conv_kernel: int = 4,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.conv_kernel = conv_kernel
        self.w_k = nn.Linear(engram_dim, hidden_size, bias=False)
        self.w_v = nn.Linear(engram_dim, hidden_size, bias=False)
        self.norm_q = Qwen3RMSNorm(hidden_size, eps=rms_norm_eps)
        self.norm_k = Qwen3RMSNorm(hidden_size, eps=rms_norm_eps)
        self.conv1d = nn.Conv1d(
            hidden_size, hidden_size, kernel_size=conv_kernel, groups=hidden_size, bias=False
        )
        # Zero-initialized residual scale so grafted model is exact identity at step 0
        self.gamma = nn.Parameter(torch.zeros(hidden_size))

    def forward(
        self,
        h: torch.Tensor,
        e: torch.Tensor,
        conv_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dtype = h.dtype
        e_cast = e.to(device=h.device, dtype=dtype)
        q = self.norm_q(h)
        k = self.norm_k(self.w_k(e_cast))
        alpha = torch.sigmoid(
            (q.float() * k.float()).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
        ).to(dtype)
        v = alpha * self.w_v(e_cast)

        v_t = v.transpose(1, 2)  # [B, d, T]
        pad_len = self.conv_kernel - 1
        if conv_state is None:
            prefix = torch.zeros(
                (v_t.shape[0], v_t.shape[1], pad_len), device=v_t.device, dtype=v_t.dtype
            )
        else:
            prefix = conv_state.to(device=v_t.device, dtype=v_t.dtype)
        v_cat = torch.cat([prefix, v_t], dim=-1)
        new_conv_state = v_cat[:, :, -pad_len:].detach()
        out = F.silu(self.conv1d(v_cat)).transpose(1, 2)
        return h + self.gamma.to(dtype) * out, new_conv_state


class EngramGraftedQwen3(nn.Module):
    """Attaches a frozen CPU-RAM Engram table + GPU ``EngramBridge`` via hooks on ``Qwen3``."""

    def __init__(
        self,
        base_model: Qwen3ForCausalLM,
        engram_table: GGUFEngramTable | InMemoryEngramTable,
        bridge: EngramBridge,
        *,
        insert_layer: int = 1,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.engram_table = engram_table
        self.bridge = bridge
        self.insert_layer = insert_layer

        self._cur_engram: torch.Tensor | None = None
        self._prev_tokens: np.ndarray | None = None
        self._conv_state: torch.Tensor | None = None
        self._use_cache_step: bool = False

        self._pre_hook = self.base_model.register_forward_pre_hook(
            self._on_model_pre_forward, with_kwargs=True
        )
        self._layer_hook = self.base_model.model.layers[insert_layer].register_forward_hook(
            self._on_layer_forward
        )

    def reset_state(self) -> None:
        self._cur_engram = None
        self._prev_tokens = None
        self._conv_state = None

    def remove_hooks(self) -> None:
        self._pre_hook.remove()
        self._layer_hook.remove()

    def _on_model_pre_forward(
        self,
        _mod: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        input_ids = kwargs.get("input_ids")
        if input_ids is None and args:
            input_ids = args[0]
        if input_ids is None:
            self._cur_engram = None
            return

        past = kwargs.get("past_key_values")
        is_prefill = (
            input_ids.shape[1] > 1
            or past is None
            or (hasattr(past, "get_seq_length") and past.get_seq_length() == 0)
        )
        prev = None if is_prefill else self._prev_tokens
        if is_prefill:
            self._conv_state = None
        self._use_cache_step = bool(kwargs.get("use_cache", False))

        engram_cpu, new_prev = self.engram_table.lookup(input_ids, prev_tokens=prev)
        self._cur_engram = engram_cpu
        if self._use_cache_step:
            self._prev_tokens = new_prev
        else:
            self._prev_tokens = None

    def _on_layer_forward(
        self,
        _mod: nn.Module,
        _inputs: tuple[Any, ...],
        output: Any,
    ) -> Any:
        if self._cur_engram is None:
            return output
        h = output[0] if isinstance(output, tuple) else output
        state_in = self._conv_state if self._use_cache_step else None
        h_new, new_state = self.bridge(h, self._cur_engram, conv_state=state_in)
        if self._use_cache_step:
            self._conv_state = new_state
        if isinstance(output, tuple):
            return (h_new, *output[1:])
        return h_new

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.base_model(*args, **kwargs)
