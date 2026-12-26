"""Weight-space importance calibration and structured pruning for Qwen3 models."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import Qwen3ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm


def count_qwen3_params(model: nn.Module) -> tuple[int, int]:
    """Return (total_unique_params, non_embedding_params) for a causal LM."""
    seen: set[int] = set()
    total = 0
    emb_ptrs: set[int] = set()

    emb = model.get_input_embeddings()
    if emb is not None:
        for p in emb.parameters():
            emb_ptrs.add(p.data_ptr())
    lm_head = model.get_output_embeddings()
    if lm_head is not None:
        for p in lm_head.parameters():
            emb_ptrs.add(p.data_ptr())

    emb_count = 0
    for p in model.parameters():
        ptr = p.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        n = p.numel()
        total += n
        if ptr in emb_ptrs:
            emb_count += n

    return total, total - emb_count


@torch.no_grad()
def compute_layer_and_mlp_importance(
    model: Qwen3ForCausalLM,
    calib_batches: Iterable[torch.Tensor],
    device: torch.device | str,
) -> tuple[list[float], list[list[float]]]:
    """Compute per-layer Block Influence and per-channel MLP importance scores.

    - Layer importance (Block Influence): mean `1 - cos(h_in, h_out)` over tokens.
    - MLP intermediate importance: accumulated L2 norm of `mlp.down_proj` inputs.
    """
    was_training = model.training
    model.eval()

    layers = model.model.layers
    n_layers = len(layers)
    inter_size = int(model.config.intermediate_size)

    bi_sums = [0.0] * n_layers
    bi_counts = [0] * n_layers
    mlp_sq_sums = [torch.zeros(inter_size, dtype=torch.float64) for _ in range(n_layers)]
    mlp_tokens = [0] * n_layers

    hooks: list[torch.utils.hooks.RemovableHandle] = []

    def make_layer_hook(idx: int):
        def _hook(_mod: nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
            h_in = inputs[0]
            h_out = output[0] if isinstance(output, tuple) else output
            cos = F.cosine_similarity(h_in.float(), h_out.float(), dim=-1)
            bi = 1.0 - cos
            bi_sums[idx] += float(bi.sum().item())
            bi_counts[idx] += int(bi.numel())

        return _hook

    def make_mlp_hook(idx: int):
        def _pre_hook(_mod: nn.Module, inputs: tuple[Any, ...]) -> None:
            x = inputs[0].detach().float().reshape(-1, inter_size)
            mlp_sq_sums[idx] += x.pow(2).sum(dim=0).cpu().to(torch.float64)
            mlp_tokens[idx] += int(x.shape[0])

        return _pre_hook

    for i, layer in enumerate(layers):
        hooks.append(layer.register_forward_hook(make_layer_hook(i)))
        hooks.append(layer.mlp.down_proj.register_forward_pre_hook(make_mlp_hook(i)))

    try:
        for batch in calib_batches:
            input_ids = batch.to(device, non_blocking=True)
            if input_ids.ndim == 1:
                input_ids = input_ids.unsqueeze(0)
            model(input_ids=input_ids, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
        if was_training:
            model.train()

    layer_scores = [
        (bi_sums[i] / bi_counts[i]) if bi_counts[i] > 0 else 0.0 for i in range(n_layers)
    ]
    mlp_scores: list[list[float]] = []
    for i in range(n_layers):
        if mlp_tokens[i] > 0:
            scores = torch.sqrt(mlp_sq_sums[i] / float(mlp_tokens[i]))
        else:
            scores = torch.zeros(inter_size, dtype=torch.float64)
        mlp_scores.append(scores.tolist())

    return layer_scores, mlp_scores


def _slice_linear_out(linear: nn.Linear, keep_idx: torch.Tensor) -> nn.Linear:
    new_lin = nn.Linear(
        linear.in_features,
        int(keep_idx.numel()),
        bias=linear.bias is not None,
        device=linear.weight.device,
        dtype=linear.weight.dtype,
    )
    with torch.no_grad():
        new_lin.weight.copy_(linear.weight.index_select(0, keep_idx))
        if linear.bias is not None and new_lin.bias is not None:
            new_lin.bias.copy_(linear.bias.index_select(0, keep_idx))
    return new_lin


def _slice_linear_in(linear: nn.Linear, keep_idx: torch.Tensor) -> nn.Linear:
    new_lin = nn.Linear(
        int(keep_idx.numel()),
        linear.out_features,
        bias=linear.bias is not None,
        device=linear.weight.device,
        dtype=linear.weight.dtype,
    )
    with torch.no_grad():
        new_lin.weight.copy_(linear.weight.index_select(1, keep_idx))
        if linear.bias is not None and new_lin.bias is not None:
            new_lin.bias.copy_(linear.bias)
    return new_lin


def prune_qwen3_model(
    model: Qwen3ForCausalLM,
    *,
    target_layers: int = 10,
    target_intermediate: int = 1536,
    layer_scores: list[float],
    mlp_scores: list[list[float]],
    keep_first_last: bool = True,
) -> tuple[Qwen3ForCausalLM, dict[str, Any]]:
    """Structurally prune Qwen3 depth and SwiGLU MLP width while keeping embeddings intact."""
    orig_layers = len(model.model.layers)
    orig_intermediate = int(model.config.intermediate_size)

    if not (1 <= target_layers <= orig_layers):
        raise ValueError(f"target_layers={target_layers} out of range [1, {orig_layers}]")
    if not (1 <= target_intermediate <= orig_intermediate):
        raise ValueError(
            f"target_intermediate={target_intermediate} out of range [1, {orig_intermediate}]"
        )
    if len(layer_scores) != orig_layers:
        raise ValueError(f"Expected {orig_layers} layer_scores, got {len(layer_scores)}")
    if len(mlp_scores) != orig_layers:
        raise ValueError(f"Expected {orig_layers} mlp_scores entries, got {len(mlp_scores)}")

    orig_total, orig_non_emb = count_qwen3_params(model)

    if keep_first_last and target_layers >= 2 and orig_layers >= 2:
        middle_candidates = list(range(1, orig_layers - 1))
        middle_ranked = sorted(middle_candidates, key=lambda i: layer_scores[i], reverse=True)
        kept_middle = sorted(middle_ranked[: target_layers - 2])
        kept_layers = [0, *kept_middle, orig_layers - 1]
    else:
        ranked = sorted(range(orig_layers), key=lambda i: layer_scores[i], reverse=True)
        kept_layers = sorted(ranked[:target_layers])

    new_layers = nn.ModuleList()
    for new_idx, orig_idx in enumerate(kept_layers):
        layer = model.model.layers[orig_idx]
        scores_t = torch.tensor(mlp_scores[orig_idx], dtype=torch.float64)
        top_ch = torch.topk(scores_t, k=target_intermediate, largest=True).indices
        keep_ch = torch.sort(top_ch).values.to(device=layer.mlp.gate_proj.weight.device)

        layer.mlp.gate_proj = _slice_linear_out(layer.mlp.gate_proj, keep_ch)
        layer.mlp.up_proj = _slice_linear_out(layer.mlp.up_proj, keep_ch)
        layer.mlp.down_proj = _slice_linear_in(layer.mlp.down_proj, keep_ch)
        layer.self_attn.layer_idx = new_idx
        new_layers.append(layer)

    model.model.layers = new_layers
    model.config.num_hidden_layers = target_layers
    model.config.intermediate_size = target_intermediate
    if hasattr(model.model, "config"):
        model.model.config.num_hidden_layers = target_layers
        model.model.config.intermediate_size = target_intermediate
    if getattr(model.config, "layer_types", None) is not None:
        model.config.layer_types = [model.config.layer_types[i] for i in kept_layers]

    if getattr(model.config, "tie_word_embeddings", True):
        model.tie_weights()

    new_total, new_non_emb = count_qwen3_params(model)
    report: dict[str, Any] = {
        "orig_layers": orig_layers,
        "target_layers": target_layers,
        "kept_layers": kept_layers,
        "layer_scores": [round(s, 6) for s in layer_scores],
        "orig_intermediate": orig_intermediate,
        "target_intermediate": target_intermediate,
        "orig_total_params": orig_total,
        "orig_non_emb_params": orig_non_emb,
        "new_total_params": new_total,
        "new_non_emb_params": new_non_emb,
        "non_emb_retention_ratio": round(new_non_emb / max(1, orig_non_emb), 4),
    }
    return model, report


@torch.no_grad()
def compute_pca_and_width_importance(
    model: Qwen3ForCausalLM,
    calib_batches: Iterable[torch.Tensor],
    device: torch.device | str,
) -> tuple[torch.Tensor, list[list[float]], list[list[float]]]:
    """Compute global PCA basis and per-layer KV-group / MLP width importance scores.

    Single forward pass accumulates:
    - Global uncentered second-moment matrix C in R^{d x d} (float64) from every layer's
      input residual stream and the final layer output, yielding eigenvectors U_full
      ordered by descending eigenvalue.
    - Per-layer KV-group importance: RMS L2 norm of `self_attn.o_proj` input grouped by
      KV group (each group spans `group_size * head_dim` Q-head channels).
    - Per-layer MLP channel importance: RMS L2 norm of `mlp.down_proj` input.
    """
    was_training = model.training
    model.eval()

    layers = model.model.layers
    n_layers = len(layers)
    hidden_size = int(model.config.hidden_size)
    inter_size = int(model.config.intermediate_size)
    num_q_heads = int(model.config.num_attention_heads)
    num_kv_heads = int(model.config.num_key_value_heads)
    group_size = num_q_heads // num_kv_heads
    head_dim = int(getattr(model.config, "head_dim", hidden_size // num_q_heads))
    group_width = group_size * head_dim

    cov_sum = torch.zeros((hidden_size, hidden_size), dtype=torch.float64)
    cov_tokens = 0
    kv_sq_sums = [torch.zeros(num_kv_heads, dtype=torch.float64) for _ in range(n_layers)]
    kv_tokens = [0] * n_layers
    mlp_sq_sums = [torch.zeros(inter_size, dtype=torch.float64) for _ in range(n_layers)]
    mlp_tokens = [0] * n_layers

    hooks: list[torch.utils.hooks.RemovableHandle] = []

    def _accum_cov(t: torch.Tensor) -> None:
        nonlocal cov_tokens
        x = t.detach().double().reshape(-1, hidden_size).cpu()
        cov_sum.add_(x.T @ x)
        cov_tokens += int(x.shape[0])

    def make_layer_hook(idx: int):
        def _hook(_mod: nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
            _accum_cov(inputs[0])
            if idx == n_layers - 1:
                h_out = output[0] if isinstance(output, tuple) else output
                _accum_cov(h_out)

        return _hook

    def make_o_proj_hook(idx: int):
        def _pre_hook(_mod: nn.Module, inputs: tuple[Any, ...]) -> None:
            x = inputs[0].detach().float().reshape(-1, num_kv_heads, group_width)
            kv_sq_sums[idx] += x.pow(2).sum(dim=(0, 2)).cpu().to(torch.float64)
            kv_tokens[idx] += int(x.shape[0])

        return _pre_hook

    def make_mlp_hook(idx: int):
        def _pre_hook(_mod: nn.Module, inputs: tuple[Any, ...]) -> None:
            x = inputs[0].detach().float().reshape(-1, inter_size)
            mlp_sq_sums[idx] += x.pow(2).sum(dim=0).cpu().to(torch.float64)
            mlp_tokens[idx] += int(x.shape[0])

        return _pre_hook

    for i, layer in enumerate(layers):
        hooks.append(layer.register_forward_hook(make_layer_hook(i)))
        hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(make_o_proj_hook(i)))
        hooks.append(layer.mlp.down_proj.register_forward_pre_hook(make_mlp_hook(i)))

    try:
        for batch in calib_batches:
            input_ids = batch.to(device, non_blocking=True)
            if input_ids.ndim == 1:
                input_ids = input_ids.unsqueeze(0)
            model(input_ids=input_ids, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
        if was_training:
            model.train()

    if cov_tokens > 0:
        cov = cov_sum / float(cov_tokens)
    else:
        cov = torch.eye(hidden_size, dtype=torch.float64)
    cov = 0.5 * (cov + cov.T)
    _eigvals, eigvecs = torch.linalg.eigh(cov)
    pca_basis = eigvecs.flip(dims=[1]).contiguous().to(torch.float32)

    kv_group_scores: list[list[float]] = []
    mlp_scores: list[list[float]] = []
    for i in range(n_layers):
        if kv_tokens[i] > 0:
            s_kv = torch.sqrt(kv_sq_sums[i] / float(kv_tokens[i] * group_width))
        else:
            s_kv = torch.zeros(num_kv_heads, dtype=torch.float64)
        kv_group_scores.append(s_kv.tolist())

        if mlp_tokens[i] > 0:
            s_mlp = torch.sqrt(mlp_sq_sums[i] / float(mlp_tokens[i]))
        else:
            s_mlp = torch.zeros(inter_size, dtype=torch.float64)
        mlp_scores.append(s_mlp.tolist())

    return pca_basis, kv_group_scores, mlp_scores


def _make_projected_linear(
    weight_fp32: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> nn.Linear:
    out_features, in_features = weight_fp32.shape
    lin = nn.Linear(in_features, out_features, bias=False, device=device, dtype=dtype)
    with torch.no_grad():
        lin.weight.copy_(weight_fp32.to(device=device, dtype=dtype))
    return lin


def _make_unit_rmsnorm(
    dim: int,
    eps: float,
    *,
    device: torch.device,
    dtype: torch.dtype,
    weight: torch.Tensor | None = None,
) -> Qwen3RMSNorm:
    norm = Qwen3RMSNorm(dim, eps=eps).to(device=device, dtype=dtype)
    with torch.no_grad():
        if weight is None:
            norm.weight.fill_(1.0)
        else:
            norm.weight.copy_(weight.to(device=device, dtype=dtype))
    return norm


def prune_qwen3_width_pca(
    model: Qwen3ForCausalLM,
    *,
    target_hidden: int = 512,
    target_intermediate: int = 1536,
    target_q_heads: int = 8,
    target_kv_heads: int = 4,
    pca_basis: torch.Tensor,
    kv_group_scores: list[list[float]],
    mlp_scores: list[list[float]],
) -> tuple[Qwen3ForCausalLM, dict[str, Any]]:
    """Reduce Qwen3 hidden width, MLP width, and KV head groups via global PCA-SVD projection."""
    orig_hidden = int(model.config.hidden_size)
    orig_intermediate = int(model.config.intermediate_size)
    orig_q_heads = int(model.config.num_attention_heads)
    orig_kv_heads = int(model.config.num_key_value_heads)
    head_dim = int(getattr(model.config, "head_dim", orig_hidden // orig_q_heads))
    rms_eps = float(model.config.rms_norm_eps)
    n_layers = len(model.model.layers)

    if not (1 <= target_hidden <= orig_hidden):
        raise ValueError(f"target_hidden={target_hidden} out of range [1, {orig_hidden}]")
    if not (1 <= target_intermediate <= orig_intermediate):
        raise ValueError(
            f"target_intermediate={target_intermediate} out of range [1, {orig_intermediate}]"
        )
    if orig_q_heads % orig_kv_heads != 0 or target_q_heads % target_kv_heads != 0:
        raise ValueError("Head counts must divide evenly by KV head counts")
    group_size = orig_q_heads // orig_kv_heads
    if target_q_heads // target_kv_heads != group_size:
        raise ValueError(
            f"Target group size {target_q_heads // target_kv_heads} != original {group_size}"
        )
    if not (1 <= target_kv_heads <= orig_kv_heads):
        raise ValueError(f"target_kv_heads={target_kv_heads} out of range [1, {orig_kv_heads}]")
    if pca_basis.shape != (orig_hidden, orig_hidden):
        raise ValueError(f"Expected pca_basis shape {(orig_hidden, orig_hidden)}, got {tuple(pca_basis.shape)}")
    if len(kv_group_scores) != n_layers or len(mlp_scores) != n_layers:
        raise ValueError("kv_group_scores and mlp_scores must match num_hidden_layers")

    orig_total, orig_non_emb = count_qwen3_params(model)
    u_proj = pca_basis[:, :target_hidden].to(torch.float32)
    scale = math.sqrt(float(orig_hidden) / float(target_hidden))

    emb = model.model.embed_tokens
    emb_device = emb.weight.device
    emb_dtype = emb.weight.dtype
    vocab_size = emb.num_embeddings
    with torch.no_grad():
        new_emb_w = (emb.weight.detach().float().cpu() @ u_proj).to(device=emb_device, dtype=emb_dtype)
    new_emb = nn.Embedding(
        vocab_size,
        target_hidden,
        padding_idx=emb.padding_idx,
        device=emb_device,
        dtype=emb_dtype,
    )
    with torch.no_grad():
        new_emb.weight.copy_(new_emb_w)
    model.model.embed_tokens = new_emb

    u_t = u_proj.T.contiguous()
    for i, layer in enumerate(model.model.layers):
        dev = layer.self_attn.q_proj.weight.device
        dtype = layer.self_attn.q_proj.weight.dtype

        gamma_in = layer.input_layernorm.weight.detach().float().cpu()
        layer.input_layernorm = _make_unit_rmsnorm(target_hidden, rms_eps, device=dev, dtype=dtype)

        kv_t = torch.tensor(kv_group_scores[i], dtype=torch.float64)
        kept_kv = torch.sort(torch.topk(kv_t, k=target_kv_heads, largest=True).indices).values.tolist()
        kept_q: list[int] = []
        for g in kept_kv:
            kept_q.extend(range(g * group_size, (g + 1) * group_size))

        q_row_idx = [h * head_dim + d for h in kept_q for d in range(head_dim)]
        kv_row_idx = [h * head_dim + d for h in kept_kv for d in range(head_dim)]

        w_q = layer.self_attn.q_proj.weight.detach().float().cpu()[q_row_idx, :]
        w_k = layer.self_attn.k_proj.weight.detach().float().cpu()[kv_row_idx, :]
        w_v = layer.self_attn.v_proj.weight.detach().float().cpu()[kv_row_idx, :]
        w_o = layer.self_attn.o_proj.weight.detach().float().cpu()[:, q_row_idx]

        layer.self_attn.q_proj = _make_projected_linear(
            (w_q * gamma_in[None, :]) @ u_proj * scale, device=dev, dtype=dtype
        )
        layer.self_attn.k_proj = _make_projected_linear(
            (w_k * gamma_in[None, :]) @ u_proj * scale, device=dev, dtype=dtype
        )
        layer.self_attn.v_proj = _make_projected_linear(
            (w_v * gamma_in[None, :]) @ u_proj * scale, device=dev, dtype=dtype
        )
        layer.self_attn.o_proj = _make_projected_linear(u_t @ w_o, device=dev, dtype=dtype)
        layer.self_attn.num_attention_heads = target_q_heads
        layer.self_attn.num_key_value_heads = target_kv_heads
        layer.self_attn.layer_idx = i

        gamma_post = layer.post_attention_layernorm.weight.detach().float().cpu()
        layer.post_attention_layernorm = _make_unit_rmsnorm(
            target_hidden, rms_eps, device=dev, dtype=dtype
        )

        mlp_t = torch.tensor(mlp_scores[i], dtype=torch.float64)
        keep_ch = torch.sort(torch.topk(mlp_t, k=target_intermediate, largest=True).indices).values
        w_gate = layer.mlp.gate_proj.weight.detach().float().cpu()[keep_ch, :]
        w_up = layer.mlp.up_proj.weight.detach().float().cpu()[keep_ch, :]
        w_down = layer.mlp.down_proj.weight.detach().float().cpu()[:, keep_ch]

        layer.mlp.gate_proj = _make_projected_linear(
            (w_gate * gamma_post[None, :]) @ u_proj * scale, device=dev, dtype=dtype
        )
        layer.mlp.up_proj = _make_projected_linear(
            (w_up * gamma_post[None, :]) @ u_proj * scale, device=dev, dtype=dtype
        )
        layer.mlp.down_proj = _make_projected_linear(u_t @ w_down, device=dev, dtype=dtype)

    norm_dev = model.model.norm.weight.device
    norm_dtype = model.model.norm.weight.dtype
    gamma_final = model.model.norm.weight.detach().float().cpu()
    proj_gamma_final = scale * ((u_proj * u_proj).T @ gamma_final)
    model.model.norm = _make_unit_rmsnorm(
        target_hidden, rms_eps, device=norm_dev, dtype=norm_dtype, weight=proj_gamma_final
    )

    head_dev = model.lm_head.weight.device
    head_dtype = model.lm_head.weight.dtype
    model.lm_head = nn.Linear(target_hidden, vocab_size, bias=False, device=head_dev, dtype=head_dtype)

    model.config.hidden_size = target_hidden
    model.config.intermediate_size = target_intermediate
    model.config.num_attention_heads = target_q_heads
    model.config.num_key_value_heads = target_kv_heads
    if hasattr(model.model, "config"):
        model.model.config.hidden_size = target_hidden
        model.model.config.intermediate_size = target_intermediate
        model.model.config.num_attention_heads = target_q_heads
        model.model.config.num_key_value_heads = target_kv_heads

    if getattr(model.config, "tie_word_embeddings", True):
        model.tie_weights()
    else:
        with torch.no_grad():
            model.lm_head.weight.copy_(new_emb.weight.to(device=head_dev, dtype=head_dtype))

    new_total, new_non_emb = count_qwen3_params(model)
    report: dict[str, Any] = {
        "mode": "width_pca",
        "orig_layers": n_layers,
        "target_layers": n_layers,
        "orig_hidden": orig_hidden,
        "target_hidden": target_hidden,
        "orig_q_heads": orig_q_heads,
        "target_q_heads": target_q_heads,
        "orig_kv_heads": orig_kv_heads,
        "target_kv_heads": target_kv_heads,
        "orig_intermediate": orig_intermediate,
        "target_intermediate": target_intermediate,
        "orig_total_params": orig_total,
        "orig_non_emb_params": orig_non_emb,
        "new_total_params": new_total,
        "new_non_emb_params": new_non_emb,
        "non_emb_retention_ratio": round(new_non_emb / max(1, orig_non_emb), 4),
    }
    return model, report
