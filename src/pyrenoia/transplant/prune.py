"""Weight-space importance calibration and structured pruning for Qwen3 models."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import Qwen3ForCausalLM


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
