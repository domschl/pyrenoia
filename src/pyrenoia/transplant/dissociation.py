"""Contrastive circuit mapping, zero-training dialing, and asymmetric MLP ratio schedules."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import Qwen3ForCausalLM


@dataclass
class CircuitImportance:
    """First-order Taylor importance (mean |a * g_in|) per MLP neuron and attention head."""

    mlp_neuron_imp: dict[int, torch.Tensor]
    attn_head_imp: dict[int, torch.Tensor]
    n_tokens: int


def _get_head_dim(layer: nn.Module, num_heads: int) -> int:
    attn = layer.self_attn
    if hasattr(attn, "head_dim"):
        return int(attn.head_dim)
    o_proj = attn.o_proj
    return int(o_proj.in_features) // num_heads


def _get_num_heads(model: Qwen3ForCausalLM) -> int:
    return int(model.config.num_attention_heads)


def collect_circuit_importance(
    model: Qwen3ForCausalLM,
    batches: Iterable[torch.Tensor],
    device: torch.device | str,
) -> CircuitImportance:
    """Accumulate per-neuron (``mlp.down_proj``) and per-head (``self_attn.o_proj``)
    first-order Taylor importance ``|a * dL/da|`` averaged over tokens.

    Runs in ``fp32`` accumulation on CPU to minimize GPU VRAM usage on 12 GB cards.
    All model parameters are left with ``requires_grad=True`` during the pass so that
    ``register_full_backward_hook`` always receives ``grad_input[0]``, and gradients
    are cleared immediately after each batch.
    """
    dev = torch.device(device)
    was_training = model.training
    model.eval()

    layers = model.model.layers
    num_heads = _get_num_heads(model)
    orig_req_grad: dict[nn.Parameter, bool] = {}
    for p in model.parameters():
        orig_req_grad[p] = p.requires_grad
        p.requires_grad_(True)

    mlp_sums: dict[int, torch.Tensor] = {}
    head_sums: dict[int, torch.Tensor] = {}
    n_tokens = 0

    for layer_idx, layer in enumerate(layers):
        d_ff = int(layer.mlp.down_proj.in_features)
        mlp_sums[layer_idx] = torch.zeros(d_ff, dtype=torch.float32)
        head_sums[layer_idx] = torch.zeros(num_heads, dtype=torch.float32)

    mlp_acts: dict[int, torch.Tensor] = {}
    attn_acts: dict[int, torch.Tensor] = {}
    hooks: list[torch.utils.hooks.RemovableHandle] = []

    def _make_pre_hook(store: dict[int, torch.Tensor], layer_idx: int):
        def _pre_hook(_mod: nn.Module, inputs: tuple[Any, ...]) -> None:
            x = inputs[0].detach()
            if x.ndim > 2:
                x = x.reshape(-1, x.shape[-1])
            store[layer_idx] = x

        return _pre_hook

    def _make_mlp_bwd_hook(layer_idx: int):
        def _bwd_hook(
            _mod: nn.Module,
            grad_input: tuple[torch.Tensor | None, ...],
            _grad_output: tuple[torch.Tensor | None, ...],
        ) -> None:
            g = grad_input[0]
            a = mlp_acts.pop(layer_idx, None)
            if g is None or a is None:
                return
            g_d = g.detach()
            if g_d.ndim > 2:
                g_d = g_d.reshape(-1, g_d.shape[-1])
            score = (a.float() * g_d.float()).abs().sum(dim=0)
            mlp_sums[layer_idx] += score.cpu()

        return _bwd_hook

    def _make_attn_bwd_hook(layer_idx: int, head_dim: int):
        def _bwd_hook(
            _mod: nn.Module,
            grad_input: tuple[torch.Tensor | None, ...],
            _grad_output: tuple[torch.Tensor | None, ...],
        ) -> None:
            g = grad_input[0]
            a = attn_acts.pop(layer_idx, None)
            if g is None or a is None:
                return
            g_d = g.detach()
            if g_d.ndim > 2:
                g_d = g_d.reshape(-1, g_d.shape[-1])
            prod = (a.float() * g_d.float()).abs().reshape(-1, num_heads, head_dim)
            head_sums[layer_idx] += prod.sum(dim=(0, 2)).cpu()

        return _bwd_hook

    for layer_idx, layer in enumerate(layers):
        head_dim = _get_head_dim(layer, num_heads)
        hooks.append(
            layer.mlp.down_proj.register_forward_pre_hook(_make_pre_hook(mlp_acts, layer_idx))
        )
        hooks.append(
            layer.mlp.down_proj.register_full_backward_hook(_make_mlp_bwd_hook(layer_idx))
        )
        hooks.append(
            layer.self_attn.o_proj.register_forward_pre_hook(_make_pre_hook(attn_acts, layer_idx))
        )
        hooks.append(
            layer.self_attn.o_proj.register_full_backward_hook(
                _make_attn_bwd_hook(layer_idx, head_dim)
            )
        )

    use_bf16 = dev.type == "cuda"
    try:
        for batch in batches:
            seqs = batch.to(dev, non_blocking=True)
            if seqs.ndim == 1:
                seqs = seqs.unsqueeze(0)
            if seqs.shape[1] < 2:
                continue
            x = seqs[:, :-1]
            y = seqs[:, 1:]
            n_tokens += int(y.numel())

            model.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(input_ids=x, use_cache=False).logits
                loss = F.cross_entropy(
                    logits.float().reshape(-1, logits.shape[-1]),
                    y.reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
            loss.backward()
            model.zero_grad(set_to_none=True)
            mlp_acts.clear()
            attn_acts.clear()
    finally:
        for h in hooks:
            h.remove()
        mlp_acts.clear()
        attn_acts.clear()
        model.zero_grad(set_to_none=True)
        for p, req in orig_req_grad.items():
            p.requires_grad_(req)
        if was_training:
            model.train()

    denom = float(max(1, n_tokens))
    return CircuitImportance(
        mlp_neuron_imp={k: v / denom for k, v in mlp_sums.items()},
        attn_head_imp={k: v / denom for k, v in head_sums.items()},
        n_tokens=n_tokens,
    )


def _zscore_dict(
    values: dict[int, torch.Tensor], protected_layers: set[int]
) -> dict[int, torch.Tensor]:
    active_vecs = [v for l, v in sorted(values.items()) if l not in protected_layers]
    if not active_vecs:
        return {l: torch.zeros_like(v) for l, v in values.items()}
    cat = torch.cat(active_vecs)
    mean = cat.mean()
    std = cat.std(unbiased=False).clamp_min(1e-12)
    return {l: (v - mean) / std for l, v in values.items()}


def _jaccard_topk(
    a_dict: dict[int, torch.Tensor],
    b_dict: dict[int, torch.Tensor],
    protected_layers: set[int],
    pct: float,
) -> float:
    a_flat: list[torch.Tensor] = []
    b_flat: list[torch.Tensor] = []
    for l in sorted(a_dict.keys()):
        if l in protected_layers:
            continue
        a_flat.append(a_dict[l])
        b_flat.append(b_dict[l])
    if not a_flat:
        return 0.0
    a_cat = torch.cat(a_flat)
    b_cat = torch.cat(b_flat)
    k = max(1, min(a_cat.numel(), round(pct * a_cat.numel())))
    top_a = set(torch.topk(a_cat, k).indices.tolist())
    top_b = set(torch.topk(b_cat, k).indices.tolist())
    union = len(top_a | top_b)
    return float(len(top_a & top_b)) / float(max(1, union))


def _select_disjoint_topk(
    spec_a: dict[int, torch.Tensor],
    spec_b: dict[int, torch.Tensor],
    protected_layers: set[int],
    pct_a: float,
    pct_b: float,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Select strictly disjoint top-k indices for A and B across non-protected layers.

    Enforces ``spec_a > 0`` for A and ``spec_b > 0`` for B (or strict disjointness on ties).
    """
    coords: list[tuple[int, int]] = []
    vals_a: list[torch.Tensor] = []
    vals_b: list[torch.Tensor] = []
    for l in sorted(spec_a.keys()):
        if l in protected_layers:
            continue
        va = spec_a[l]
        vb = spec_b[l]
        for idx in range(va.numel()):
            coords.append((l, idx))
        vals_a.append(va)
        vals_b.append(vb)

    if not vals_a:
        return [], []

    cat_a = torch.cat(vals_a)
    cat_b = torch.cat(vals_b)
    total = int(cat_a.numel())

    k_a = max(0, min(total, round(pct_a * total))) if pct_a > 0.0 else 0
    k_b = max(0, min(total, round(pct_b * total))) if pct_b > 0.0 else 0

    sel_a: list[tuple[int, int]] = []
    used_a: set[int] = set()
    if k_a > 0:
        elig_a = (cat_a > 0).nonzero(as_tuple=False).reshape(-1)
        if elig_a.numel() > 0:
            order_a = elig_a[torch.argsort(cat_a[elig_a], descending=True)][:k_a]
            for flat_idx in order_a.tolist():
                used_a.add(flat_idx)
                sel_a.append(coords[flat_idx])

    sel_b: list[tuple[int, int]] = []
    if k_b > 0:
        elig_mask = cat_b > 0
        if used_a:
            for u in used_a:
                elig_mask[u] = False
        elig_b = elig_mask.nonzero(as_tuple=False).reshape(-1)
        if elig_b.numel() > 0:
            order_b = elig_b[torch.argsort(cat_b[elig_b], descending=True)][:k_b]
            for flat_idx in order_b.tolist():
                sel_b.append(coords[flat_idx])

    return sel_a, sel_b


def _quartile_shares(counts: list[int]) -> dict[str, float]:
    n = len(counts)
    tot = sum(counts)
    if tot <= 0 or n == 0:
        return {"Q1": 0.0, "Q2": 0.0, "Q3": 0.0, "Q4": 0.0}
    q = [0, 0, 0, 0]
    for l, c in enumerate(counts):
        qi = min(3, int(l / n * 4))
        q[qi] += c
    return {
        "Q1": round(100.0 * q[0] / tot, 2),
        "Q2": round(100.0 * q[1] / tot, 2),
        "Q3": round(100.0 * q[2] / tot, 2),
        "Q4": round(100.0 * q[3] / tot, 2),
    }


def rank_contrastive_circuits(
    mem_imp: CircuitImportance,
    reas_imp: CircuitImportance,
    *,
    pct_mem_mlp: float = 0.025,
    pct_mem_heads: float = 0.0,
    pct_reas_mlp: float = 0.015,
    pct_reas_heads: float = 0.025,
    lambda_prot: float = 1.0,
    protected_layers: set[int] | None = None,
) -> dict[str, Any]:
    """Rank disjoint Memory and Reasoning sub-circuits via contrastive z-scored importance."""
    num_layers = len(mem_imp.mlp_neuron_imp)
    if protected_layers is None:
        protected = {0, 1, num_layers - 1} if num_layers >= 3 else set()
    else:
        protected = set(protected_layers)

    z_mem_mlp = _zscore_dict(mem_imp.mlp_neuron_imp, protected)
    z_reas_mlp = _zscore_dict(reas_imp.mlp_neuron_imp, protected)
    spec_mem_mlp = {l: z_mem_mlp[l] - lambda_prot * z_reas_mlp[l] for l in z_mem_mlp}
    spec_reas_mlp = {l: z_reas_mlp[l] - lambda_prot * z_mem_mlp[l] for l in z_reas_mlp}

    z_mem_head = _zscore_dict(mem_imp.attn_head_imp, protected)
    z_reas_head = _zscore_dict(reas_imp.attn_head_imp, protected)
    spec_mem_head = {l: z_mem_head[l] - lambda_prot * z_reas_head[l] for l in z_mem_head}
    spec_reas_head = {l: z_reas_head[l] - lambda_prot * z_mem_head[l] for l in z_reas_head}

    mem_mlp, reas_mlp = _select_disjoint_topk(
        spec_mem_mlp, spec_reas_mlp, protected, pct_mem_mlp, pct_reas_mlp
    )
    mem_heads, reas_heads = _select_disjoint_topk(
        spec_mem_head, spec_reas_head, protected, pct_mem_heads, pct_reas_heads
    )

    mlp_overlap = len(set(mem_mlp) & set(reas_mlp))
    head_overlap = len(set(mem_heads) & set(reas_heads))

    total_mlp = sum(v.numel() for v in mem_imp.mlp_neuron_imp.values())
    total_heads = sum(v.numel() for v in mem_imp.attn_head_imp.values())

    layer_anatomy: list[dict[str, Any]] = []
    mem_mlp_counts = [0] * num_layers
    mem_head_counts = [0] * num_layers
    reas_mlp_counts = [0] * num_layers
    reas_head_counts = [0] * num_layers
    for l, _ in mem_mlp:
        mem_mlp_counts[l] += 1
    for l, _ in mem_heads:
        mem_head_counts[l] += 1
    for l, _ in reas_mlp:
        reas_mlp_counts[l] += 1
    for l, _ in reas_heads:
        reas_head_counts[l] += 1

    mem_combined = [mem_mlp_counts[l] + 20 * mem_head_counts[l] for l in range(num_layers)]
    reas_combined = [reas_mlp_counts[l] + 20 * reas_head_counts[l] for l in range(num_layers)]

    for l in range(num_layers):
        layer_anatomy.append(
            {
                "layer": l,
                "protected": l in protected,
                "mean_mlp_imp_mem": round(float(mem_imp.mlp_neuron_imp[l].mean().item()), 6),
                "mean_mlp_imp_reas": round(float(reas_imp.mlp_neuron_imp[l].mean().item()), 6),
                "mean_head_imp_mem": round(float(mem_imp.attn_head_imp[l].mean().item()), 6),
                "mean_head_imp_reas": round(float(reas_imp.attn_head_imp[l].mean().item()), 6),
                "n_selected_mem_mlp": mem_mlp_counts[l],
                "n_selected_mem_heads": mem_head_counts[l],
                "n_selected_reas_mlp": reas_mlp_counts[l],
                "n_selected_reas_heads": reas_head_counts[l],
            }
        )

    return {
        "num_layers": num_layers,
        "protected_layers": sorted(protected),
        "lambda_prot": lambda_prot,
        "pct_mem_mlp": pct_mem_mlp,
        "pct_mem_heads": pct_mem_heads,
        "pct_reas_mlp": pct_reas_mlp,
        "pct_reas_heads": pct_reas_heads,
        "total_mlp_neurons": total_mlp,
        "total_attn_heads": total_heads,
        "mem_mlp": mem_mlp,
        "mem_heads": mem_heads,
        "reas_mlp": reas_mlp,
        "reas_heads": reas_heads,
        "overlap_stats": {
            "raw_top2pct_mlp_jaccard": round(
                _jaccard_topk(mem_imp.mlp_neuron_imp, reas_imp.mlp_neuron_imp, protected, 0.02),
                4,
            ),
            "raw_top2pct_head_jaccard": round(
                _jaccard_topk(mem_imp.attn_head_imp, reas_imp.attn_head_imp, protected, 0.02),
                4,
            ),
            "mlp_overlap_count": mlp_overlap,
            "head_overlap_count": head_overlap,
            "overlap_count": mlp_overlap + head_overlap,
        },
        "quartiles": {
            "mem_mlp": _quartile_shares(mem_mlp_counts),
            "mem_heads": _quartile_shares(mem_head_counts),
            "reas_mlp": _quartile_shares(reas_mlp_counts),
            "reas_heads": _quartile_shares(reas_head_counts),
            "mem_combined": _quartile_shares(mem_combined),
            "reas_combined": _quartile_shares(reas_combined),
        },
        "layer_anatomy": layer_anatomy,
    }


def snapshot_dial_weights(model: Qwen3ForCausalLM) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Clone ``mlp.down_proj.weight`` and ``self_attn.o_proj.weight`` per layer to CPU."""
    snap: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for layer_idx, layer in enumerate(model.model.layers):
        snap[layer_idx] = (
            layer.mlp.down_proj.weight.detach().clone().cpu(),
            layer.self_attn.o_proj.weight.detach().clone().cpu(),
        )
    return snap


@torch.no_grad()
def restore_dial_weights(
    model: Qwen3ForCausalLM,
    snapshot: dict[int, tuple[torch.Tensor, torch.Tensor]],
) -> None:
    """Restore ``mlp.down_proj.weight`` and ``self_attn.o_proj.weight`` from CPU snapshot."""
    for layer_idx, (w_down, w_o) in snapshot.items():
        layer = model.model.layers[layer_idx]
        layer.mlp.down_proj.weight.data.copy_(
            w_down.to(device=layer.mlp.down_proj.weight.device, dtype=layer.mlp.down_proj.weight.dtype)
        )
        layer.self_attn.o_proj.weight.data.copy_(
            w_o.to(device=layer.self_attn.o_proj.weight.device, dtype=layer.self_attn.o_proj.weight.dtype)
        )


@torch.no_grad()
def apply_circuit_dial(
    model: Qwen3ForCausalLM,
    selection: dict[str, Any],
    *,
    mem_scale: float = 0.0,
    reas_scale: float = 0.0,
    base_snapshot: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> dict[str, Any]:
    """Scale selected Memory and Reasoning neurons/heads by ``(1.0 - scale)``.

    ``scale = 1.0`` fully ablates (zeroes), ``scale = 0.0`` leaves unchanged,
    and negative values (e.g. ``scale = -0.25``) boost by ``1.25×``.
    """
    if base_snapshot is not None:
        restore_dial_weights(model, base_snapshot)

    num_heads = _get_num_heads(model)
    mem_mult = 1.0 - float(mem_scale)
    reas_mult = 1.0 - float(reas_scale)

    if mem_scale != 0.0:
        for layer_idx, neuron_idx in selection.get("mem_mlp", []):
            w = model.model.layers[layer_idx].mlp.down_proj.weight.data
            w[:, neuron_idx] *= mem_mult
        for layer_idx, head_idx in selection.get("mem_heads", []):
            layer = model.model.layers[layer_idx]
            head_dim = _get_head_dim(layer, num_heads)
            w = layer.self_attn.o_proj.weight.data
            w[:, head_idx * head_dim : (head_idx + 1) * head_dim] *= mem_mult

    if reas_scale != 0.0:
        for layer_idx, neuron_idx in selection.get("reas_mlp", []):
            w = model.model.layers[layer_idx].mlp.down_proj.weight.data
            w[:, neuron_idx] *= reas_mult
        for layer_idx, head_idx in selection.get("reas_heads", []):
            layer = model.model.layers[layer_idx]
            head_dim = _get_head_dim(layer, num_heads)
            w = layer.self_attn.o_proj.weight.data
            w[:, head_idx * head_dim : (head_idx + 1) * head_dim] *= reas_mult

    return {
        "mem_scale": round(float(mem_scale), 4),
        "reas_scale": round(float(reas_scale), 4),
        "mem_multiplier": round(mem_mult, 4),
        "reas_multiplier": round(reas_mult, 4),
        "n_mem_mlp": len(selection.get("mem_mlp", [])),
        "n_mem_heads": len(selection.get("mem_heads", [])),
        "n_reas_mlp": len(selection.get("reas_mlp", [])),
        "n_reas_heads": len(selection.get("reas_heads", [])),
    }


def build_asymmetric_mlp_ratios(
    num_layers: int,
    *,
    mode: str = "bookend_strip",
    anatomy: list[dict[str, Any]] | None = None,
    target_mean: float = 0.50,
) -> list[float]:
    """Build per-layer MLP parameter retention ratios for asymmetric K-FAC SVD.

    - ``mode="bookend_strip"``: for 28L Qwen3-1.7B, ``L0–L1=1.00``, ``L2–L6=0.30``,
      ``L7–L20=0.65``, ``L21–L26=0.20``, ``L27=0.50`` (mean ``0.511``). Generalized
      by fractional depth for other layer counts.
    - ``mode="anatomy_guided"``: maps per-layer ``(reas_share - mem_share)`` on
      non-protected layers linearly into ``[0.20, 0.80]``, keeps ``L0–L1=1.00`` and
      ``L_{N-1}=0.50``, and shifts/rescales non-protected layers so the overall mean
      matches ``target_mean``.
    """
    if num_layers <= 0:
        raise ValueError(f"num_layers must be positive, got {num_layers}")

    if mode == "bookend_strip":
        if num_layers == 28:
            ratios = []
            for l in range(28):
                if l <= 1:
                    ratios.append(1.00)
                elif l <= 6:
                    ratios.append(0.30)
                elif l <= 20:
                    ratios.append(0.65)
                elif l <= 26:
                    ratios.append(0.20)
                else:
                    ratios.append(0.50)
            return ratios

        ratios = []
        for l in range(num_layers):
            if l <= 1:
                ratios.append(1.00)
            elif l == num_layers - 1:
                ratios.append(0.50)
            else:
                frac = l / float(num_layers)
                if frac < 0.25:
                    ratios.append(0.30)
                elif frac < 0.75:
                    ratios.append(0.65)
                else:
                    ratios.append(0.20)
        return ratios

    if mode == "anatomy_guided":
        if not anatomy or len(anatomy) != num_layers:
            raise ValueError("anatomy with length num_layers is required for mode='anatomy_guided'")
        protected = {0, 1, num_layers - 1} if num_layers >= 3 else set()
        mem_vals = [float(a["n_selected_mem_mlp"] + 20 * a["n_selected_mem_heads"]) for a in anatomy]
        reas_vals = [
            float(a["n_selected_reas_mlp"] + 20 * a["n_selected_reas_heads"]) for a in anatomy
        ]
        mem_tot = max(1.0, sum(mem_vals))
        reas_tot = max(1.0, sum(reas_vals))
        scores = {
            l: (reas_vals[l] / reas_tot) - (mem_vals[l] / mem_tot)
            for l in range(num_layers)
            if l not in protected
        }
        if not scores:
            return [round(target_mean, 4)] * num_layers
        s_min = min(scores.values())
        s_max = max(scores.values())
        span = s_max - s_min

        ratios = [1.00 if l <= 1 else 0.50 for l in range(num_layers)]
        if span <= 1e-12:
            raw_mid = {l: target_mean for l in scores}
        else:
            raw_mid = {l: 0.20 + 0.60 * ((s - s_min) / span) for l, s in scores.items()}

        # Adjust non-protected layers to hit target_mean overall (clamped to [0.15, 1.00])
        fixed_sum = sum(ratios[l] for l in protected)
        desired_mid_sum = target_mean * num_layers - fixed_sum
        mid_keys = list(scores.keys())
        mid_vals = {l: raw_mid[l] for l in mid_keys}
        for _ in range(12):
            cur_sum = sum(mid_vals.values())
            if cur_sum <= 1e-12:
                break
            scale = desired_mid_sum / cur_sum
            mid_vals = {l: max(0.15, min(1.00, v * scale)) for l, v in mid_vals.items()}
            if abs(sum(mid_vals.values()) - desired_mid_sum) < 1e-4:
                break
        for l, v in mid_vals.items():
            ratios[l] = round(v, 4)
        return ratios

    raise ValueError(f"Unsupported asymmetric ratio mode: {mode}")
