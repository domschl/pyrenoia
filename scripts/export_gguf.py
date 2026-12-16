#!/usr/bin/env python3
"""Merge a PEFT LoRA / QLoRA adapter into BF16 (exact dequant-nf4) and export quantized GGUFs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from pyrenoia.config import load_local_paths


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _dir_size_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _find_converter(explicit: Path | None) -> Path:
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    env_dir = os.environ.get("LLAMA_CPP_DIR")
    if env_dir:
        candidates.append(Path(env_dir) / "convert_hf_to_gguf.py")
    which_conv = shutil.which("convert_hf_to_gguf.py")
    if which_conv:
        candidates.append(Path(which_conv))
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "Could not locate convert_hf_to_gguf.py. Pass --converter-script /path/to/convert_hf_to_gguf.py "
        "or set LLAMA_CPP_DIR."
    )


def merge_lora_to_bf16(
    adapter_dir: Path,
    merged_dir: Path,
    *,
    base_model_override: str | None = None,
    merge_mode: str = "dequant-nf4",
    force: bool = False,
) -> dict[str, Any]:
    """Merge a PEFT LoRA adapter back into clean BF16 safetensors.

    For QLoRA adapters trained on 4-bit NF4 base weights, `merge_mode='dequant-nf4'`
    computes `dequant_NF4(W_0) + (alpha/r) * B @ A`, preserving exact trained behavior
    instead of re-introducing the uncompensated `W_bf16 - dequant_NF4(W_0)` residual.
    """
    cfg_path = adapter_dir / "adapter_config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {adapter_dir}")
    adapter_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    base_model_id = base_model_override or str(adapter_cfg["base_model_name_or_path"])

    if merged_dir.exists() and (merged_dir / "config.json").is_file() and not force:
        print(f"[merge] Reusing existing merged BF16 directory: {merged_dir}", flush=True)
        return {
            "base_model": base_model_id,
            "adapter_dir": str(adapter_dir),
            "merged_dir": str(merged_dir),
            "merge_mode": merge_mode,
            "size_bytes": _dir_size_bytes(merged_dir),
            "reused": True,
        }

    t0 = time.time()
    if merge_mode == "dequant-nf4":
        import bitsandbytes as bnb
        from peft.tuners.lora.bnb import Linear4bit as PeftLinear4bit
        from transformers import BitsAndBytesConfig

        print(f"[merge] Loading NF4 base model '{base_model_id}' for exact QLoRA dequant merge...", flush=True)
        qcfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            quantization_config=qcfg,
            device_map="auto",
            dtype=torch.bfloat16,
            trust_remote_code=False,
        )
        print(f"[merge] Attaching LoRA adapter '{adapter_dir}'...", flush=True)
        peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
        print("[merge] Merging dequant_NF4(W_0) + delta_W into clean BF16 Linear layers...", flush=True)
        replaced = 0
        with torch.no_grad():
            for name, mod in list(peft_model.named_modules()):
                if isinstance(mod, PeftLinear4bit):
                    w_deq = bnb.functional.dequantize_4bit(
                        mod.base_layer.weight.data,
                        mod.base_layer.weight.quant_state,
                    ).to(torch.bfloat16)
                    delta = mod.get_delta_weight("default").to(torch.bfloat16)
                    w_merged = (w_deq + delta).cpu()
                    has_bias = mod.base_layer.bias is not None
                    new_lin = torch.nn.Linear(
                        w_merged.shape[1],
                        w_merged.shape[0],
                        bias=has_bias,
                        dtype=torch.bfloat16,
                        device="cpu",
                    )
                    new_lin.weight.data.copy_(w_merged)
                    if has_bias:
                        new_lin.bias.data.copy_(mod.base_layer.bias.data.to(torch.bfloat16).cpu())
                    parent_name, attr = name.rsplit(".", 1)
                    setattr(peft_model.get_submodule(parent_name), attr, new_lin)
                    replaced += 1
        merged = peft_model.base_model.model.to("cpu")
        for attr in ("quantization_config", "_pre_quantization_dtype"):
            if hasattr(merged.config, attr):
                delattr(merged.config, attr)
        if hasattr(merged, "is_loaded_in_4bit"):
            merged.is_loaded_in_4bit = False
        if hasattr(merged, "is_quantized"):
            merged.is_quantized = False
        print(f"[merge] Replaced {replaced} NF4+LoRA layers with clean BF16 Linear weights.", flush=True)
    else:
        print(f"[merge] Loading BF16 base model '{base_model_id}' on CPU...", flush=True)
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            dtype=torch.bfloat16,
            device_map="cpu",
            trust_remote_code=False,
        )
        print(f"[merge] Attaching LoRA adapter '{adapter_dir}'...", flush=True)
        peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir), device_map="cpu")
        print("[merge] Merging LoRA weights into base BF16 weights...", flush=True)
        merged = peft_model.merge_and_unload()

    merged.eval()
    if merged_dir.exists() and force:
        shutil.rmtree(merged_dir)
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_dir), safe_serialization=True, max_shard_size="4GB")
    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir), trust_remote_code=False)
    tokenizer.save_pretrained(str(merged_dir))

    elapsed = time.time() - t0
    size_bytes = _dir_size_bytes(merged_dir)
    print(
        f"[merge] Saved merged BF16 model ({merge_mode}) -> {merged_dir} "
        f"({size_bytes / 1e9:.2f} GB in {elapsed:.1f}s)",
        flush=True,
    )
    return {
        "base_model": base_model_id,
        "adapter_dir": str(adapter_dir),
        "merged_dir": str(merged_dir),
        "merge_mode": merge_mode,
        "size_bytes": size_bytes,
        "elapsed_sec": round(elapsed, 2),
        "reused": False,
    }


def export_ggufs(
    merged_dir: Path,
    out_dir: Path,
    *,
    stem: str,
    converter_script: Path,
    quant_types: list[str],
    base_outtype: str = "bf16",
    keep_base_gguf: bool = False,
) -> dict[str, Any]:
    """Convert merged HF model to GGUF and quantize with llama-quantize."""
    quantizer = shutil.which("llama-quantize")
    if not quantizer:
        raise FileNotFoundError("llama-quantize not found on PATH.")

    out_dir.mkdir(parents=True, exist_ok=True)
    base_gguf = out_dir / f"{stem}-{base_outtype}.gguf"
    t0 = time.time()
    print(f"[gguf] Converting {merged_dir} -> {base_gguf} ({base_outtype})...", flush=True)
    subprocess.run(
        [
            sys.executable,
            str(converter_script),
            str(merged_dir),
            "--outfile",
            str(base_gguf),
            "--outtype",
            base_outtype,
        ],
        check=True,
    )
    conv_elapsed = time.time() - t0
    print(
        f"[gguf] Base {base_outtype.upper()} GGUF ready: {base_gguf.stat().st_size / 1e9:.2f} GB "
        f"({conv_elapsed:.1f}s)",
        flush=True,
    )

    artifacts: dict[str, Any] = {}
    for qtype in quant_types:
        q_lower = qtype.lower()
        q_path = out_dir / f"{stem}-{q_lower}.gguf"
        qt0 = time.time()
        print(f"[gguf] Quantizing -> {q_path.name} ({qtype})...", flush=True)
        subprocess.run(
            [quantizer, str(base_gguf), str(q_path), qtype],
            check=True,
        )
        q_elapsed = time.time() - qt0
        size_b = q_path.stat().st_size
        artifacts[qtype] = {
            "path": str(q_path),
            "size_bytes": size_b,
            "size_gib": round(size_b / (1024**3), 3),
            "elapsed_sec": round(q_elapsed, 2),
            "sha256": _sha256(q_path),
        }
        print(
            f"[gguf] {qtype}: {size_b / (1024**3):.2f} GiB ({q_elapsed:.1f}s)",
            flush=True,
        )

    if keep_base_gguf:
        size_b = base_gguf.stat().st_size
        artifacts[base_outtype.upper()] = {
            "path": str(base_gguf),
            "size_bytes": size_b,
            "size_gib": round(size_b / (1024**3), 3),
            "elapsed_sec": round(conv_elapsed, 2),
        }
    else:
        base_gguf.unlink(missing_ok=True)

    return artifacts


def main() -> int:
    paths = load_local_paths()
    parser = argparse.ArgumentParser(description="Merge LoRA -> BF16 (dequant-nf4) -> GGUF (Q8_0 / Q6_K / Q4_K_M).")
    parser.add_argument(
        "--adapter",
        type=Path,
        default=paths.runs_dir / "qwen3_4b_sft",
        help="Trained PEFT LoRA adapter directory",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=paths.runs_dir / "release_v1_0_0",
        help="Output release directory",
    )
    parser.add_argument("--stem", type=str, default="pyrenoia-qwen3-4b-v1.0.0")
    parser.add_argument("--base-model", type=str, default=None)
    parser.add_argument("--converter-script", type=Path, default=None)
    parser.add_argument(
        "--merge-mode",
        type=str,
        default="dequant-nf4",
        choices=["dequant-nf4", "bf16"],
        help="Exact QLoRA dequant-nf4 merge (default) or naive bf16 merge",
    )
    parser.add_argument(
        "--quants",
        nargs="+",
        default=["Q8_0", "Q6_K", "Q4_K_M"],
        help="llama-quantize target quantization types",
    )
    parser.add_argument("--base-outtype", type=str, default="bf16", choices=["bf16", "f16"])
    parser.add_argument("--keep-base-gguf", action="store_true")
    parser.add_argument("--force-merge", action="store_true")
    parser.add_argument("--skip-gguf", action="store_true")
    args = parser.parse_args()

    merged_dir = args.out_dir / f"{args.stem}-merged-bf16"
    merge_info = merge_lora_to_bf16(
        args.adapter,
        merged_dir,
        base_model_override=args.base_model,
        merge_mode=args.merge_mode,
        force=args.force_merge,
    )

    gguf_info: dict[str, Any] = {}
    if not args.skip_gguf:
        converter = _find_converter(args.converter_script)
        gguf_info = export_ggufs(
            merged_dir,
            args.out_dir,
            stem=args.stem,
            converter_script=converter,
            quant_types=list(args.quants),
            base_outtype=args.base_outtype,
            keep_base_gguf=args.keep_base_gguf,
        )

    manifest = {
        "release": args.stem,
        "merge": merge_info,
        "gguf": gguf_info,
    }
    manifest_path = args.out_dir / "export_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\n[done] Wrote release manifest -> {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
