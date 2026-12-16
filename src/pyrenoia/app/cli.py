"""Interactive local Markdown research CLI powered by Qwen3 cognitive cores + Hybrid EmbeddingGemma 2/BM25."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import torch

from pyrenoia.app.demo import MULTILINGUAL_DEMO_QUESTIONS, build_multilingual_demo_library
from pyrenoia.app.tui import ResearchTUI
from pyrenoia.config import load_local_paths
from pyrenoia.harness import load_any_model, run_harness_rollout
from pyrenoia.tools import EmbeddingGemma2Embedder, HybridMarkdownIndex, ToolExecutor
from pyrenoia.tools.dsl import safe_dsl
from pyrenoia.tools.rollout import RolloutTrace

_DEFAULT_CHECKPOINT_CANDIDATES: tuple[str, ...] = (
    "release_v1_1_0/pyrenoia-qwen3-4b-v1.1.0-q6_k.gguf",
    "release_v1_1_0/pyrenoia-qwen3-4b-v1.1.0-q8_0.gguf",
    "release_v1_1_0/pyrenoia-qwen3-4b-v1.1.0-q4_k_m.gguf",
    "release_v1_0_0/pyrenoia-qwen3-4b-v1.0.0-q6_k.gguf",
    "release_v1_0_0/pyrenoia-qwen3-4b-v1.0.0-q8_0.gguf",
    "release_v1_0_0/pyrenoia-qwen3-4b-v1.0.0-q4_k_m.gguf",
    "release_v1_0_0/pyrenoia-qwen3-4b-v1.0.0-merged-bf16",
    "qwen3_4b_sft",
    "stage2_6_qwen3_4b_sft",
)


def has_embeddinggemma2_runtime() -> bool:
    """Return True if sentence_transformers is installed for EmbeddingGemma 2."""
    return importlib.util.find_spec("sentence_transformers") is not None


def resolve_default_checkpoint(runs_dir: Path | None = None) -> Path:
    """Locate the highest-priority local pyrenoia checkpoint or GGUF automatically."""
    root = runs_dir or load_local_paths().runs_dir
    for rel in _DEFAULT_CHECKPOINT_CANDIDATES:
        cand = root / rel
        if cand.exists():
            return cand
    raise FileNotFoundError(
        f"No default checkpoint found under {root}. Pass --checkpoint <path.gguf | http://host:port | hf-model-or-dir>."
    )


def _open_hybrid_index(
    index_dir: Path | None,
    *,
    use_embeddinggemma2: bool | None = None,
    mrl_dim: int = 256,
) -> HybridMarkdownIndex | None:
    """Open an existing HybridMarkdownIndex, auto-attaching EmbeddingGemma 2 when vectors are present."""
    if index_dir is None:
        return None
    if not index_dir.exists():
        raise FileNotFoundError(
            f"Index directory does not exist: {index_dir}. "
            f"Build one first with `pyrenoia index <markdown_dir> --use-embeddinggemma2`."
        )
    if not (index_dir / "index.sqlite").is_file():
        hint_path = load_local_paths().data_dir / "index" / index_dir.name
        hint = (
            f" Did you mean `--index {hint_path}`?"
            if (hint_path / "index.sqlite").is_file()
            else f" First run `pyrenoia index {index_dir} --use-embeddinggemma2`, then pass `--index data/index/{index_dir.name}`."
        )
        raise FileNotFoundError(f"No built index found at {index_dir} (missing index.sqlite).{hint}")
    probe = HybridMarkdownIndex(index_dir, embedder=None)
    meta = probe.load_meta()
    idx_has_vecs = probe.has_vectors
    idx_dim = probe.vector_dim or (int(meta["mrl_dim"]) if isinstance(meta.get("mrl_dim"), int) else mrl_dim)
    probe.close()

    want_dense = idx_has_vecs if use_embeddinggemma2 is None else (use_embeddinggemma2 and idx_has_vecs)
    embedder: EmbeddingGemma2Embedder | None = None
    if want_dense:
        if has_embeddinggemma2_runtime():
            embedder = EmbeddingGemma2Embedder(mrl_dim=idx_dim)
        else:
            print(
                "[note] Index contains dense vectors, but 'sentence-transformers' is not installed "
                "(run `uv sync --extra dev --extra retrieval`). Falling back to script-aware BM25."
            )
    return HybridMarkdownIndex(index_dir, embedder=embedder)


def ensure_multilingual_demo_index(
    *,
    use_embeddinggemma2: bool = True,
    mrl_dim: int = 256,
    rebuild: bool = False,
) -> tuple[Path, Path]:
    """Build and index the 9-language / 6-script public-domain demo library if needed."""
    paths = load_local_paths()
    demo_dir = paths.data_dir / "demo_multilingual"
    index_dir = paths.data_dir / "index" / "demo_multilingual"
    if rebuild or not demo_dir.exists() or not any(demo_dir.glob("*.md")):
        build_multilingual_demo_library(demo_dir)

    want_dense = use_embeddinggemma2 and has_embeddinggemma2_runtime()
    need_index = rebuild or not (index_dir / "index.sqlite").exists()
    if not need_index and want_dense and not (index_dir / "embeddings.npy").exists():
        need_index = True
    if need_index:
        print(
            f"[demo] Indexing 9-language public demo library -> {index_dir} "
            f"(EmbeddingGemma 2={'ON' if want_dense else 'OFF'}) ...",
            flush=True,
        )
        stats = build_markdown_index(
            demo_dir,
            index_dir,
            use_embeddinggemma2=want_dense,
            mrl_dim=mrl_dim,
            chunk_chars=1000,
        )
        print(
            f"[demo] Ready: {stats['docs']} docs, {stats['chunks']} chunks, vectors={bool(stats['has_vectors'])}.",
            flush=True,
        )
    return demo_dir, index_dir


def build_markdown_index(
    markdown_dirs: Path | list[Path],
    index_dir: Path,
    *,
    use_embeddinggemma2: bool = False,
    mrl_dim: int = 256,
    chunk_chars: int = 1000,
    clean_html: bool = True,
) -> dict[str, int]:
    embedder = EmbeddingGemma2Embedder(mrl_dim=mrl_dim, compile_model=True) if use_embeddinggemma2 else None
    index = HybridMarkdownIndex(index_dir, embedder=embedder)
    try:
        stats = index.index_markdown_directory(
            markdown_dirs, chunk_chars=chunk_chars, clean_html=clean_html
        )
    finally:
        index.close()
    return stats


def _collect_sources(index: HybridMarkdownIndex | None, doc_ids: list[str] | set[str]) -> list[dict[str, object]]:
    if index is None:
        return []
    out: list[dict[str, object]] = []
    for did in sorted(set(doc_ids)):
        doc = index.read(did, start=0, length=500)
        if "error" in doc:
            out.append({"doc_id": did, "error": doc["error"]})
        else:
            out.append(doc)
    return out


def _describe_index(index: HybridMarkdownIndex | None) -> tuple[str, int, int]:
    """Return (human-readable status line, doc_count, chunk_count) for chat startup feedback."""
    if index is None:
        return "none (pure cognitive core + pyrenoia-DSL)", 0, 0
    vec_tag = (
        f"EmbeddingGemma2({index.vector_dim}d) + Script-BM25"
        if (index.embedder is not None and index.has_vectors)
        else "Script-BM25"
    )
    meta = index.load_meta()
    n_docs = int(meta["docs"]) if isinstance(meta.get("docs"), int) else len(index.list_docs(limit=1_000_000))
    n_chunks = int(meta["chunks"]) if isinstance(meta.get("chunks"), int) else 0
    count_str = f"{n_docs:,} docs, {n_chunks:,} chunks" if n_chunks else f"{n_docs:,} docs"
    return f"{index.db_path} ({count_str} | {vec_tag})", n_docs, n_chunks


def run_single_query(
    checkpoint_path: str | Path,
    question: str,
    index_dir: Path | None = None,
    *,
    adapter_path: Path | None = None,
    load_in_4bit: bool = False,
    compact_threshold_tokens: int | None = None,
    use_embeddinggemma2: bool | None = None,
    mrl_dim: int = 256,
    temperature: float = 0.0,
    show_sources: bool = False,
    show_think: bool = True,
    show_trace: bool = True,
    plain: bool = False,
) -> RolloutTrace | None:
    tui = ResearchTUI(plain=plain)
    index = _open_hybrid_index(index_dir, use_embeddinggemma2=use_embeddinggemma2, mrl_dim=mrl_dim)
    model: Any = None
    try:
        ret_tag, n_docs, _ = _describe_index(index)
        if index is not None:
            if n_docs == 0:
                tui.print_info(
                    f"[warning] Index database {index.db_path} is empty (0 documents indexed).",
                    style="bold yellow",
                )
            else:
                tui.print_info(f"[index] {ret_tag}", style="cyan")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, tokenizer, _ = load_any_model(
            checkpoint_path,
            device=device,
            adapter_path=adapter_path,
            load_in_4bit=load_in_4bit,
        )
        model.eval()
        trace = run_harness_rollout(
            model,
            tokenizer,
            question,
            ToolExecutor(index),
            device,
            max_tool_turns=4,
            max_new_tokens_per_turn=220,
            temperature=temperature,
            compact_threshold_tokens=compact_threshold_tokens,
        )
        tui.render_trace(trace, show_think=show_think, show_trace=show_trace, show_question=True)
        if show_sources and index is not None:
            tui.print_sources(_collect_sources(index, trace.cited_doc_ids or trace.retrieved_doc_ids))
        return trace
    finally:
        if index is not None:
            index.close()
        if model is not None and hasattr(model, "close"):
            model.close()


def _load_examples(demo_dir: Path | None = None) -> list[dict[str, str]]:
    questions: list[dict[str, str]] = list(MULTILINGUAL_DEMO_QUESTIONS)
    if demo_dir is not None and (demo_dir / "_demo_questions.json").exists():
        try:
            loaded = json.loads((demo_dir / "_demo_questions.json").read_text(encoding="utf-8"))
            if isinstance(loaded, list) and loaded:
                questions = loaded
        except (OSError, json.JSONDecodeError):
            pass
    return questions


def run_interactive_chat(
    checkpoint_path: str | Path,
    index_dir: Path | None = None,
    *,
    adapter_path: Path | None = None,
    load_in_4bit: bool = False,
    compact_threshold_tokens: int | None = None,
    use_embeddinggemma2: bool | None = None,
    mrl_dim: int = 256,
    temperature: float = 0.0,
    demo_dir: Path | None = None,
    show_think: bool = True,
    show_trace: bool = True,
    plain: bool = False,
) -> None:
    tui = ResearchTUI(plain=plain)
    index = _open_hybrid_index(index_dir, use_embeddinggemma2=use_embeddinggemma2, mrl_dim=mrl_dim)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, meta = load_any_model(
        checkpoint_path,
        device=device,
        adapter_path=adapter_path,
        load_in_4bit=load_in_4bit,
    )
    model.eval()

    executor = ToolExecutor(index)
    model_name = getattr(model, "model_name", str(checkpoint_path))
    backend = str(meta.get("backend", "hf"))
    ret_tag, n_docs, _ = _describe_index(index)
    tui.print_banner(
        model_name=model_name,
        params_m=model.num_parameters() / 1e6,
        backend=backend,
        device=str(device),
        mode_tag="4-tool + pyrenoia-DSL",
        index_tag=ret_tag,
    )
    if index is not None and n_docs == 0:
        tui.print_info(
            f"[warning] Index database {index.db_path} is empty (0 documents indexed). "
            "Rebuild it with `pyrenoia index <markdown_dir> --use-embeddinggemma2`.",
            style="bold yellow",
        )
    if demo_dir is not None:
        tui.print_examples(_load_examples(demo_dir))

    last_trace: RolloutTrace | None = None

    try:
        while True:
            try:
                question = input("\nYou> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not question:
                continue
            low = question.lower()
            if low in {"exit", "quit", ":q", "/quit", "/exit"}:
                break
            if low == "/help":
                tui.print_help()
                continue
            if low == "/think":
                show_think = not show_think
                tui.print_info(f"[think] {'ON' if show_think else 'OFF'}", style="cyan")
                continue
            if low == "/trace":
                show_trace = not show_trace
                tui.print_info(f"[trace] {'ON' if show_trace else 'OFF'}", style="yellow")
                continue
            if low == "/examples":
                tui.print_examples(_load_examples(demo_dir))
                continue
            if low == "/sources":
                if last_trace is None:
                    tui.print_info("[sources] Ask a question first.")
                else:
                    tui.print_sources(_collect_sources(index, last_trace.cited_doc_ids or last_trace.retrieved_doc_ids))
                continue
            if low.startswith("/docs"):
                if index is None:
                    tui.print_info("[docs] No index mounted.")
                else:
                    flt = question[5:].strip()
                    tui.print_docs(index.list_docs(filter_text=flt, limit=30))
                continue
            if low.startswith("/search "):
                if index is None:
                    tui.print_info("[search] No index mounted.")
                else:
                    q = question[8:].strip()
                    tui.print_search_hits(index.search(q, k=5))
                continue
            if low.startswith("/calc "):
                expr = question[6:].strip()
                try:
                    tui.print_info(f"[pyrenoia-DSL] {expr}  =>  {safe_dsl(expr)}", style="bold green")
                except Exception as exc:  # noqa: BLE001
                    tui.print_info(f"[pyrenoia-DSL error] {exc}", style="bold red")
                continue

            trace = run_harness_rollout(
                model,
                tokenizer,
                question,
                executor,
                device,
                max_tool_turns=4,
                max_new_tokens_per_turn=220,
                temperature=temperature,
                compact_threshold_tokens=compact_threshold_tokens,
            )
            last_trace = trace
            tui.render_trace(trace, show_think=show_think, show_trace=show_trace, show_question=False)
    finally:
        if index is not None:
            index.close()
        if model is not None and hasattr(model, "close"):
            model.close()
