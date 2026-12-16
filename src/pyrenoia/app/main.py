"""Console entry point (`pyrenoia`) for local Markdown indexing and interactive research chat."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

# Keep Triton FP fusion enabled by default (silences PyTorch/Triton deprecation warning)
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

from pyrenoia.app.cli import (
    build_markdown_index,
    ensure_multilingual_demo_index,
    has_embeddinggemma2_runtime,
    resolve_default_checkpoint,
    run_interactive_chat,
    run_single_query,
)
from pyrenoia.config import load_local_paths


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="pyrenoia",
        description="pyrenoia (Greek pyren 'kernel' + dianoia 'reasoning') — local grounded research CLI.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # 1. index
    p_idx = sub.add_parser(
        "index",
        help="Index one or more folders of Markdown files (HTML-cleaned, script-aware BM25 + EmbeddingGemma 2)",
    )
    p_idx.add_argument("markdown_dirs", type=Path, nargs="+", help="One or more Markdown folders (e.g. books + notes)")
    p_idx.add_argument("--out", type=Path, default=None)
    p_idx.add_argument(
        "--use-embeddinggemma2",
        action="store_true",
        help="Encode chunks with google/embeddinggemma-2 (recommended for multilingual / semantic retrieval)",
    )
    p_idx.add_argument("--mrl-dim", type=int, default=256)
    p_idx.add_argument("--chunk-chars", type=int, default=1000)
    p_idx.add_argument("--no-clean-html", action="store_true", help="Disable HTML styling stripper before indexing")

    # 2. chat
    p_chat = sub.add_parser("chat", help="Start an interactive local research session")
    p_chat.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to .gguf file, external llama-server http(s):// URL, or HF model ID/dir",
    )
    p_chat.add_argument("--adapter", type=Path, default=None, help="Optional PEFT LoRA adapter directory")
    p_chat.add_argument("--4bit", dest="load_in_4bit", action="store_true", help="Load HF model in 4-bit NF4")
    p_chat.add_argument("--compact-tokens", type=int, default=None, help="Trigger <|notes|> compaction above N tokens")
    p_chat.add_argument("--index", type=Path, default=None, help="Path to built Markdown index directory")
    p_chat.add_argument(
        "--demo",
        action="store_true",
        help="Auto-build & mount the 9-language / 6-script public-domain Markdown demo library",
    )
    p_chat.add_argument("--rebuild-demo", action="store_true", help="Force rebuilding the --demo index")
    p_chat.add_argument(
        "--use-embeddinggemma2",
        action="store_true",
        help="Force EmbeddingGemma 2 dense retrieval (auto-detected if index contains embeddings.npy)",
    )
    p_chat.add_argument("--bm25-only", action="store_true", help="Disable EmbeddingGemma 2 and use script-aware BM25 only")
    p_chat.add_argument("--mrl-dim", type=int, default=256)
    p_chat.add_argument("--temperature", type=float, default=0.0)
    p_chat.add_argument("--ask", type=str, default=None, help="Run a single non-interactive query and exit")
    p_chat.add_argument("--show-sources", action="store_true", help="Print retrieved/cited source snippets with --ask")
    p_chat.add_argument("--no-think", action="store_true", help="Hide <|think|> reasoning panels by default")
    p_chat.add_argument("--no-trace", action="store_true", help="Hide <|call|> tool/DSL trace panels by default")
    p_chat.add_argument("--plain", action="store_true", help="Disable Rich TUI styling (plain text output)")

    args = parser.parse_args()
    paths = load_local_paths()

    if args.cmd == "index":
        out_dir = args.out or (paths.data_dir / "index" / args.markdown_dirs[0].name)
        want_dense = args.use_embeddinggemma2
        if want_dense and not has_embeddinggemma2_runtime():
            raise SystemExit(
                "EmbeddingGemma 2 requested, but 'sentence-transformers' is not installed. "
                "Run: uv sync --extra dev --extra retrieval"
            )
        stats = build_markdown_index(
            args.markdown_dirs,
            out_dir,
            use_embeddinggemma2=want_dense,
            mrl_dim=args.mrl_dim,
            chunk_chars=args.chunk_chars,
            clean_html=not args.no_clean_html,
        )
        print(
            f"Indexed {stats['docs']} docs ({stats['chunks']} chunks, vectors={bool(stats['has_vectors'])}) -> {out_dir}"
        )
        return 0

    # chat
    ckpt_path = args.checkpoint or resolve_default_checkpoint(paths.runs_dir)
    index_dir = args.index
    demo_dir: Path | None = None

    if args.demo:
        demo_dir, index_dir = ensure_multilingual_demo_index(
            use_embeddinggemma2=not args.bm25_only,
            mrl_dim=args.mrl_dim,
            rebuild=args.rebuild_demo,
        )

    dense_flag: bool | None
    if args.bm25_only:
        dense_flag = False
    elif args.use_embeddinggemma2:
        dense_flag = True
    else:
        dense_flag = None  # Auto-detect from index embeddings.npy

    if args.ask is not None:
        run_single_query(
            ckpt_path,
            args.ask,
            index_dir=index_dir,
            adapter_path=args.adapter,
            load_in_4bit=args.load_in_4bit,
            compact_threshold_tokens=args.compact_tokens,
            use_embeddinggemma2=dense_flag,
            mrl_dim=args.mrl_dim,
            temperature=args.temperature,
            show_sources=args.show_sources,
            show_think=not args.no_think,
            show_trace=not args.no_trace,
            plain=args.plain,
        )
        return 0

    run_interactive_chat(
        ckpt_path,
        index_dir=index_dir,
        adapter_path=args.adapter,
        load_in_4bit=args.load_in_4bit,
        compact_threshold_tokens=args.compact_tokens,
        use_embeddinggemma2=dense_flag,
        mrl_dim=args.mrl_dim,
        temperature=args.temperature,
        demo_dir=demo_dir,
        show_think=not args.no_think,
        show_trace=not args.no_trace,
        plain=args.plain,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
