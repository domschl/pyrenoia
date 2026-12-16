"""Console entry point (`pyrenoia`) for local Markdown indexing and interactive research chat."""

from __future__ import annotations

import argparse
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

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
from pyrenoia.config import load_client_config, load_local_paths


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
    p_chat.add_argument("--config", type=Path, default=None, help="Path to TOML config file (overrides ./pyrenoia.toml)")
    p_chat.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to .gguf file, external llama-server http(s):// URL, or HF model ID/dir",
    )
    p_chat.add_argument("--adapter", type=Path, default=None, help="Optional PEFT LoRA adapter directory")
    p_chat.add_argument("--4bit", dest="load_in_4bit", action="store_true", default=None, help="Load HF model in 4-bit NF4")
    p_chat.add_argument("--ctx-size", type=int, default=None, help="Context window size for llama-server / HF model (default: 4096)")
    p_chat.add_argument("--ngl", type=int, default=None, help="GPU layers for managed llama-server (-ngl)")
    p_chat.add_argument("--threads", type=int, default=None, help="CPU threads for managed llama-server")
    p_chat.add_argument("--api-key", type=str, default=None, help="Optional Bearer API key for external llama-server")
    p_chat.add_argument("--max-tool-turns", type=int, default=None, help="Maximum tool calls per user turn (default: 6)")
    p_chat.add_argument("--compact-tokens", type=int, default=None, help="Trigger <|notes|> compaction above N tokens (default: 2600)")
    p_chat.add_argument("--no-compact", action="store_true", help="Disable automatic <|notes|> context compaction")
    p_chat.add_argument("--thorough", action="store_true", default=None, help="Enable multi-avenue abstention-retry gate")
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
    p_chat.add_argument("--mrl-dim", type=int, default=None)
    p_chat.add_argument("--search-k", type=int, default=None, help="Default search results per query (default: 4)")
    p_chat.add_argument("--max-chunks-per-doc", type=int, default=None, help="Max chunks per document in search results (default: 2)")
    p_chat.add_argument("--temperature", type=float, default=None)
    p_chat.add_argument("--ask", type=str, default=None, help="Run a single non-interactive query and exit")
    p_chat.add_argument("--show-sources", action="store_true", help="Print retrieved/cited source snippets with --ask")
    p_chat.add_argument("--no-think", action="store_true", help="Hide <|think|> reasoning panels by default")
    p_chat.add_argument("--no-trace", action="store_true", help="Hide <|call|> tool/DSL trace panels by default")
    p_chat.add_argument("--plain", action="store_true", default=None, help="Disable Rich TUI styling (plain text output)")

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

    # chat: resolve layered TOML + env + CLI configuration
    cli_overrides: dict[str, Any] = {
        "checkpoint": args.checkpoint,
        "adapter": args.adapter,
        "load_in_4bit": args.load_in_4bit,
        "ctx_size": args.ctx_size,
        "n_gpu_layers": args.ngl,
        "threads": args.threads,
        "api_key": args.api_key,
        "max_tool_turns": args.max_tool_turns,
        "compact_tokens": 0 if args.no_compact else args.compact_tokens,
        "thorough": args.thorough,
        "index": args.index,
        "mrl_dim": args.mrl_dim,
        "search_k": args.search_k,
        "max_chunks_per_doc": args.max_chunks_per_doc,
        "temperature": args.temperature,
        "plain": args.plain,
    }
    if args.bm25_only:
        cli_overrides["use_embeddinggemma2"] = False
    elif args.use_embeddinggemma2:
        cli_overrides["use_embeddinggemma2"] = True
    if args.no_think:
        cli_overrides["show_think"] = False
    if args.no_trace:
        cli_overrides["show_trace"] = False

    cfg = load_client_config(config_path=args.config, cli_overrides=cli_overrides)

    ckpt_path: str | Path = cfg.checkpoint or resolve_default_checkpoint(paths.runs_dir)
    index_dir = cfg.index
    demo_dir: Path | None = None

    if args.demo:
        demo_dir, index_dir = ensure_multilingual_demo_index(
            use_embeddinggemma2=(cfg.use_embeddinggemma2 is not False),
            mrl_dim=cfg.mrl_dim,
            rebuild=args.rebuild_demo,
        )

    cfg = replace(cfg, checkpoint=str(ckpt_path), index=index_dir)

    if args.ask is not None:
        run_single_query(
            ckpt_path,
            args.ask,
            index_dir=index_dir,
            adapter_path=cfg.adapter,
            load_in_4bit=cfg.load_in_4bit,
            ctx_size=cfg.ctx_size,
            n_gpu_layers=cfg.n_gpu_layers,
            threads=cfg.threads,
            api_key=cfg.api_key,
            cache_prompt=cfg.cache_prompt,
            request_timeout_s=cfg.request_timeout_s,
            compact_threshold_tokens=cfg.compact_tokens,
            use_embeddinggemma2=cfg.use_embeddinggemma2,
            mrl_dim=cfg.mrl_dim,
            search_k=cfg.search_k,
            max_chunks_per_doc=cfg.max_chunks_per_doc or None,
            max_tool_turns=cfg.max_tool_turns,
            max_new_tokens_per_turn=cfg.max_new_tokens_per_turn,
            temperature=cfg.temperature,
            thorough=cfg.thorough,
            show_sources=args.show_sources,
            show_think=cfg.show_think,
            show_trace=cfg.show_trace,
            plain=cfg.plain,
        )
        return 0

    run_interactive_chat(
        ckpt_path,
        index_dir=index_dir,
        adapter_path=cfg.adapter,
        load_in_4bit=cfg.load_in_4bit,
        ctx_size=cfg.ctx_size,
        n_gpu_layers=cfg.n_gpu_layers,
        threads=cfg.threads,
        api_key=cfg.api_key,
        cache_prompt=cfg.cache_prompt,
        request_timeout_s=cfg.request_timeout_s,
        compact_threshold_tokens=cfg.compact_tokens,
        use_embeddinggemma2=cfg.use_embeddinggemma2,
        mrl_dim=cfg.mrl_dim,
        search_k=cfg.search_k,
        max_chunks_per_doc=cfg.max_chunks_per_doc or None,
        max_tool_turns=cfg.max_tool_turns,
        max_new_tokens_per_turn=cfg.max_new_tokens_per_turn,
        temperature=cfg.temperature,
        thorough=cfg.thorough,
        demo_dir=demo_dir,
        show_think=cfg.show_think,
        show_trace=cfg.show_trace,
        plain=cfg.plain,
        resolved_config=cfg,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
