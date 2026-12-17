# `pyrenoia` Research Client & Deployment Guide

> *User and operator manual for indexing local Markdown libraries, configuring `pyrenoia.toml`, running multi-turn grounded research sessions, and connecting `pyrenoia chat` to a persistent external `llama-server` instance.*

---

## 1. Quickstart

### Install

```bash
# Recommended: full client + hybrid EmbeddingGemma 2 dense retrieval
uv sync --extra dev --extra retrieval

# Lightweight (script-aware BM25 only, no sentence-transformers):
uv sync
```

For local GGUF execution, make sure `llama-server` (from [`llama.cpp`](https://github.com/ggml-org/llama.cpp)) is on your `PATH`, **or** point `pyrenoia` at an already-running external `llama-server` URL (see §4).

### Try the Built-In Multilingual Demo Immediately

```bash
# Auto-builds & mounts the 9-language / 6-script public-domain demo library
# and auto-discovers runs/release_v1_1_0/pyrenoia-qwen3-4b-v1.1.0-q6_k.gguf
uv run pyrenoia chat --demo

# Single non-interactive query with source snippets:
uv run pyrenoia chat --demo --ask "When was Voyager 1 launched?" --show-sources
```

### Index Your Own Markdown Library

`pyrenoia index` recursively scans one or more folders of `.md` files, strips stray HTML styling (`<style>`, `<script>`, inline tags) while preserving tables and code blocks, chunks documents cleanly, and builds a hybrid **SQLite FTS5 BM25 + `google/embeddinggemma-2` (`256d` MRL)** index fused via Reciprocal Rank Fusion (RRF):

```bash
# Hybrid semantic + script-aware BM25 index (recommended for multilingual & conceptual queries)
uv run pyrenoia index ./notes ./docs --out data/index/my_library --use-embeddinggemma2

# Fast lexical-only index (zero extra VRAM, no sentence-transformers required)
uv run pyrenoia index ./notes --out data/index/my_library_bm25

# Launch interactive research chat against your index
uv run pyrenoia chat --index data/index/my_library
```

| `pyrenoia index` Flag | Default | Description |
| :--- | :--- | :--- |
| `markdown_dirs` (positional) | *(required)* | One or more directories containing `.md` files |
| `--out <dir>` | `data/index/<first_dir_name>` | Output index directory (`index.sqlite`, `meta.json`, optional `embeddings.npy`) |
| `--use-embeddinggemma2` | `false` | Encode chunks with `google/embeddinggemma-2` (`--extra retrieval`) |
| `--mrl-dim <int>` | `256` | Matryoshka vector truncation dimension (`128`, `256`, `512`, `768`) |
| `--chunk-chars <int>` | `1000` | Target chunk size in characters |
| `--no-clean-html` | `false` | Keep raw HTML tags instead of stripping styling before indexing |

---

## 2. Configuration Reference (`pyrenoia.toml`)

Instead of passing long flag lists on every invocation, configure `pyrenoia chat` with a TOML file. Copy [`configs/client.example.toml`](../configs/client.example.toml) to either:

- **User-wide default:** `~/.config/pyrenoia/config.toml` (respects `$XDG_CONFIG_HOME`)
- **Project-local override:** `./pyrenoia.toml` (gitignored automatically)
- **Explicit path:** `pyrenoia chat --config /path/to/custom.toml`

### Resolution Precedence (Lowest → Highest)

1. Built-in defaults ([`src/pyrenoia/config.py`](../src/pyrenoia/config.py))
2. `~/.config/pyrenoia/config.toml`
3. `./pyrenoia.toml` *(or `--config <path>`)*
4. `PYRENOIA_*` environment variables
5. Explicit CLI flags

Run `/config` inside an active `pyrenoia chat` session to inspect every resolved value and which files/env vars supplied it (`api_key` is redacted as `***`).

### Complete Annotated `pyrenoia.toml`

```toml
[model]
# Local .gguf file, Hugging Face model ID/dir, or leave unset to auto-discover
# runs/release_v1_1_0/pyrenoia-qwen3-4b-v1.1.0-q6_k.gguf (then v1.0.0 / local SFT).
# checkpoint = "runs/release_v1_1_0/pyrenoia-qwen3-4b-v1.1.0-q6_k.gguf"
# adapter = "runs/v1_1_0_qwen3_4b_sft"   # Only for HF base model + PEFT LoRA adapter
load_in_4bit = false                      # Only for HF PyTorch backend

[server]
# External llama-server URL (if both [server].url and [model].checkpoint are set
# in the same file, [model].checkpoint wins; otherwise url overrides auto-discovery).
# url = "http://127.0.0.1:8080"
ctx_size = 4096
# n_gpu_layers = 99      # Omit for auto (99 on CUDA, 0 on CPU); managed local GGUF only
# threads = 8            # Optional CPU thread count; managed local GGUF only
# api_key = "${PYRENOIA_API_KEY}"  # Supports $VAR / ${VAR} expansion; sent as Bearer token
request_timeout_s = 120.0
cache_prompt = true      # Reuse KV prefix across multi-turn chats on llama-server

[retrieval]
# index = "data/index/my_library"
# use_embeddinggemma2 = true  # Omit to auto-detect from index embeddings.npy
mrl_dim = 256
search_k = 4                  # Default passages returned per search() call
max_chunks_per_doc = 2        # Cap chunks per document so one noisy doc can't crowd top-k

[client]
max_tool_turns = 6            # Room for search -> reformulate -> read -> calc -> answer
max_new_tokens_per_turn = 220
compact_tokens = 2600         # Auto-compact context into <|notes|> above N tokens (0 disables)
temperature = 0.0             # Deterministic greedy decoding recommended for tools & DSL
thorough = false              # Single-nudge second-angle retry if model abstains after 1 search
show_think = true             # Show <|think|> reasoning panels
show_trace = true             # Show <|call|> / <|result|> tool panels
plain = false                 # Disable Rich styling for logs/pipes
```

### Environment Variables & CLI Flags

| Setting | Environment Variable | CLI Flag (`pyrenoia chat`) | Default |
| :--- | :--- | :--- | :--- |
| Config file | — | `--config <path>` | `./pyrenoia.toml` |
| External server URL | `PYRENOIA_SERVER_URL` | `--checkpoint http://...` | *(unset)* |
| Checkpoint / GGUF | `PYRENOIA_CHECKPOINT` | `--checkpoint <path\|url\|hf>` | auto-discover |
| PEFT adapter | — | `--adapter <dir>` | `None` |
| HF 4-bit NF4 load | — | `--4bit` | `false` |
| Context size | `PYRENOIA_CTX_SIZE` | `--ctx-size <int>` | `4096` |
| GPU layers (managed) | `PYRENOIA_NGL` | `--ngl <int>` | `99` (CUDA) / `0` (CPU) |
| CPU threads (managed) | `PYRENOIA_THREADS` | `--threads <int>` | auto |
| Bearer API key | `PYRENOIA_API_KEY` | `--api-key <token>` | `None` |
| Index directory | `PYRENOIA_INDEX` | `--index <dir>` | `None` |
| Dense retrieval | — | `--use-embeddinggemma2` / `--bm25-only` | auto |
| MRL dimension | `PYRENOIA_MRL_DIM` | `--mrl-dim <int>` | `256` |
| Default search `k` | `PYRENOIA_SEARCH_K` | `--search-k <int>` | `4` |
| Max chunks / doc | `PYRENOIA_MAX_CHUNKS_PER_DOC` | `--max-chunks-per-doc <int>` | `2` |
| Max tool turns | `PYRENOIA_MAX_TOOL_TURNS` | `--max-tool-turns <int>` | `6` |
| Auto-compact threshold | `PYRENOIA_COMPACT_TOKENS` | `--compact-tokens <int>` / `--no-compact` | `2600` |
| Temperature | `PYRENOIA_TEMPERATURE` | `--temperature <float>` | `0.0` |
| Multi-avenue retry | `PYRENOIA_THOROUGH` | `--thorough` | `false` |
| Display toggles | — | `--no-think`, `--no-trace`, `--plain` | Rich + all panels |
| One-shot query | — | `--ask "<question>"` `[--show-sources]` | interactive |

*(Note: If both `PYRENOIA_SERVER_URL` and `PYRENOIA_CHECKPOINT` are set in the environment, `PYRENOIA_CHECKPOINT` takes precedence.)*

---

## 3. Interactive Research Workflows

### Multi-Turn Conversation & Question Refinement

`pyrenoia chat` maintains stateful session history across turns while **pruning raw `<|result|>` JSON blobs** from completed turns (`append_session_turn`). That lets you refine questions naturally without exhausting the `4,096`-token window:

```text
You> When was Nikola Tesla born?
Assistant> Nikola Tesla was born on July 10, 1856 [w41820].

You> In which village was he born?
  └─ search(query="Nikola Tesla birthplace village")
Assistant> He was born in Smiljan, in the Austrian Empire (modern-day Croatia) [w41820].

You> How many years passed between his birth and his death in 1943?
  └─ calc(expr="1943 - 1856")
Assistant> 87 years passed between his birth in 1856 and his death in 1943 [w41820].
```

When switching to an unrelated topic, run `/clear` (or `/reset`) so earlier entities don't bias new queries.

### Multi-Avenue Search & `--thorough` Mode

Every `search()` hit includes `span` and `total_chars`, and enforces `max_chunks_per_doc` (`2`) so overlapping chunks from one document cannot crowd out other candidates. With `max_tool_turns = 6`, the model can reformulate queries, inspect more of a long document via `read(doc_id, start=...)`, or browse titles with `list_docs(filter=...)`.

For tricky or indirectly phrased questions, enable `--thorough` at launch or toggle `/thorough` mid-session: if the model abstains after trying only a **single** `search()` phrasing (and has `>= 2` tool turns remaining), the harness issues one deterministic nudge asking it to try a second phrasing, synonym, `list_docs()`, or `read()` before concluding the fact is absent.

### Automatic & Manual `<|notes|>` Compaction

- **Mid-turn:** If a deep multi-hop search exceeds `compact_tokens` (`2,600`), the harness compresses intermediate passages into a citation-preserving `<|notes|>...<|/notes|>` block while preserving your active follow-up question.
- **Between turns:** Once rolling conversation history reaches `85%` of `compact_tokens`, `pyrenoia chat` automatically distills prior turns into working memory. You can also trigger this manually anytime with `/compact`, or disable it with `--no-compact` (`compact_tokens = 0`).

### Complete Slash-Command Reference

| Command | Action |
| :--- | :--- |
| `/clear` or `/reset` | Clear conversation history and session citations; start a fresh thread |
| `/history` | Show active turn count, compacted notes status, and estimated context tokens vs. `ctx_size` |
| `/compact` | Manually compress current conversation history into a `<\|notes\|>` working-memory block |
| `/thorough` | Toggle multi-avenue abstention-retry mode ON/OFF for the session |
| `/config` | Print the active resolved configuration (with `api_key` redacted) and config sources |
| `/think` | Toggle `<\|think\|>` reasoning panels ON/OFF |
| `/trace` | Toggle `<\|call\|>` / `<\|result\|>` tool execution panels ON/OFF |
| `/sources` | Print the full retrieved/cited document excerpts from the last answer |
| `/search <query>` | Run a direct hybrid search against the mounted index (bypasses the LLM) |
| `/docs [filter]` | List up to 30 indexed documents (optionally filtered by title/ID substring) |
| `/calc <expr>` | Evaluate a `pyrenoia-DSL` expression directly in the sandbox (no LLM call) |
| `/examples` | Print sample questions for the demo library |
| `/help` | Display the in-client command reference |
| `/quit`, `/exit`, `quit`, `exit`, `:q` | Exit the session cleanly |

---

## 4. Running an External `llama-server` Instance

By default, passing a `.gguf` file causes `pyrenoia chat` to spawn a private `llama-server` child process on an ephemeral localhost port and shut it down on exit. For daily use, running a **persistent external `llama-server`** gives you:

- **Zero cold-start delay** when opening new `pyrenoia chat` or `--ask` invocations.
- **Shared KV prompt cache (`cache_prompt = true`)** across turns.
- **Clean separation** between GPU inference host and laptop/CLI client over LAN or SSH tunnel.

### Recommended `llama-server` Command (Single GPU, `Q6_K`)

```bash
llama-server \
  -m /path/to/pyrenoia-qwen3-4b-v1.1.0-q6_k.gguf \
  --host 127.0.0.1 \
  --port 8080 \
  --ctx-size 4096 \
  -ngl 99 \
  -fa on \
  --cache-reuse 256 \
  --no-webui
```

Then point `pyrenoia` at it via `pyrenoia.toml`:

```toml
[server]
url = "http://127.0.0.1:8080"
ctx_size = 4096
cache_prompt = true
```

Or on the command line / via environment variable:

```bash
PYRENOIA_SERVER_URL=http://127.0.0.1:8080 uv run pyrenoia chat --index data/index/my_library
# or:
uv run pyrenoia chat --checkpoint http://127.0.0.1:8080 --index data/index/my_library
```

### Always-On Local Daemon (`systemd --user`)

Save the following unit to `~/.config/systemd/user/pyrenoia-llama.service` (adjusting paths to match your machine):

```ini
[Unit]
Description=pyrenoia Qwen3-4B Q6_K llama-server
After=network.target

[Service]
Type=simple
ExecStart=/usr/local/bin/llama-server \
  -m %h/models/pyrenoia-qwen3-4b-v1.1.0-q6_k.gguf \
  --host 127.0.0.1 \
  --port 8080 \
  --ctx-size 4096 \
  -ngl 99 \
  -fa on \
  --cache-reuse 256 \
  --no-webui
Restart=on-failure
RestartSec=3

[Install]
WantedBy=default.target
```

Enable and monitor it:

```bash
systemctl --user daemon-reload
systemctl --user enable --now pyrenoia-llama.service
systemctl --user status pyrenoia-llama.service
journalctl --user -u pyrenoia-llama.service -f
```

### Remote / LAN Deployment with Bearer Authentication

When binding `llama-server` on a LAN interface (or behind an HTTPS reverse proxy), always protect it with `--api-key`:

```bash
# On the GPU host:
llama-server -m pyrenoia-qwen3-4b-v1.1.0-q6_k.gguf \
  --host 0.0.0.0 --port 8080 --ctx-size 4096 -ngl 99 -fa on \
  --api-key "replace-with-long-random-secret"
```

On the client machine, avoid committing secrets into config files — reference an environment variable instead:

```toml
[server]
url = "https://gpu-box.lan:8443"
api_key = "${PYRENOIA_API_KEY}"
```

```bash
export PYRENOIA_API_KEY="replace-with-long-random-secret"
uv run pyrenoia chat --index data/index/my_library
```

### CPU-Only Tuning

On machines without a CUDA GPU, use `Q4_K_M` (`2.33 GiB`), `--ngl 0`, and match `--threads` to your **physical** CPU core count (not hyperthreads):

```bash
uv run pyrenoia chat \
  --checkpoint runs/release_v1_1_0/pyrenoia-qwen3-4b-v1.1.0-q4_k_m.gguf \
  --ngl 0 --threads 8 --bm25-only --index data/index/my_library
```

### Running Directly Against a Hugging Face / PEFT Checkpoint

For debugging a freshly trained LoRA adapter prior to GGUF export:

```bash
uv run pyrenoia chat \
  --checkpoint Qwen/Qwen3-4B-Instruct-2507 \
  --adapter runs/v1_1_0_qwen3_4b_sft \
  --4bit \
  --demo
```

---

## 5. Troubleshooting & Hardware Budgeting

### Co-Resident VRAM Budget (`ctx=4096` + `EmbeddingGemma 2` `256d`)

| Setup | Model Disk | Co-Resident VRAM | Decode Speed (RTX 4070 Ti) |
| :--- | :---: | :---: | :---: |
| `Q8_0` + Hybrid `EmbeddingGemma 2` | `3.99 GiB` | `~5.6 GiB` | `~92 tok/s` |
| **`Q6_K` + Hybrid `EmbeddingGemma 2` (Default)** | **`3.08 GiB`** | **`4.70 GiB`** | **`114.7 tok/s`** |
| `Q4_K_M` + Hybrid `EmbeddingGemma 2` | `2.33 GiB` | `4.05 GiB` | `141.7 tok/s` |
| `Q4_K_M` + `--bm25-only` (no GPU embedder) | `2.33 GiB` | `~2.9 GiB` | `141.7 tok/s` |

### Common Errors & Fixes

| Symptom | Cause & Fix |
| :--- | :--- |
| `llama-server not found on PATH` | Install `llama.cpp` so `llama-server` is in `PATH`, or pass an external `http://...` URL via `--checkpoint` / `[server].url`. |
| `External llama-server ... rejected credentials (HTTP 401/403)` | Server requires a Bearer token. Set `PYRENOIA_API_KEY`, pass `--api-key`, or set `[server].api_key`. |
| `External llama-server ... is still loading its model (HTTP 503)` | Wait a few seconds for the remote `llama-server` to finish loading weights and retry. |
| `Could not connect to external llama-server` | Verify the server is running (`curl http://127.0.0.1:8080/health`), check firewall/port, and confirm `[server].url`. |
| `No built index found at <dir> (missing index.sqlite)` | You passed the raw Markdown folder instead of the built index directory. Run `pyrenoia index <dir> --use-embeddinggemma2` first, then pass `--index data/index/<name>`. |
| `[warning] Index database ... is empty (0 documents indexed)` | Target folder contained no `.md` files (or they were empty). Verify Markdown paths and re-run `pyrenoia index`. |
| `[note] Index contains dense vectors, but 'sentence-transformers' is not installed` | Run `uv sync --extra dev --extra retrieval` to enable `EmbeddingGemma 2` dense retrieval (until then, `pyrenoia` cleanly falls back to script-aware BM25). |
| CUDA OOM while loading both `llama-server` and `EmbeddingGemma 2` | Switch to `Q4_K_M`, pass `--bm25-only` to keep retrieval on CPU, or lower `--ctx-size 3072`. |
