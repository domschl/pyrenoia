"""Configuration loading for pyrenoia (dataset paths + layered TOML client configuration)."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class LocalPaths:
    hf_cache_dir: Path | None
    data_dir: Path
    runs_dir: Path


@dataclass(frozen=True)
class ClientConfig:
    """Resolved runtime configuration for the pyrenoia research client."""

    checkpoint: str | None = None
    adapter: Path | None = None
    load_in_4bit: bool = False
    ctx_size: int = 4096
    n_gpu_layers: int | None = None
    threads: int | None = None
    api_key: str | None = None
    request_timeout_s: float = 120.0
    cache_prompt: bool = True
    index: Path | None = None
    use_embeddinggemma2: bool | None = None
    mrl_dim: int = 256
    search_k: int = 4
    max_chunks_per_doc: int = 2
    max_tool_turns: int = 6
    max_new_tokens_per_turn: int = 220
    compact_tokens: int | None = 2600
    temperature: float = 0.0
    thorough: bool = False
    show_think: bool = True
    show_trace: bool = True
    plain: bool = False
    config_sources: tuple[str, ...] = ()

    def to_display_dict(self) -> dict[str, Any]:
        """Return a safe dictionary for /config display (redacting api_key)."""
        return {
            "checkpoint": self.checkpoint or "(auto)",
            "adapter": str(self.adapter) if self.adapter else None,
            "load_in_4bit": self.load_in_4bit,
            "ctx_size": self.ctx_size,
            "n_gpu_layers": self.n_gpu_layers if self.n_gpu_layers is not None else "auto",
            "threads": self.threads if self.threads is not None else "auto",
            "api_key": "***" if self.api_key else None,
            "request_timeout_s": self.request_timeout_s,
            "cache_prompt": self.cache_prompt,
            "index": str(self.index) if self.index else None,
            "use_embeddinggemma2": self.use_embeddinggemma2 if self.use_embeddinggemma2 is not None else "auto",
            "mrl_dim": self.mrl_dim,
            "search_k": self.search_k,
            "max_chunks_per_doc": self.max_chunks_per_doc,
            "max_tool_turns": self.max_tool_turns,
            "max_new_tokens_per_turn": self.max_new_tokens_per_turn,
            "compact_tokens": self.compact_tokens,
            "temperature": self.temperature,
            "thorough": self.thorough,
            "show_think": self.show_think,
            "show_trace": self.show_trace,
            "plain": self.plain,
            "sources": list(self.config_sources),
        }


def _expand_path(raw: str | Path | None, base: Path) -> Path | None:
    if not raw:
        return None
    expanded = os.path.expandvars(str(raw))
    if "${" in expanded:
        return None
    p = Path(expanded).expanduser()
    return p if p.is_absolute() else (base / p).resolve()


def _parse_bool(raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    s = str(raw).strip().lower()
    if s in {"1", "true", "yes", "on"}:
        return True
    if s in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean value: {raw!r}")


def _parse_opt_int(raw: Any) -> int | None:
    if raw is None or raw == "" or str(raw).strip().lower() in {"none", "auto"}:
        return None
    return int(raw)


def _resolve_checkpoint_value(raw: Any, base: Path) -> str | None:
    if raw is None:
        return None
    s = os.path.expandvars(str(raw)).strip()
    if not s:
        return None
    if s.startswith(("http://", "https://")):
        return s
    p = Path(s).expanduser()
    if p.is_absolute():
        return str(p)
    cand = (base / p).resolve()
    if cand.exists() or s.startswith((".", "/", "~")) or s.lower().endswith(".gguf"):
        return str(cand)
    return s


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_local_paths(repo_root: Path = REPO_ROOT) -> LocalPaths:
    """Resolve dataset cache and working directories from env or configs/sources.local.yaml."""
    local_cfg_path = repo_root / "configs" / "sources.local.yaml"
    cfg: dict[str, Any] = load_yaml(local_cfg_path) if local_cfg_path.exists() else {}

    hf_cache_raw = os.environ.get("PYRENOIA_HF_CACHE") or os.environ.get("COREGRAD_HF_CACHE") or cfg.get("hf_cache_dir")
    data_raw = os.environ.get("PYRENOIA_DATA_DIR") or os.environ.get("COREGRAD_DATA_DIR") or cfg.get("data_dir", "data")
    runs_raw = os.environ.get("PYRENOIA_RUNS_DIR") or os.environ.get("COREGRAD_RUNS_DIR") or cfg.get("runs_dir", "runs")

    return LocalPaths(
        hf_cache_dir=_expand_path(hf_cache_raw, repo_root),
        data_dir=_expand_path(data_raw, repo_root) or (repo_root / "data"),
        runs_dir=_expand_path(runs_raw, repo_root) or (repo_root / "runs"),
    )


def default_user_config_path() -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".config")
    return base / "pyrenoia" / "config.toml"


def _apply_toml_dict(cfg: ClientConfig, data: dict[str, Any], base_dir: Path) -> ClientConfig:
    """Overlay a parsed TOML config dict ([model], [server], [retrieval], [client] or flat) onto cfg."""
    model_sec = data.get("model") if isinstance(data.get("model"), dict) else {}
    server_sec = data.get("server") if isinstance(data.get("server"), dict) else {}
    ret_sec = data.get("retrieval") if isinstance(data.get("retrieval"), dict) else {}
    cli_sec = data.get("client") if isinstance(data.get("client"), dict) else {}

    updates: dict[str, Any] = {}

    # Server URL can set checkpoint if model.checkpoint isn't explicitly set in the same file
    if server_sec.get("url"):
        updates["checkpoint"] = _resolve_checkpoint_value(server_sec["url"], base_dir)
    if data.get("server_url"):
        updates["checkpoint"] = _resolve_checkpoint_value(data["server_url"], base_dir)
    if model_sec.get("checkpoint"):
        updates["checkpoint"] = _resolve_checkpoint_value(model_sec["checkpoint"], base_dir)
    elif data.get("checkpoint"):
        updates["checkpoint"] = _resolve_checkpoint_value(data["checkpoint"], base_dir)

    for key, section in (
        ("adapter", model_sec),
        ("adapter", data),
    ):
        if section.get(key):
            updates["adapter"] = _expand_path(section[key], base_dir)

    for key, src, conv in (
        ("load_in_4bit", model_sec, _parse_bool),
        ("ctx_size", server_sec, int),
        ("ctx_size", model_sec, int),
        ("n_gpu_layers", server_sec, _parse_opt_int),
        ("ngl", server_sec, _parse_opt_int),
        ("threads", server_sec, _parse_opt_int),
        ("api_key", server_sec, lambda v: str(os.path.expandvars(str(v))).strip() or None),
        ("request_timeout_s", server_sec, float),
        ("cache_prompt", server_sec, _parse_bool),
        ("index", ret_sec, lambda v: _expand_path(v, base_dir)),
        ("use_embeddinggemma2", ret_sec, lambda v: None if v is None else _parse_bool(v)),
        ("mrl_dim", ret_sec, int),
        ("search_k", ret_sec, int),
        ("max_chunks_per_doc", ret_sec, int),
        ("max_tool_turns", cli_sec, int),
        ("max_new_tokens_per_turn", cli_sec, int),
        ("compact_tokens", cli_sec, lambda v: None if (v is None or int(v) <= 0) else int(v)),
        ("temperature", cli_sec, float),
        ("thorough", cli_sec, _parse_bool),
        ("show_think", cli_sec, _parse_bool),
        ("show_trace", cli_sec, _parse_bool),
        ("plain", cli_sec, _parse_bool),
    ):
        if key in src:
            field_name = "n_gpu_layers" if key == "ngl" else key
            updates[field_name] = conv(src[key])

    return replace(cfg, **updates)


def _apply_env(cfg: ClientConfig, env: dict[str, str], cwd: Path) -> tuple[ClientConfig, list[str]]:
    updates: dict[str, Any] = {}
    used: list[str] = []

    if env.get("PYRENOIA_SERVER_URL"):
        updates["checkpoint"] = _resolve_checkpoint_value(env["PYRENOIA_SERVER_URL"], cwd)
        used.append("env:PYRENOIA_SERVER_URL")
    if env.get("PYRENOIA_CHECKPOINT"):
        updates["checkpoint"] = _resolve_checkpoint_value(env["PYRENOIA_CHECKPOINT"], cwd)
        used.append("env:PYRENOIA_CHECKPOINT")
    if env.get("PYRENOIA_INDEX"):
        updates["index"] = _expand_path(env["PYRENOIA_INDEX"], cwd)
        used.append("env:PYRENOIA_INDEX")
    if env.get("PYRENOIA_CTX_SIZE"):
        updates["ctx_size"] = int(env["PYRENOIA_CTX_SIZE"])
        used.append("env:PYRENOIA_CTX_SIZE")
    if env.get("PYRENOIA_NGL"):
        updates["n_gpu_layers"] = _parse_opt_int(env["PYRENOIA_NGL"])
        used.append("env:PYRENOIA_NGL")
    if env.get("PYRENOIA_THREADS"):
        updates["threads"] = _parse_opt_int(env["PYRENOIA_THREADS"])
        used.append("env:PYRENOIA_THREADS")
    if env.get("PYRENOIA_API_KEY"):
        updates["api_key"] = env["PYRENOIA_API_KEY"].strip() or None
        used.append("env:PYRENOIA_API_KEY")
    if env.get("PYRENOIA_COMPACT_TOKENS"):
        val = int(env["PYRENOIA_COMPACT_TOKENS"])
        updates["compact_tokens"] = None if val <= 0 else val
        used.append("env:PYRENOIA_COMPACT_TOKENS")
    if env.get("PYRENOIA_MAX_TOOL_TURNS"):
        updates["max_tool_turns"] = int(env["PYRENOIA_MAX_TOOL_TURNS"])
        used.append("env:PYRENOIA_MAX_TOOL_TURNS")
    if env.get("PYRENOIA_TEMPERATURE"):
        updates["temperature"] = float(env["PYRENOIA_TEMPERATURE"])
        used.append("env:PYRENOIA_TEMPERATURE")
    if env.get("PYRENOIA_THOROUGH"):
        updates["thorough"] = _parse_bool(env["PYRENOIA_THOROUGH"])
        used.append("env:PYRENOIA_THOROUGH")
    if env.get("PYRENOIA_MRL_DIM"):
        updates["mrl_dim"] = int(env["PYRENOIA_MRL_DIM"])
        used.append("env:PYRENOIA_MRL_DIM")
    if env.get("PYRENOIA_SEARCH_K"):
        updates["search_k"] = int(env["PYRENOIA_SEARCH_K"])
        used.append("env:PYRENOIA_SEARCH_K")
    if env.get("PYRENOIA_MAX_CHUNKS_PER_DOC"):
        updates["max_chunks_per_doc"] = int(env["PYRENOIA_MAX_CHUNKS_PER_DOC"])
        used.append("env:PYRENOIA_MAX_CHUNKS_PER_DOC")

    return (replace(cfg, **updates) if updates else cfg), used


def load_client_config(
    *,
    config_path: Path | None = None,
    cli_overrides: dict[str, Any] | None = None,
    user_config_path: Path | None = None,
    project_config_path: Path | None = None,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
) -> ClientConfig:
    """Resolve ClientConfig with precedence: defaults < user TOML < project TOML < env < CLI."""
    work_dir = (cwd or Path.cwd()).resolve()
    cfg = ClientConfig()
    sources: list[str] = []

    user_cfg = user_config_path if user_config_path is not None else default_user_config_path()
    if user_cfg.is_file():
        data = tomllib.loads(user_cfg.read_text(encoding="utf-8"))
        cfg = _apply_toml_dict(cfg, data, user_cfg.parent)
        sources.append(str(user_cfg))

    if config_path is not None:
        explicit = config_path.expanduser().resolve()
        if not explicit.is_file():
            raise FileNotFoundError(f"Config file not found: {explicit}")
        data = tomllib.loads(explicit.read_text(encoding="utf-8"))
        cfg = _apply_toml_dict(cfg, data, explicit.parent)
        sources.append(str(explicit))
    else:
        proj_cfg = project_config_path if project_config_path is not None else (work_dir / "pyrenoia.toml")
        if proj_cfg.is_file() and proj_cfg.resolve() != user_cfg.resolve():
            data = tomllib.loads(proj_cfg.read_text(encoding="utf-8"))
            cfg = _apply_toml_dict(cfg, data, proj_cfg.parent)
            sources.append(str(proj_cfg))

    active_env = dict(os.environ) if env is None else env
    cfg, env_used = _apply_env(cfg, active_env, work_dir)
    sources.extend(env_used)

    if cli_overrides:
        filtered: dict[str, Any] = {}
        for k, v in cli_overrides.items():
            if v is None:
                continue
            if k == "compact_tokens" and isinstance(v, int) and v <= 0:
                filtered[k] = None
            else:
                filtered[k] = v
        if filtered:
            cfg = replace(cfg, **filtered)
            sources.append("cli")

    return replace(cfg, config_sources=tuple(sources))
