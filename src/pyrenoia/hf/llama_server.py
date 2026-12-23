"""Local GGUF / llama-server adapter for pyrenoia's unified research harness."""

from __future__ import annotations

import atexit
import json
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from pyrenoia.config import load_local_paths
from pyrenoia.hf.adapter import HFGenerationResult
from pyrenoia.tools.protocol import CALL_END, CALL_START


def resolve_llama_server_bin(server_bin: str | Path | None = None) -> str:
    """Resolve llama-server executable: explicit arg > config/env > PATH."""
    if server_bin is not None:
        candidate = Path(server_bin).expanduser()
        if candidate.is_file():
            return str(candidate)
        found = shutil.which(str(server_bin))
        if found:
            return found
        raise FileNotFoundError(f"Configured llama-server executable not found: {server_bin}")

    cfg_bin = load_local_paths().llama_server_bin
    if cfg_bin is not None:
        if cfg_bin.is_file():
            return str(cfg_bin)
        raise FileNotFoundError(
            f"llama_server_bin from env/configs/sources.local.yaml not found: {cfg_bin}"
        )

    found = shutil.which("llama-server")
    if found:
        return found
    raise FileNotFoundError(
        "llama-server not found. Set PYRENOIA_LLAMA_SERVER_BIN, configure llama_server_bin in "
        "configs/sources.local.yaml, or add llama-server to PATH."
    )


def is_gguf_or_server_target(target: str | Path) -> bool:
    """Return True if target is an HTTP(S) llama-server URL or a local .gguf file."""
    s = str(target).strip()
    if s.startswith(("http://", "https://")):
        return True
    p = Path(s)
    return p.suffix.lower() == ".gguf" and p.is_file()


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _reattach_stop_string(
    text: str,
    stop_strings: tuple[str, ...],
    stopping_word: str | None = None,
) -> tuple[str, str | None]:
    """Ensure protocol end tags (e.g. <|/call|>, <|/notes|>) stripped by llama-server are restored."""
    if stopping_word and stopping_word in stop_strings:
        if not text.endswith(stopping_word):
            return (text + stopping_word).strip(), stopping_word
        return text.strip(), stopping_word

    # Fallback when server omits `stopping_word` in OpenAI-compat response
    if CALL_END in stop_strings and CALL_START in text and CALL_END not in text:
        return (text + CALL_END).strip(), CALL_END
    if "<|/notes|>" in stop_strings and "<|notes|>" in text and "<|/notes|>" not in text:
        return (text + "<|/notes|>").strip(), "<|/notes|>"
    return text.strip(), None


class LlamaServerAdapter:
    """OpenAI-compatible client for local llama-server (managed .gguf or running HTTP URL)."""

    def __init__(
        self,
        target: str | Path,
        *,
        max_seq_len: int = 4096,
        n_gpu_layers: int = 99,
        threads: int | None = None,
        api_key: str | None = None,
        cache_prompt: bool = True,
        server_bin: str | Path | None = None,
        startup_timeout_s: float = 90.0,
        request_timeout_s: float = 120.0,
        extra_server_args: tuple[str, ...] = (),
    ) -> None:
        self.target = str(target).strip()
        self.max_seq_len = int(max_seq_len)
        self.threads = int(threads) if threads is not None else None
        self.api_key = api_key.strip() if api_key else None
        self.cache_prompt = bool(cache_prompt)
        self.server_bin = server_bin
        self.request_timeout_s = float(request_timeout_s)
        self.tokenizer: Any = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr_file: Any = None
        self._managed = False
        self._n_params: int = 0
        self.last_timings: dict[str, Any] = {}

        if self.target.startswith(("http://", "https://")):
            self.base_url = self.target.rstrip("/")
            self.model_name = self.base_url
            self._verify_external_server()
        else:
            gguf_path = Path(self.target).resolve()
            if not gguf_path.is_file():
                raise FileNotFoundError(f"GGUF file not found: {gguf_path}")
            self.model_name = gguf_path.name
            self.base_url = self._start_managed_server(
                gguf_path,
                n_gpu_layers=n_gpu_layers,
                server_bin=self.server_bin,
                startup_timeout_s=startup_timeout_s,
                extra_server_args=extra_server_args,
            )

        self._query_server_metadata()

    def _auth_headers(self, *, content_json: bool = False) -> dict[str, str]:
        headers: dict[str, str] = {}
        if content_json:
            headers["Content-Type"] = "application/json"
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _verify_external_server(self) -> None:
        """Verify an external llama-server URL is reachable and authorized at startup."""
        health_req = urllib.request.Request(
            f"{self.base_url}/health",
            headers=self._auth_headers(),
            method="GET",
        )
        try:
            with urllib.request.urlopen(health_req, timeout=5.0) as resp:
                if resp.status == 200:
                    return
        except urllib.error.HTTPError as exc:
            if exc.code in {401, 403}:
                raise PermissionError(
                    f"External llama-server at {self.base_url} rejected credentials (HTTP {exc.code}). "
                    "Pass --api-key or set PYRENOIA_API_KEY / [server].api_key in pyrenoia.toml."
                ) from exc
            if exc.code == 503:
                raise ConnectionError(
                    f"External llama-server at {self.base_url} is still loading its model (HTTP 503). Retry shortly."
                ) from exc
            # Some OpenAI-compatible proxies don't expose /health (404); fall through to /v1/models check
            if exc.code != 404:
                raise ConnectionError(
                    f"External llama-server at {self.base_url}/health returned HTTP {exc.code}."
                ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ConnectionError(
                f"Could not connect to external llama-server at {self.base_url} ({exc}). "
                "Verify the server is running and the host/port are reachable."
            ) from exc

        # Fallback reachability check via /v1/models when /health returned 404
        models_req = urllib.request.Request(
            f"{self.base_url}/v1/models",
            headers=self._auth_headers(),
            method="GET",
        )
        try:
            with urllib.request.urlopen(models_req, timeout=5.0):
                return
        except urllib.error.HTTPError as exc:
            if exc.code in {401, 403}:
                raise PermissionError(
                    f"External llama-server at {self.base_url} rejected credentials (HTTP {exc.code}). "
                    "Pass --api-key or set PYRENOIA_API_KEY / [server].api_key in pyrenoia.toml."
                ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ConnectionError(
                f"Could not connect to external llama-server at {self.base_url} ({exc})."
            ) from exc

    def _start_managed_server(
        self,
        gguf_path: Path,
        *,
        n_gpu_layers: int,
        server_bin: str | Path | None = None,
        startup_timeout_s: float,
        extra_server_args: tuple[str, ...],
    ) -> str:
        resolved_bin = resolve_llama_server_bin(server_bin)
        port = _pick_free_port()
        cmd = [
            resolved_bin,
            "-m",
            str(gguf_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--ctx-size",
            str(self.max_seq_len),
            "-ngl",
            str(n_gpu_layers),
            "--no-webui",
            "--log-verbosity",
            "1",
        ]
        if self.threads is not None and self.threads > 0:
            cmd.extend(["--threads", str(self.threads)])
        cmd.extend(extra_server_args)

        # Use a temp file instead of subprocess.PIPE so verbose server logs can never fill
        # the 64 KiB pipe buffer and deadlock long-running evaluation loops.
        self._stderr_file = tempfile.TemporaryFile()  # noqa: SIM115
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=self._stderr_file,
        )
        self._managed = True
        atexit.register(self.close)

        base_url = f"http://127.0.0.1:{port}"
        deadline = time.time() + startup_timeout_s
        while time.time() < deadline:
            if self._proc.poll() is not None:
                err = ""
                if self._stderr_file is not None:
                    self._stderr_file.seek(0)
                    err = self._stderr_file.read().decode("utf-8", errors="replace")[-1200:]
                raise RuntimeError(f"llama-server exited early (rc={self._proc.returncode}):\n{err}")
            try:
                with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as resp:
                    if resp.status == 200:
                        data = json.loads(resp.read().decode("utf-8"))
                        if data.get("status") == "ok":
                            return base_url
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
                pass
            time.sleep(0.25)

        self.close()
        raise TimeoutError(f"llama-server did not become healthy within {startup_timeout_s:.0f}s.")

    def _query_server_metadata(self) -> None:
        try:
            req = urllib.request.Request(
                f"{self.base_url}/v1/models",
                headers=self._auth_headers(),
                method="GET",
            )
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                models = data.get("data") or []
                if models and isinstance(models[0], dict):
                    meta = models[0].get("meta") or {}
                    if isinstance(meta, dict) and meta.get("n_params"):
                        self._n_params = int(meta["n_params"])
                    if self.target.startswith(("http://", "https://")) and models[0].get("id"):
                        self.model_name = str(models[0]["id"])
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError, ValueError):
            pass

    @property
    def server_pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    def eval(self) -> LlamaServerAdapter:
        return self

    def num_parameters(self, only_trainable: bool = False) -> int:
        if only_trainable:
            return 0
        return self._n_params

    def close(self) -> None:
        if self._proc is not None:
            proc = self._proc
            self._proc = None
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3.0)
            if proc.stderr is not None:
                proc.stderr.close()
        if self._stderr_file is not None:
            try:
                self._stderr_file.close()
            except OSError:
                pass
            self._stderr_file = None

    def __del__(self) -> None:
        self.close()

    def generate_turn(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_k: int = 40,
        stop_strings: tuple[str, ...] = (CALL_END,),
    ) -> HFGenerationResult:
        """Send one chat-completion turn to llama-server and normalize stop strings."""
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": int(max_new_tokens),
            "temperature": float(max(0.0, temperature)),
            "stream": False,
        }
        if self.cache_prompt:
            payload["cache_prompt"] = True
        if temperature <= 0.0:
            payload["top_k"] = 1
        elif top_k > 0:
            payload["top_k"] = int(top_k)
        stops = [s for s in stop_strings if s]
        if stops:
            payload["stop"] = stops

        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=self._auth_headers(content_json=True),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.request_timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        choices = data.get("choices") or []
        if not choices:
            return HFGenerationResult(text="", token_ids=[], prompt_tokens=0, generated_tokens=0)

        choice = choices[0]
        msg = choice.get("message") or {}
        raw_content = str(msg.get("content") or "")
        stopping_word = choice.get("stopping_word") or data.get("stopping_word")
        text, matched_stop = _reattach_stop_string(raw_content, stop_strings, stopping_word)

        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        generated_tokens = int(usage.get("completion_tokens") or 0)
        timings = data.get("timings")
        if isinstance(timings, dict):
            self.last_timings = timings

        return HFGenerationResult(
            text=text,
            token_ids=[],
            prompt_tokens=prompt_tokens,
            generated_tokens=generated_tokens,
            stopped_on=matched_stop,
        )
