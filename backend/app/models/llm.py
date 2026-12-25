"""Local-only LLM provider abstraction for llama-cpp-python (GGUF) and loopback Ollama."""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Iterator, Optional
from urllib.parse import urlparse

import httpx

from app.core.config import Settings, validate_loopback_http_url

_OLLAMA_SPAWN_LOCK = threading.Lock()
_LAST_OLLAMA_SPAWN_AT = 0.0
_OLLAMA_SPAWN_COOLDOWN_SECONDS = 15.0
_TRUTHY_DISABLE = frozenset({"0", "false", "no", "off"})
_EMBED_ONLY_FAMILIES = frozenset({"bert", "nomic-bert"})


def find_local_ollama_binary() -> Optional[str]:
    """Locate an installed local Ollama binary without network downloads."""
    env_bin = os.getenv("MINDVAULT_OLLAMA_BIN", "").strip()
    if env_bin:
        candidate = Path(env_bin).expanduser()
        if candidate.is_file():
            return str(candidate)

    on_path = shutil.which("ollama")
    if on_path:
        return on_path

    candidates: list[Path] = []
    if sys.platform == "win32":
        local_app_data = os.getenv("LOCALAPPDATA", "").strip()
        if local_app_data:
            candidates.append(Path(local_app_data) / "Programs" / "Ollama" / "ollama.exe")
        program_files = os.getenv("ProgramFiles", "").strip()
        if program_files:
            candidates.append(Path(program_files) / "Ollama" / "ollama.exe")
    else:
        candidates.extend(
            [
                Path("/usr/local/bin/ollama"),
                Path("/opt/homebrew/bin/ollama"),
                Path("/usr/bin/ollama"),
            ]
        )

    for path in candidates:
        if path.is_file():
            return str(path)
    return None


def has_local_ollama_models_on_disk() -> bool:
    """Return True if at least one Ollama model manifest exists locally on disk."""
    models_root_env = os.getenv("OLLAMA_MODELS", "").strip()
    models_root = Path(models_root_env).expanduser() if models_root_env else (
        Path.home() / ".ollama" / "models"
    )
    manifests_dir = models_root / "manifests"
    try:
        if not manifests_dir.is_dir():
            return False
        for path in manifests_dir.rglob("*"):
            if path.is_file() and path.stat().st_size > 0:
                return True
    except OSError:
        return False
    return False


def _probe_ollama_tags(base_url: str, timeout: float = 2.0) -> bool:
    try:
        with httpx.Client(base_url=base_url, timeout=timeout, trust_env=False) as client:
            resp = client.get("/api/tags")
        return resp.status_code == 200
    except Exception:
        return False


def ensure_local_ollama_running(
    base_url: str = "http://127.0.0.1:11434",
    *,
    startup_timeout_seconds: float = 25.0,
    wait_for_ready: bool = True,
    spawn_fn: Optional[Callable[..., Any]] = None,
) -> bool:
    """Start headless `ollama serve` on loopback if Ollama is installed and not yet running."""
    global _LAST_OLLAMA_SPAWN_AT

    try:
        safe_url = validate_loopback_http_url(base_url, field_name="ollama_base_url")
    except ValueError:
        return False

    if _probe_ollama_tags(safe_url, timeout=0.75):
        return True

    auto_raw = os.getenv("MINDVAULT_OLLAMA_AUTO_START", "true").strip().lower()
    if auto_raw in _TRUTHY_DISABLE:
        return False

    with _OLLAMA_SPAWN_LOCK:
        if _probe_ollama_tags(safe_url, timeout=0.75):
            return True

        now = time.monotonic()
        in_cooldown = (
            spawn_fn is None
            and _LAST_OLLAMA_SPAWN_AT > 0.0
            and (now - _LAST_OLLAMA_SPAWN_AT) < _OLLAMA_SPAWN_COOLDOWN_SECONDS
        )
        if not in_cooldown:
            ollama_bin = find_local_ollama_binary()
            if ollama_bin is None and spawn_fn is None:
                return False

            parsed = urlparse(safe_url)
            host = parsed.hostname or "127.0.0.1"
            port = parsed.port or 11434
            child_env = {**os.environ, "OLLAMA_HOST": f"{host}:{port}"}
            cmd = [ollama_bin or "ollama", "serve"]

            try:
                if spawn_fn is not None:
                    spawn_fn(cmd, env=child_env)
                else:
                    kwargs: dict[str, Any] = {
                        "env": child_env,
                        "stdin": subprocess.DEVNULL,
                        "stdout": subprocess.DEVNULL,
                        "stderr": subprocess.DEVNULL,
                        "shell": False,
                    }
                    if sys.platform == "win32":
                        no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                        detached = getattr(subprocess, "DETACHED_PROCESS", 0)
                        kwargs["creationflags"] = no_window | detached
                    else:
                        kwargs["start_new_session"] = True
                    subprocess.Popen(cmd, **kwargs)
                    _LAST_OLLAMA_SPAWN_AT = time.monotonic()
            except Exception:
                return False

    if not wait_for_ready:
        return False

    deadline = time.monotonic() + max(0.5, float(startup_timeout_seconds))
    while time.monotonic() < deadline:
        if _probe_ollama_tags(safe_url, timeout=1.5):
            return True
        time.sleep(0.35)
    return _probe_ollama_tags(safe_url, timeout=1.5)


def _select_best_ollama_model(models: list[Any]) -> str:
    """Prefer the first generative Ollama model over embedding-only models."""
    all_names: list[str] = []
    for entry in models:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or "").strip()
        if not name:
            continue
        all_names.append(name)
        details = entry.get("details")
        family = (
            str(details.get("family") or "").strip().lower()
            if isinstance(details, dict)
            else ""
        )
        if "embed" not in name.lower() and family not in _EMBED_ONLY_FAMILIES:
            return name
    return all_names[0] if all_names else ""


class LLMError(RuntimeError):
    """Base exception for local LLM provider errors."""


class LLMUnavailableError(LLMError):
    """Raised when no local LLM model or runtime is configured or reachable."""


class LLMGenerationError(LLMError):
    """Raised when local LLM inference fails during generation."""


class LLMCancelledError(LLMError):
    """Raised when streaming generation is cancelled by caller or client disconnect."""


CancelCheck = Callable[[], bool]


def _check_cancelled(cancel_check: Optional[CancelCheck]) -> None:
    if cancel_check is not None and cancel_check():
        raise LLMCancelledError("Local LLM generation cancelled.")


class BaseLLMProvider(ABC):
    """Contract implemented by all local LLM providers."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Return short provider identifier."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return configured model identifier or path."""

    @abstractmethod
    def is_available(self) -> tuple[bool, Optional[str]]:
        """Check whether the local LLM model/runtime is ready without remote calls."""

    @abstractmethod
    def stream_generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.2,
        cancel_check: Optional[CancelCheck] = None,
    ) -> Iterator[str]:
        """Yield generated text tokens from the local LLM."""

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.2,
        cancel_check: Optional[CancelCheck] = None,
    ) -> str:
        """Generate a complete response by collecting streamed tokens."""
        parts = list(
            self.stream_generate(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                cancel_check=cancel_check,
            )
        )
        return "".join(parts)


class LlamaCppProvider(BaseLLMProvider):
    """Local GGUF inference provider powered by llama-cpp-python."""

    def __init__(
        self,
        *,
        model_path: str = "",
        models_dir: Path = Path("data/models"),
        context_size: int = 4096,
        n_gpu_layers: int = 0,
        llama_loader: Optional[Callable[..., Any]] = None,
    ) -> None:
        self._raw_model_path = model_path.strip()
        self._models_dir = models_dir
        self._context_size = max(256, int(context_size))
        self._n_gpu_layers = int(n_gpu_layers)
        self._llama_loader = llama_loader
        self._lock = threading.Lock()
        self._model: Any = None
        self._resolved_path: Optional[Path] = None
        self._load_error: Optional[str] = None

    @property
    def provider_name(self) -> str:
        return "llamacpp"

    @property
    def model_name(self) -> str:
        if self._resolved_path is not None:
            return self._resolved_path.name
        return Path(self._raw_model_path).name if self._raw_model_path else ""

    def _resolve_gguf_path(self) -> Path:
        if not self._raw_model_path:
            raise LLMUnavailableError(
                "No local GGUF model configured. Set MINDVAULT_LLM_MODEL_PATH."
            )

        direct = Path(self._raw_model_path).expanduser()
        in_models_dir = (self._models_dir / self._raw_model_path).expanduser()
        candidate = direct if direct.exists() else in_models_dir

        if not candidate.exists() or not candidate.is_file():
            raise LLMUnavailableError(
                f"Configured GGUF model file does not exist: {self._raw_model_path}"
            )
        if candidate.suffix.lower() != ".gguf":
            raise LLMUnavailableError(
                f"Model file '{candidate.name}' must have a .gguf extension."
            )
        if candidate.stat().st_size <= 0:
            raise LLMUnavailableError(f"GGUF model file '{candidate.name}' is empty.")
        return candidate

    def _runtime_installed(self) -> bool:
        if self._llama_loader is not None:
            return True
        return importlib.util.find_spec("llama_cpp") is not None

    def is_available(self) -> tuple[bool, Optional[str]]:
        if self._load_error is not None:
            return False, self._load_error
        try:
            self._resolved_path = self._resolve_gguf_path()
        except LLMUnavailableError as exc:
            return False, str(exc)

        if not self._runtime_installed():
            return False, "llama-cpp-python is not installed in the current environment."
        return True, None

    def _load_llama_cls(self) -> Any:
        if self._llama_loader is not None:
            return self._llama_loader
        try:
            mod = importlib.import_module("llama_cpp")
            return mod.Llama
        except ImportError as exc:
            raise LLMUnavailableError(
                "llama-cpp-python is not installed in the current environment."
            ) from exc

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model

        with self._lock:
            if self._model is not None:
                return self._model
            if self._load_error is not None:
                raise LLMUnavailableError(self._load_error)

            try:
                resolved = self._resolve_gguf_path()
                llama_cls = self._load_llama_cls()
                self._model = llama_cls(
                    model_path=str(resolved),
                    n_ctx=self._context_size,
                    n_gpu_layers=self._n_gpu_layers,
                    verbose=False,
                )
                self._resolved_path = resolved
                return self._model
            except LLMUnavailableError as exc:
                self._load_error = str(exc)
                raise
            except Exception as exc:
                msg = f"Failed to load GGUF model '{self._raw_model_path}': {exc}"
                self._load_error = msg
                raise LLMUnavailableError(msg) from exc

    def stream_generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.2,
        cancel_check: Optional[CancelCheck] = None,
    ) -> Iterator[str]:
        _check_cancelled(cancel_check)
        model = self._ensure_model()
        _check_cancelled(cancel_check)

        try:
            stream = model.create_chat_completion(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=max(1, int(max_tokens)),
                temperature=float(temperature),
                stream=True,
            )
            for chunk in stream:
                _check_cancelled(cancel_check)
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                piece = delta.get("content")
                if isinstance(piece, str) and piece:
                    yield piece
        except LLMCancelledError:
            raise
        except LLMError:
            raise
        except Exception as exc:
            raise LLMGenerationError(f"llama-cpp generation failed: {exc}") from exc


class OllamaProvider(BaseLLMProvider):
    """Optional loopback-only Ollama adapter (never calls remote hosts or /api/pull)."""

    _AVAILABILITY_TTL_SECONDS: float = 10.0

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "",
        timeout_seconds: float = 180.0,
        http_transport: Optional[httpx.BaseTransport] = None,
        auto_start_daemon: Optional[bool] = None,
    ) -> None:
        self._base_url = validate_loopback_http_url(base_url, field_name="ollama_base_url")
        self._configured_model = model.strip()
        self._detected_model: Optional[str] = None
        self._last_available_at: float = 0.0
        self._timeout = float(timeout_seconds)
        if self._timeout <= 0.0:
            raise ValueError("timeout_seconds must be positive.")
        self._transport = http_transport
        self._auto_start_daemon = (
            (http_transport is None) if auto_start_daemon is None else bool(auto_start_daemon)
        )

    @property
    def provider_name(self) -> str:
        return "ollama"

    @property
    def model_name(self) -> str:
        return self._configured_model or self._detected_model or ""

    def _make_client(self, timeout: Optional[float] = None) -> httpx.Client:
        # Disable proxy environment lookup so local Ollama traffic never leaves loopback.
        return httpx.Client(
            base_url=self._base_url,
            timeout=timeout if timeout is not None else self._timeout,
            trust_env=False,
            transport=self._transport,
        )

    def _matches_local_tag(self, available_names: list[str]) -> bool:
        target = self._configured_model
        if target in available_names:
            return True
        target_base = target.split(":", 1)[0]
        return any(name.split(":", 1)[0] == target_base for name in available_names)

    def _fetch_local_models(
        self,
        *,
        allow_autostart: bool = True,
    ) -> tuple[Optional[list[Any]], Optional[str]]:
        try:
            with self._make_client(timeout=min(3.0, self._timeout)) as client:
                resp = client.get("/api/tags")
            if resp.status_code != 200:
                return None, f"Local Ollama returned HTTP {resp.status_code} on /api/tags."
            payload = resp.json()
            models = payload.get("models") or []
            return (models if isinstance(models, list) else []), None
        except Exception as exc:
            if allow_autostart and self._auto_start_daemon:
                if ensure_local_ollama_running(self._base_url, startup_timeout_seconds=25.0):
                    return self._fetch_local_models(allow_autostart=False)
            return None, f"Local Ollama is unreachable at {self._base_url}: {exc}"

    def is_available(self) -> tuple[bool, Optional[str]]:
        if (
            self._transport is None
            and (self._configured_model or self._detected_model)
            and self._last_available_at > 0.0
            and (time.monotonic() - self._last_available_at) < self._AVAILABILITY_TTL_SECONDS
        ):
            return True, None

        models, fetch_error = self._fetch_local_models()
        if models is None:
            self._last_available_at = 0.0
            return False, fetch_error

        names = [str(m.get("name", "")).strip() for m in models if isinstance(m, dict)]
        names = [n for n in names if n]

        if self._configured_model:
            if not self._matches_local_tag(names):
                self._last_available_at = 0.0
                return (
                    False,
                    f"Ollama model '{self._configured_model}' is not pulled locally "
                    "(offline mode).",
                )
            self._last_available_at = time.monotonic()
            return True, None

        chosen = _select_best_ollama_model(models)
        if not chosen:
            self._last_available_at = 0.0
            return (
                False,
                "No local Ollama models installed. Run 'ollama pull <model>' "
                "or set MINDVAULT_OLLAMA_MODEL.",
            )
        self._detected_model = chosen
        self._last_available_at = time.monotonic()
        return True, None

    @staticmethod
    def _iter_chat_response_tokens(
        resp: httpx.Response,
        cancel_check: Optional[CancelCheck],
    ) -> Iterator[str]:
        if resp.status_code != 200:
            detail = resp.read().decode("utf-8", errors="replace")
            raise LLMGenerationError(
                f"Local Ollama returned HTTP {resp.status_code}: {detail[:300]}"
            )
        for line in resp.iter_lines():
            _check_cancelled(cancel_check)
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                raise LLMGenerationError(
                    f"Invalid JSON frame from local Ollama: {exc}"
                ) from exc
            if "error" in data and data["error"]:
                raise LLMGenerationError(str(data["error"]))
            msg = data.get("message") or {}
            piece = msg.get("content")
            if isinstance(piece, str) and piece:
                yield piece
            if data.get("done") is True:
                break

    def stream_generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.2,
        cancel_check: Optional[CancelCheck] = None,
    ) -> Iterator[str]:
        _check_cancelled(cancel_check)
        active_model = self._configured_model or self._detected_model
        if not active_model:
            ok, reason = self.is_available()
            active_model = self._configured_model or self._detected_model
            if not ok or not active_model:
                raise LLMUnavailableError(reason or "No local Ollama model available.")

        try:
            req_body: dict[str, Any] = {
                "model": active_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": True,
                "options": {
                    "temperature": float(temperature),
                    "num_predict": max(1, int(max_tokens)),
                },
            }
            if "return only valid json" in system_prompt.lower():
                req_body["format"] = "json"
            with self._make_client() as client:
                with client.stream("POST", "/api/chat", json=req_body) as resp:
                    if resp.status_code == 404 and not self._configured_model:
                        self._detected_model = None
                        self._last_available_at = 0.0
                        ok, _reason = self.is_available()
                        retry_model = self._detected_model
                        if ok and retry_model and retry_model != active_model:
                            req_body["model"] = retry_model
                            with client.stream("POST", "/api/chat", json=req_body) as retry_resp:
                                yield from self._iter_chat_response_tokens(
                                    retry_resp,
                                    cancel_check,
                                )
                            return
                    yield from self._iter_chat_response_tokens(resp, cancel_check)
        except LLMCancelledError:
            raise
        except LLMError:
            self._last_available_at = 0.0
            raise
        except httpx.HTTPError as exc:
            self._last_available_at = 0.0
            if self._auto_start_daemon and ensure_local_ollama_running(
                self._base_url, startup_timeout_seconds=25.0
            ):
                raise LLMUnavailableError(
                    "Local Ollama restarted in background; please retry your query."
                ) from exc
            raise LLMUnavailableError(
                f"Failed communicating with local Ollama at {self._base_url}: {exc}"
            ) from exc
        except Exception as exc:
            self._last_available_at = 0.0
            raise LLMGenerationError(f"Ollama generation failed: {exc}") from exc


_VAULT_CHUNK_RE = re.compile(r"<vault_chunk>(.*?)</vault_chunk>", re.DOTALL | re.IGNORECASE)
_VAULT_EVIDENCE_RE = re.compile(
    r'<vault_evidence\s+id="([^"]+)"[^>]*>(.*?)</vault_evidence>',
    re.DOTALL | re.IGNORECASE,
)
_USER_QUESTION_RE = re.compile(r"User Question:\s*(.+)\Z", re.DOTALL | re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_TOKEN_RE = re.compile(r"[a-z0-9_]{2,}")
_STOPWORDS = frozenset(
    {
        "about",
        "and",
        "are",
        "for",
        "from",
        "have",
        "how",
        "into",
        "that",
        "the",
        "this",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)


class ExtractiveFallbackLLMProvider(BaseLLMProvider):
    """Offline deterministic fallback when no GGUF or local Ollama model is active."""

    @property
    def provider_name(self) -> str:
        return "extractive"

    @property
    def model_name(self) -> str:
        return "local-extractive-fallback"

    def is_available(self) -> tuple[bool, Optional[str]]:
        return True, None

    @staticmethod
    def _trim_words(text: str, max_words: int = 20) -> str:
        words = " ".join((text or "").strip().split()).split()
        if not words:
            return ""
        if len(words) > max_words:
            words = words[:max_words]
        cleaned = " ".join(words).strip(" ,;:-")
        if cleaned and cleaned[-1] not in ".!?":
            cleaned += "."
        return cleaned

    def _extract_beliefs_json(self, user_prompt: str) -> str:
        match = _VAULT_CHUNK_RE.search(user_prompt or "")
        body = match.group(1) if match else (user_prompt or "")
        beliefs: list[dict[str, Any]] = []
        seen: set[str] = set()
        for raw_piece in _SENTENCE_SPLIT_RE.split(body):
            words = raw_piece.strip().split()
            if len(words) < 3:
                continue
            trimmed = self._trim_words(raw_piece, max_words=20)
            key = trimmed.lower()
            if not trimmed or key in seen:
                continue
            seen.add(key)
            beliefs.append({"text": trimmed, "confidence": 0.72})
            if len(beliefs) >= 5:
                break
        return json.dumps({"beliefs": beliefs})

    @staticmethod
    def _rank_evidence_sentences(
        query: str,
        sources: list[tuple[str, str]],
        limit: int = 4,
    ) -> list[tuple[str, str]]:
        q_tokens = {
            tok for tok in _TOKEN_RE.findall((query or "").lower()) if tok not in _STOPWORDS
        }
        scored: list[tuple[int, int, str, str]] = []
        order = 0
        for label, content in sources:
            for piece in _SENTENCE_SPLIT_RE.split(content):
                cleaned = " ".join(piece.split()).strip()
                if len(cleaned) < 12:
                    continue
                s_tokens = set(_TOKEN_RE.findall(cleaned.lower()))
                overlap = len(q_tokens & s_tokens) if q_tokens else 0
                scored.append((overlap, -order, label, cleaned))
                order += 1

        if not scored:
            return [
                (label, " ".join(content.split())[:240].strip())
                for label, content in sources[:limit]
                if content.strip()
            ]

        scored.sort(key=lambda row: (-row[0], row[1]))
        picked: list[tuple[str, str]] = []
        seen_text: set[str] = set()
        for _overlap, _neg_ord, label, sentence in scored:
            norm = sentence.lower()
            if norm in seen_text:
                continue
            seen_text.add(norm)
            picked.append((label, sentence))
            if len(picked) >= limit:
                break
        return picked

    def _build_extractive_answer(self, system_prompt: str, user_prompt: str) -> str:
        sources = [
            (m.group(1).strip(), m.group(2).strip())
            for m in _VAULT_EVIDENCE_RE.finditer(user_prompt or "")
        ]
        if not sources:
            return (
                "No matching notes were found in your local MindVault yet. "
                "Ingest Markdown, TXT, PDF, or image notes in the Research tab first."
            )

        q_match = _USER_QUESTION_RE.search(user_prompt or "")
        question = q_match.group(1).strip() if q_match else ""
        sys_upper = (system_prompt or "").upper()
        max_items = 2 if "ANSWER MODE: BRIEF." in sys_upper else 4
        highlights = self._rank_evidence_sentences(question, sources, limit=max_items)
        if not highlights:
            highlights = [(lbl, " ".join(txt.split())[:220]) for lbl, txt in sources[:max_items]]

        if "SOCRATIC MODE ENABLED" in sys_upper:
            lead_label, lead_sentence = highlights[0]
            lines = [
                f"Your local notes highlight: {lead_sentence} [{lead_label}]",
                "",
                f"1. How does the claim from [{lead_label}] apply to your question?",
                "2. What edge cases or competing assumptions in your vault might challenge it?",
            ]
            return "\n".join(lines)

        if "ANSWER MODE: FULL." in sys_upper:
            direct = " ".join(f"{sent} [{lbl}]" for lbl, sent in highlights[:2])
            analysis = "\n".join(f"- {sent} [{lbl}]" for lbl, sent in highlights)
            return "\n".join(
                [
                    "## Direct Answer",
                    direct,
                    "",
                    "## Evidence & Analysis",
                    analysis,
                    "",
                    "## Limitations & Open Questions",
                    "Generated with local extractive synthesis (no GGUF or Ollama model active).",
                ]
            )

        if "ANSWER MODE: BRIEF." in sys_upper:
            return " ".join(f"{sent} [{lbl}]" for lbl, sent in highlights[:2])

        bullet_lines = [f"- {sent} [{lbl}]" for lbl, sent in highlights]
        return "\n".join(["Grounded findings from your local vault:", *bullet_lines])

    def stream_generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.2,
        cancel_check: Optional[CancelCheck] = None,
    ) -> Iterator[str]:
        del max_tokens, temperature
        _check_cancelled(cancel_check)
        sys_lower = (system_prompt or "").lower()
        if "extract" in sys_lower and "<vault_chunk>" in (user_prompt or "").lower():
            yield self._extract_beliefs_json(user_prompt)
            return

        answer = self._build_extractive_answer(system_prompt, user_prompt)
        words = answer.split(" ")
        for idx, token in enumerate(words):
            _check_cancelled(cancel_check)
            yield token if idx == 0 else f" {token}"


def create_llm_provider(settings: Settings) -> BaseLLMProvider:
    """Instantiate the configured local LLM provider from Settings."""
    if settings.llm_provider == "ollama":
        return OllamaProvider(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            timeout_seconds=settings.ollama_timeout_seconds,
        )
    if settings.llm_provider == "extractive":
        return ExtractiveFallbackLLMProvider()
    return LlamaCppProvider(
        model_path=settings.llm_model_path,
        models_dir=settings.models_dir,
        context_size=settings.llm_context_size,
        n_gpu_layers=settings.llm_n_gpu_layers,
    )
