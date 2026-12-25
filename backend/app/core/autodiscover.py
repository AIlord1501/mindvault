"""Offline local model auto-discovery for zero-config desktop startup."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import httpx

from app.core.config import validate_loopback_http_url
from app.models.llm import (
    _select_best_ollama_model,
    ensure_local_ollama_running,
    find_local_ollama_binary,
    has_local_ollama_models_on_disk,
)

_TRUTHY_DISABLE = frozenset({"0", "false", "no", "off"})
_PREFERRED_HF_EMBED_MODELS = (
    "models--BAAI--bge-small-en-v1.5",
    "models--sentence-transformers--all-MiniLM-L6-v2",
    "models--BAAI--bge-base-en-v1.5",
)


def _autodiscover_enabled() -> bool:
    raw = os.getenv("MINDVAULT_AUTO_DISCOVER", "true").strip().lower()
    return raw not in _TRUTHY_DISABLE


def _discover_gguf(models_dir: Path) -> str:
    if importlib.util.find_spec("llama_cpp") is None or not models_dir.is_dir():
        return ""
    for candidate in sorted(models_dir.glob("*.gguf")):
        if candidate.is_file() and candidate.stat().st_size > 0:
            return str(candidate)
    return ""


def _ollama_autostart_enabled() -> bool:
    raw = os.getenv("MINDVAULT_OLLAMA_AUTO_START", "true").strip().lower()
    return raw not in _TRUTHY_DISABLE


def _discover_loopback_ollama(ollama_base_url: str) -> tuple[bool, str]:
    try:
        safe_url = validate_loopback_http_url(ollama_base_url, field_name="ollama_base_url")
    except ValueError:
        return False, ""

    # 1. Fast probe: already running loopback Ollama daemon.
    try:
        # Disable environment proxies so probe traffic stays strictly on loopback.
        with httpx.Client(base_url=safe_url, timeout=1.5, trust_env=False) as client:
            resp = client.get("/api/tags")
        if resp.status_code == 200:
            models = (resp.json() or {}).get("models") or []
            chosen = _select_best_ollama_model(models if isinstance(models, list) else [])
            if chosen:
                return True, chosen
    except Exception:
        pass

    if not _ollama_autostart_enabled():
        return False, ""

    ollama_bin = find_local_ollama_binary()
    if ollama_bin is None:
        return False, ""

    # 2. Installed binary + local model manifests on disk: spawn headless non-blocking so
    #    backend binds 127.0.0.1:8765 immediately while `ollama serve` finishes warming up.
    if has_local_ollama_models_on_disk():
        ensure_local_ollama_running(safe_url, wait_for_ready=False)
        return True, ""

    # 3. Custom model directory fallback: wait up to 15s and confirm via /api/tags.
    try:
        if not ensure_local_ollama_running(safe_url, startup_timeout_seconds=15.0):
            return False, ""
        with httpx.Client(base_url=safe_url, timeout=3.0, trust_env=False) as client:
            resp = client.get("/api/tags")
        if resp.status_code != 200:
            return False, ""
        models = (resp.json() or {}).get("models") or []
        chosen = _select_best_ollama_model(models if isinstance(models, list) else [])
        return (bool(chosen), chosen)
    except Exception:
        return False, ""


def _is_valid_hf_embed_dir(path: Path) -> bool:
    return path.is_dir() and (path / "config.json").is_file() and (path / "modules.json").is_file()


def _discover_local_embedding(models_dir: Path, hf_hub_dir: Path) -> str:
    if importlib.util.find_spec("sentence_transformers") is None:
        return ""

    if models_dir.is_dir():
        for child in sorted(models_dir.iterdir()):
            if _is_valid_hf_embed_dir(child):
                return str(child)

    if hf_hub_dir.is_dir():
        for folder_name in _PREFERRED_HF_EMBED_MODELS:
            snaps_root = hf_hub_dir / folder_name / "snapshots"
            if not snaps_root.is_dir():
                continue
            snapshots = [p for p in sorted(snaps_root.iterdir()) if _is_valid_hf_embed_dir(p)]
            if snapshots:
                return str(snapshots[-1])

        for model_dir in sorted(hf_hub_dir.glob("models--*")):
            snaps_root = model_dir / "snapshots"
            if not snaps_root.is_dir():
                continue
            snapshots = [p for p in sorted(snaps_root.iterdir()) if _is_valid_hf_embed_dir(p)]
            if snapshots:
                return str(snapshots[-1])

    return ""


def apply_local_autodiscovery(
    *,
    models_dir: Path = Path("data/models"),
    ollama_base_url: str = "http://127.0.0.1:11434",
    hf_hub_dir: Path | None = None,
) -> dict[str, str]:
    """Populate unset local LLM and embedding env vars from already-installed offline assets."""
    if not _autodiscover_enabled():
        return {}

    applied: dict[str, str] = {}

    has_explicit_llm = any(
        bool(os.getenv(key, "").strip())
        for key in ("MINDVAULT_LLM_PROVIDER", "MINDVAULT_LLM_MODEL_PATH", "MINDVAULT_OLLAMA_MODEL")
    )
    if not has_explicit_llm:
        gguf_path = _discover_gguf(models_dir)
        if gguf_path:
            os.environ["MINDVAULT_LLM_PROVIDER"] = "llamacpp"
            os.environ["MINDVAULT_LLM_MODEL_PATH"] = gguf_path
            applied["MINDVAULT_LLM_PROVIDER"] = "llamacpp"
            applied["MINDVAULT_LLM_MODEL_PATH"] = gguf_path
        else:
            ollama_ready, ollama_model = _discover_loopback_ollama(ollama_base_url)
            if ollama_ready:
                os.environ["MINDVAULT_LLM_PROVIDER"] = "ollama"
                applied["MINDVAULT_LLM_PROVIDER"] = "ollama"
                if ollama_model:
                    applied["detected_ollama_model"] = ollama_model
            else:
                os.environ["MINDVAULT_LLM_PROVIDER"] = "extractive"
                applied["MINDVAULT_LLM_PROVIDER"] = "extractive"

    if not os.getenv("MINDVAULT_EMBEDDING_MODEL", "").strip():
        resolved_hf = (
            hf_hub_dir
            if hf_hub_dir is not None
            else (Path.home() / ".cache" / "huggingface" / "hub")
        )
        embed_path = _discover_local_embedding(models_dir, resolved_hf)
        if embed_path:
            os.environ["MINDVAULT_EMBEDDING_MODEL"] = embed_path
            applied["MINDVAULT_EMBEDDING_MODEL"] = embed_path

    return applied
