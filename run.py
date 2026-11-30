"""Minimal local launcher for the MindVault FastAPI backend."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ROOT_DIR / "backend"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the local MindVault launcher."""
    parser = argparse.ArgumentParser(description="Run the local MindVault backend server.")
    parser.add_argument(
        "--host",
        default=None,
        help="Loopback bind host (must be 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Loopback bind port (default: MINDVAULT_PORT or 8765).",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable Uvicorn auto-reload for local development.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate configuration and exit without starting the server.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Validate settings and optionally start Uvicorn bound to 127.0.0.1."""
    if str(BACKEND_DIR) not in sys.path:
        sys.path.insert(0, str(BACKEND_DIR))
    from app.core.autodiscover import apply_local_autodiscovery
    from app.core.config import Settings
    from app.models.llm import create_llm_provider

    args = parse_args(argv)
    models_dir = Path(os.getenv("MINDVAULT_MODELS_DIR", "data/models")).expanduser()
    ollama_url = os.getenv("MINDVAULT_OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip()
    apply_local_autodiscovery(models_dir=models_dir, ollama_base_url=ollama_url)

    base = Settings.from_env()
    # Validate loopback bind constraints before Uvicorn loads the ASGI app.
    settings = replace(
        base,
        host=args.host if args.host is not None else base.host,
        port=args.port if args.port is not None else base.port,
    )

    if args.check:
        detected_ollama = settings.ollama_model
        if settings.llm_provider == "ollama" and not detected_ollama:
            provider = create_llm_provider(settings)
            provider.is_available()
            detected_ollama = provider.model_name
        summary = {
            "status": "ok",
            "host": settings.host,
            "port": settings.port,
            "offline_only": settings.offline_only,
            "llm_provider": settings.llm_provider,
            "ollama_model": detected_ollama,
            "llm_model_path": settings.llm_model_path,
            "embedding_model": settings.embedding_model,
            "data_dir": str(settings.data_dir),
        }
        print(json.dumps(summary))
        return 0

    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=args.reload,
        app_dir=str(BACKEND_DIR),
        timeout_graceful_shutdown=5,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
