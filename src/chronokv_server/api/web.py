from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

WEB_DIR_ENV = "CHRONOKV_WEB_DIR"


def default_web_dir() -> Path:
    override = os.environ.get(WEB_DIR_ENV)
    if override:
        return Path(override)
    repo_web = Path(__file__).resolve().parents[3] / "web"
    if (repo_web / "index.html").is_file():
        return repo_web
    return Path(__file__).resolve().parents[1] / "web"


def mount_web(app: FastAPI, web_dir: Path) -> None:
    # Must be the last mount: a "/" mount shadows any route registered after it.
    if not (web_dir / "index.html").is_file():
        raise FileNotFoundError(f"playground UI not found: {web_dir / 'index.html'} (set {WEB_DIR_ENV})")
    app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")
