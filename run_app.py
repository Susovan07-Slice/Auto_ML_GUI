"""Convenience launcher for AutoML Studio (backend + built white-theme UI)."""

import sys
import webbrowser
from pathlib import Path

import uvicorn

BACKEND_DIR = Path(__file__).resolve().parent / "backend"
sys.path.insert(0, str(BACKEND_DIR))

import server  # noqa: E402


if __name__ == "__main__":
    url = "http://127.0.0.1:8000"
    print(f"Starting AutoML Studio at {url} ...")
    webbrowser.open(url)
    uvicorn.run(server.app, host="127.0.0.1", port=8000, log_level="info")

