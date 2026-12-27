"""Run the Aster | AutoML Workspace from the command line and open Firefox.

    .venv\\Scripts\\python run_server.py
"""
from __future__ import annotations

import os
import sys
import threading
import webbrowser

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import matplotlib  # noqa: E402
matplotlib.use("Agg")

from backend import config  # noqa: E402
from backend.app import web  # noqa: E402


def _open_browser() -> None:
    url = f"http://{config.HOST}:{config.PORT}"
    try:
        browser = webbrowser.get("firefox")
        browser.open(url, new=2)
        print(f"Opened Firefox -> {url}")
    except webbrowser.Error:
        webbrowser.open(url, new=2)
        print(f"No Firefox controller found; opened default browser -> {url}")


if __name__ == "__main__":
    url = f"http://{config.HOST}:{config.PORT}"
    print("=" * 64)
    print("  Aster | AutoML Workspace  (Groq + Qwen backend)")
    print(f"  URL : {url}")
    print("  Quit : Ctrl+C (or close this window)")
    print("  Tip  : click the 'API' button (bottom-left) to enter your Groq key")
    print("=" * 64)
    threading.Timer(1.5, _open_browser).start()
    web.run(host=config.HOST, port=config.PORT, use_reloader=False, threaded=True)
