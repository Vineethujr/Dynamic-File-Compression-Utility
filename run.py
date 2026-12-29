"""One-command launcher for the DFC Streamlit web application."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path


def main() -> int:
    """Start ``app.py`` via Streamlit using the active Python interpreter."""
    if importlib.util.find_spec("streamlit") is None:
        print(
            "ERROR: Streamlit is not installed in the active Python environment.\n"
            "Install project dependencies first:\n"
            "  pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1

    app_path = Path(__file__).resolve().parent / "app.py"
    if not app_path.exists():
        print(f"ERROR: Could not locate Streamlit entry point: {app_path}", file=sys.stderr)
        return 1

    cmd = [sys.executable, "-m", "streamlit", "run", str(app_path)]
    try:
        return subprocess.call(cmd)
    except KeyboardInterrupt:
        print("\nDFC web application stopped.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
