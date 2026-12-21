"""Root CLI entrypoint so `python main.py` runs one sync cycle and exits cleanly."""

from __future__ import annotations

import sys

from src.main import main

if __name__ == "__main__":
    sys.exit(main())
