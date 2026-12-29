"""Allow invoking the DFC CLI with ``python -m dfc``."""

from dfc.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
