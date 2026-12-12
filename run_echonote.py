"""Launcher used by PyInstaller (it needs a plain script, not a package)."""

import sys

from echonote.__main__ import main

if __name__ == "__main__":
    sys.exit(main())
