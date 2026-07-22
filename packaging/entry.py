"""Entry point for a frozen (PyInstaller) DeskWatch build.

A frozen app has no `python -m deskwatch`, so PyInstaller needs a concrete
script to freeze. This is it: it just hands off to the normal CLI.
"""

from deskwatch.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
