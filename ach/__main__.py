"""``python -m ach`` — same entry as the ``ach`` console script."""

from ach.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
