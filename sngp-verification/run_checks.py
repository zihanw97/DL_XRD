#!/usr/bin/env python3
"""Run the included CPU verification from any working directory."""

import sys

sys.dont_write_bytecode = True

from verification.runner import main


if __name__ == "__main__":
    raise SystemExit(main())
