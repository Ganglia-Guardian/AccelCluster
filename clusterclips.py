#!/usr/bin/env python
"""Entry point: run from the repo root with `uv run clusterclips.py --help`."""

import sys

from clusterclips_src.cli import main

if __name__ == "__main__":
    sys.exit(main())
