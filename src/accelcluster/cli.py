"""Console entry points. One per stage so each can run as an orchestrated wheel task."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import stages


def _base(desc: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--data-root", type=Path, required=True, help="mouse folder containing recordings")
    p.add_argument("--out", type=Path, required=True, help="output directory for this mouse")
    p.add_argument("--force", action="store_true", help="recompute even if outputs exist")
    return p


def decode_main(argv: list[str] | None = None) -> None:
    a = _base("Decode Harp .bin logs to Parquet").parse_args(argv)
    stages.run_decode(a.data_root, a.out, force=a.force)
