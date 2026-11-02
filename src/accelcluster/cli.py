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


def windows_main(argv: list[str] | None = None) -> None:
    from .features import ProcessingOptions

    p = argparse.ArgumentParser(description="Clean, filter, featurise and histogram decoded parts")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--highpass", choices=["filtfilt", "legacy_manual"], default="filtfilt")
    p.add_argument("--medfilt", choices=["zeropad", "legacy_shrink"], default="zeropad")
    p.add_argument("--arena", choices=["3d", "of_sb"], default="3d")
    p.add_argument("--connection", choices=["wireless", "wired"], default="wireless")
    a = p.parse_args(argv)
    opt = ProcessingOptions(highpass=a.highpass, medfilt=a.medfilt, arena=a.arena, connection=a.connection)
    meta = stages.run_windows(a.out, opt)
    print(f"{len(meta)} windows from {meta['part_id'].nunique()} parts")


def review_main(argv: list[str] | None = None) -> None:
    import json

    from .bench import load_frames
    from .review import build_review

    p = argparse.ArgumentParser(description="Build a blind human-review page of cluster video clips")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tag", required=True, help="run under <out>/clusters/<tag>")
    p.add_argument("--n-long", type=int, default=3)
    p.add_argument("--n-random", type=int, default=5)
    p.add_argument("--decoys", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    d = a.out / "clusters" / a.tag
    dec = json.loads((a.out / "decode.manifest.json").read_text())
    trackcrop = {p["part_id"]: Path(p["gh_trackcrop"])
                 for p in dec["parts"] if p.get("gh_trackcrop") not in (None, "None")}
    info = build_review(d / "review", load_frames(d / "frame_labels.parquet"), trackcrop, n_long=a.n_long,
                        n_random=a.n_random, n_decoys=a.decoys, seed=a.seed, name=a.tag)
    print(json.dumps(info))
