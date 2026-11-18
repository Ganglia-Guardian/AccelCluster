"""Copy the raw files the pipeline needs from a (slow, read-only) NAS mouse folder to local disk.

Reading recordings straight off the NAS is slow (measured 1.6 MB/s through WSL drvfs, 8 MB/s native Windows SMB for
centroid CSVs), so every stage runs on a local copy. This script only ever **reads** the source: plain copies, no
moves, no attribute changes, nothing written under ``--src``. Run it natively on the host (fastest SMB path):

    uv run scripts/stage_data.py --src Y:/3darena_behavior/wildtype_062425/021125_20 --dst <work>/data/021125_20

Per part (a folder with one ``Harp-Motion*.bin``, as in ``discover``) it copies the Harp log, ``gh_timestamps`` and
``mouse_centroid``; ``--video`` adds ``gh_trackcrop`` (needed only for review clips). The folder layout below
``--src`` is kept, files already present with the same size and mtime are skipped, and ``staged.json`` in ``--dst``
records each file's source path, size and mtime. It refuses to start if the copy would leave less than
``--reserve-frac`` (default 20%) of the destination disk's *current free space*, or less than ``--min-free-gb``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from accelcluster.discover import discover


def _inside(a: Path, b: Path) -> bool:
    return a == b or b in a.parents


def read_harp_list(path: Path) -> list[Path]:
    """Harp log paths from a text file (one per line; POSIX /y/... is mapped to Y:/ on Windows) or an inventory TSV."""
    if path.suffix == ".tsv":
        lines = pd.read_csv(path, sep="	", usecols=["path"])["path"].tolist()
    else:
        lines = [x.strip() for x in path.read_text().splitlines() if x.strip()]
    out = []
    for x in lines:
        if os.name == "nt" and re.match(r"^/[a-z]/", x):
            x = f"{x[1].upper()}:{x[2:]}"
        out.append(Path(x))
    return out


def files_to_stage(src: Path, video: bool, harps: list[Path] | None = None) -> list[Path]:
    out: dict[Path, None] = {}  # ordered and de-duplicated: never copy one file from two threads
    for p in discover(src, harps=harps):
        for f in (p.harp_bin, p.gh_timestamps, p.centroid, p.gh_trackcrop if video else None):
            if f is not None:
                out[f] = None
    return list(out)


def _is_current(f: Path, target: Path) -> bool:
    if not target.exists():
        return False
    s, t = f.stat(), target.stat()
    return t.st_size == s.st_size and int(t.st_mtime) == int(s.st_mtime)


def check_free_space(dst: Path, needed: int, reserve_frac: float, min_free_gb: float = 0.0) -> None:
    """Refuse if copying ``needed`` bytes would leave less than ``reserve_frac`` of the current free space, or less
    than ``min_free_gb``, free on the destination disk."""
    anchor = next(p for p in (dst, *dst.parents) if p.exists())
    free = shutil.disk_usage(anchor).free
    floor = max(reserve_frac * free, min_free_gb * 1e9)
    left = free - needed
    if left < floor:
        raise SystemExit(f"refusing: copying {needed / 1e9:.1f} GB would leave {left / 1e9:.0f} GB free on "
                         f"{anchor.anchor} (floor {floor / 1e9:.0f} GB); free space first")
    print(f"disk: {free / 1e9:.0f} GB free, {needed / 1e9:.1f} GB to copy, {left / 1e9:.0f} GB left "
          f"(floor {floor / 1e9:.0f} GB)")


def _copy(f: Path, src: Path, dst: Path) -> dict:
    st = f.stat()
    target = dst / f.relative_to(src)
    rec = {"file": str(target.relative_to(dst)), "source": str(f), "bytes": st.st_size, "mtime": st.st_mtime}
    if _is_current(f, target):
        return {**rec, "copied": False}
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".partial")
    shutil.copyfile(f, tmp)  # reads the source only
    os.utime(tmp, (st.st_atime, st.st_mtime))  # sets times on the local copy, not the source
    tmp.replace(target)
    return {**rec, "copied": True}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", type=Path, required=True, help="mouse folder on the NAS (read only)")
    ap.add_argument("--dst", type=Path, required=True, help="local folder to copy into")
    ap.add_argument("--video", action="store_true", help="also copy gh_trackcrop videos (for review clips)")
    ap.add_argument("--jobs", type=int, default=8, help="parallel copies")
    ap.add_argument("--harp-list", type=Path,
                    help="known Harp logs (inventory TSV or path list) instead of walking --src on the NAS")
    ap.add_argument("--reserve-frac", type=float, default=0.2,
                    help="share of the destination's current free space that must stay free")
    ap.add_argument("--min-free-gb", type=float, default=0.0, help="absolute free-space floor on the destination (GB)")
    a = ap.parse_args(argv)
    src, dst = a.src.resolve(), a.dst.resolve()
    if _inside(dst, src) or _inside(src, dst):
        raise SystemExit(f"refusing: --dst {dst} and --src {src} overlap")
    harps = [h.resolve() for h in read_harp_list(a.harp_list)] if a.harp_list else None
    files = files_to_stage(src, a.video, harps)
    check_free_space(dst, sum(f.stat().st_size for f in files if not _is_current(f, dst / f.relative_to(src))),
                     a.reserve_frac, a.min_free_gb)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        recs = list(ex.map(lambda f: _copy(f, src, dst), files))
    secs = time.perf_counter() - t0
    copied = [r for r in recs if r["copied"]]
    mb = sum(r["bytes"] for r in copied) / 1e6
    (dst / "staged.json").write_text(json.dumps({
        "source": str(src), "staged_at": datetime.now(UTC).isoformat(timespec="seconds"), "video": a.video,
        "files": recs}, indent=1))
    print(f"{len(recs)} files ({len(copied)} copied, {mb:.0f} MB) in {secs:.1f} s"
          + (f" = {mb / secs:.0f} MB/s" if copied and secs > 0 else ""))


if __name__ == "__main__":
    main()
