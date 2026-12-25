"""Per-session QC table for a cohort (one ac-decode + ac-windows output per animal). Genotype-blind: data quality only.

    python scripts/session_qc.py --cohort /work/ac-out/mp1/legacy --inventory /work/inventory/harp_recordings.tsv \
        --out /work/reports/mitopark_qc_cohort1.csv

A session is a recording (its parts merged). Columns: mouse, recording, week (from w8 / wk16 / week24 in the
recording path), arena, tags (saline, ldopa, pre, post), parts, hours, motion samples, windows kept and dropped
(IMU data loss, %, not counting windows dropped because the board was off the animal), minutes with the board off,
 camera pulses, centroid track present, board lateral axis and tilt (from the NAS inventory, by Harp
file name), excluded parts at decode, and QC flags (proposed rules: > 10% windows dropped, no camera pulses, week or
arena not resolved, lateral axis not y).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from accelcluster.dataset import ARENA_PATTERNS, arena_of
from accelcluster.features import FS, WIN

WEEK_RE = re.compile(r"(?:week|wk|w)[_ ]?(\d{1,2})(?![0-9])", re.I)
TAGS = ("saline", "ldopa", "pre", "post")
ARENAS = {lab for _, lab in ARENA_PATTERNS}


def week_of(part_id: str) -> int | None:
    """The week from the recording name, else from the week folder (recording first: folder names have typos)."""
    parts = part_id.split("__")
    for chunk in sorted(parts, key=lambda c: 0 if re.match(r"\d{6}_", c) else 1):
        m = WEEK_RE.findall(chunk)
        if m:
            return int(m[-1])
    return None


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cohort", type=Path, required=True)
    ap.add_argument("--inventory", type=Path, help="NAS inventory TSV (scripts/inventory_recordings.py)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-loss", type=float, default=0.10)
    a = ap.parse_args(argv)
    board = {}
    if a.inventory:
        inv = pd.read_csv(a.inventory, sep="\t", dtype=str, keep_default_na=False)
        inv["name"] = inv["path"].str.replace("\\", "/", regex=False).str.split("/").str[-1]
        board = {r.name: (r.lateral_axis, r.tilt_deg) for r in inv.itertuples() if r.duplicate_of == ""}
    rows = []
    for mdir in sorted(p for p in a.cohort.iterdir() if (p / "decode.manifest.json").exists()):
        dec = json.loads((mdir / "decode.manifest.json").read_text())
        w = pd.read_parquet(mdir / "windows.parquet", columns=["part_id", "recording", "t_start", "t_end"])
        kept = w.groupby("part_id").size()
        off = json.loads((mdir / "windows.manifest.json").read_text()).get("sensor_off_windows", {})
        span = w.groupby("part_id").agg(t0=("t_start", "min"), t1=("t_end", "max"))
        by_rec: dict[str, list[dict]] = {}
        for p in dec["parts"]:
            by_rec.setdefault(p["recording"], []).append(p)
        excluded = {e.get("part_id", ""): e["reason"] for e in dec.get("excluded_parts", [])}
        for rec, ps in by_rec.items():
            n_motion = sum(p.get("n_motion", 0) for p in ps)
            n_kept = int(sum(kept.get(p["part_id"], 0) for p in ps))
            n_off = sum(off.get(p["part_id"], 0) for p in ps)
            possible = n_motion // WIN - n_off
            hours = sum((span.loc[p["part_id"], "t1"] - span.loc[p["part_id"], "t0"]) / 3600
                        for p in ps if p["part_id"] in span.index)
            names = [Path(p["harp_bin"]).name for p in ps]
            axes = [board.get(n, ("", "")) for n in names]
            pid = ps[0]["part_id"]
            low = pid.lower()
            row = {"mouse": mdir.name, "recording": rec, "week": week_of(pid), "arena": arena_of(rec),
                   "tags": ";".join(t for t in TAGS if re.search(rf"(?<![a-z]){t}", low)),
                   "parts": len(ps), "hours": round(hours, 2), "motion_samples": n_motion, "windows_kept": n_kept,
                   # clean_motion inserts samples at counter gaps, so kept can exceed n_motion // WIN by a little
                   "dropped_pct": round(max(0.0, 100 * (1 - n_kept / possible)), 2) if possible > 0 else 0.0,
                   "sensor_off_min": round(n_off * WIN / FS / 60, 1),
                   "camera_pulses": sum(p.get("n_cam_pulses", 0) for p in ps),
                   "centroid": all(p.get("centroid") not in (None, "None") for p in ps),
                   "lateral_axis": ",".join(sorted({x for x, _ in axes if x})),
                   "tilt_deg": ",".join(t for _, t in axes if t),
                   "excluded_parts": ";".join(f"{k}: {v}" for k, v in excluded.items() if rec in k)}
            flags = []
            if row["dropped_pct"] > 100 * a.max_loss:
                flags.append("data_loss")
            if row["camera_pulses"] == 0:
                flags.append("no_camera_pulses")
            if row["week"] is None:
                flags.append("week_unresolved")
            if row["arena"] not in ARENAS:
                flags.append("arena_unresolved")
            if row["lateral_axis"] and row["lateral_axis"] != "y":
                flags.append("board_axes")
            row["qc_flags"] = ";".join(flags)
            rows.append(row)
    df = pd.DataFrame(rows).sort_values(["mouse", "week", "arena"], na_position="last")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"{len(df)} sessions, {df['mouse'].nunique()} mice, {df['hours'].sum():.0f} h; flagged: "
          f"{(df['qc_flags'] != '').sum()} ({df['qc_flags'].str.split(';').explode().value_counts().to_dict()})")


if __name__ == "__main__":
    main()
