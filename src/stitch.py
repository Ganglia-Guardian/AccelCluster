"""Stitch a collected mouse's per-week groups into one file of each kind.

The collect/partition flow leaves a mouse folder with one finalized *group* per
week (and per L-DOPA challenge), each holding the same four files::

    <out>/
        week8/   gh.avi  gh_trackcrop.avi  gh_timestamps.csv  harp_motion.csv
        week9/   ...
        ...
        week24/  ...
        LDOPA_week24_hightier_saline/  ...
        LDOPA_week24_hightier_ldopa/   ...
        manifest.csv

This step concatenates the same kind across every group -- all ``gh.avi`` into
one ``gh.avi``, all trackcrop into one, all timestamps into one, all IMU into one
-- in ascending-by-week order (L-DOPA week-24 challenges fall after the plain
week24, saline before ldopa). The per-group folders are then removed, leaving a
flat result::

    <out>/
        gh.avi
        gh_trackcrop.avi
        gh_timestamps.csv
        harp_motion.csv
        manifest.csv          <- stitch order/labels + per-segment boundaries

The manifest records, for each segment in concatenation order, its label, week,
and size (video seconds, CSV rows) so the boundaries inside each stitched file
can be reconstructed (cumulative sum of the per-segment counts).

Video concatenation, CSV appending, and ffmpeg resolution are reused from
:mod:`partition`; only the cross-group ordering and manifest live here.
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import sys
from pathlib import Path

from partition import (  # noqa: E402
    FINAL_NAMES,
    _concat_csv,
    _concat_videos,
    _video_duration,
    ensure_ffmpeg,
)

# Week number embedded in a group name, e.g. "week8" / "LDOPA_week24_...".
_WEEK_RE = re.compile(r"week(\d+)", re.IGNORECASE)
# L-DOPA challenge conditions, in the order they should appear after the week.
_COND_RANK = {"saline": 0, "ldopa": 1}

# Manifest columns describing each segment in concatenation order.
STITCH_FIELDS = [
    "order",
    "label",
    "week",
    "gh_seconds",
    "trackcrop_seconds",
    "timestamps_rows",
    "imu_rows",
    "source_dir",
]


def _group_sort_key(name: str) -> tuple[int, int, int, str]:
    """Ascending-by-week ordering key for a group folder name.

    Plain weeks sort by their number; the week-24 L-DOPA challenges sort *after*
    the plain week24 (saline before ldopa); anything without a week (e.g. a
    wildtype mouse-id group) sorts last, alphabetically.
    """
    low = name.lower()
    m = _WEEK_RE.search(low)
    week = int(m.group(1)) if m else 10 ** 6
    is_ldopa = 1 if ("ldopa" in low or "l_dopa" in low) else 0
    cond = next((rank for c, rank in _COND_RANK.items() if c in low), 0)
    return (week, is_ldopa, cond, name)


def discover_groups(out_root: Path) -> list[Path]:
    """Finalized group folders (each holding all four files), in stitch order.

    A group that holds only *some* of the four files is reported and skipped --
    it usually means the group was never finalized (run the partition/source
    flow first so each week collapses to its four files).
    """
    groups: list[Path] = []
    for child in sorted(out_root.iterdir()):
        if not child.is_dir():
            continue
        present = [n for n in FINAL_NAMES.values() if (child / n).is_file()]
        if len(present) == len(FINAL_NAMES):
            groups.append(child)
        elif present:
            print(
                f"  ! {child.name}: only {len(present)}/{len(FINAL_NAMES)} finalized "
                "files; skipping (not finalized?).",
                file=sys.stderr,
            )
    groups.sort(key=lambda d: _group_sort_key(d.name))
    return groups


def _count_lines(path: Path) -> int:
    with open(path, "r", newline="", encoding="utf-8") as fh:
        return sum(1 for _ in fh)


def _stitch_row(order: int, group: Path, ffprobe: str | None) -> dict[str, object]:
    """One manifest row for a group's contribution to the stitched files."""
    m = _WEEK_RE.search(group.name.lower())
    row: dict[str, object] = {
        "order": order,
        "label": group.name,
        "week": m.group(1) if m else "",
        "gh_seconds": "",
        "trackcrop_seconds": "",
        # timestamps has no header (one row per frame); IMU CSV has a 1-row header.
        "timestamps_rows": _count_lines(group / FINAL_NAMES["timestamps"]),
        "imu_rows": max(0, _count_lines(group / FINAL_NAMES["imu"]) - 1),
        "source_dir": str(group),
    }
    if ffprobe is not None:
        row["gh_seconds"] = f"{_video_duration(ffprobe, group / FINAL_NAMES['gh']):.3f}"
        row["trackcrop_seconds"] = (
            f"{_video_duration(ffprobe, group / FINAL_NAMES['trackcrop']):.3f}"
        )
    return row


def _write_manifest(out_root: Path, rows: list[dict[str, object]]) -> Path:
    path = out_root / "manifest.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=STITCH_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote manifest: {path}")
    return path


def stitch_all(
    out_root: Path | str,
    keep_groups: bool = False,
    dry_run: bool = False,
) -> list[dict[str, object]]:
    """Stitch every finalized group under ``out_root`` into one file per kind.

    Concatenates the groups in ascending-by-week order, writes the four stitched
    files plus the order/label manifest into ``out_root``, and (unless
    ``keep_groups``) removes the per-group folders so only the flat result
    remains. Returns the manifest rows (also written on a real run).
    """
    out_root = Path(out_root).resolve()
    groups = discover_groups(out_root)
    if not groups:
        print(
            f"No finalized group folders (all {len(FINAL_NAMES)} files) under {out_root}.",
            file=sys.stderr,
        )
        return []

    print(f"Stitching {len(groups)} group(s) into {out_root} (ascending by week):")
    for i, g in enumerate(groups, 1):
        print(f"  {i:2d}. {g.name}")

    if dry_run:
        rows = [_stitch_row(i, g, None) for i, g in enumerate(groups, 1)]
        print("  (dry run: no files stitched)")
        return rows

    ffmpeg, ffprobe = ensure_ffmpeg()
    # Measure each segment before concatenating (the per-group files still exist).
    rows = [_stitch_row(i, g, ffprobe) for i, g in enumerate(groups, 1)]

    for key in ("gh", "trackcrop"):
        _concat_videos(
            ffmpeg, ffprobe,
            [g / FINAL_NAMES[key] for g in groups],
            out_root / FINAL_NAMES[key],
        )
    _concat_csv(
        [g / FINAL_NAMES["timestamps"] for g in groups],
        out_root / FINAL_NAMES["timestamps"],
        header_rows=0,
    )
    _concat_csv(
        [g / FINAL_NAMES["imu"] for g in groups],
        out_root / FINAL_NAMES["imu"],
        header_rows=1,
    )

    _write_manifest(out_root, rows)

    if not keep_groups:
        for g in groups:
            shutil.rmtree(g, ignore_errors=True)

    print(
        f"\nStitched {len(groups)} group(s) -> "
        + ", ".join(FINAL_NAMES.values())
        + f" in {out_root}."
    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stitch a collected mouse's per-week groups into one file of "
        "each kind (gh.avi, gh_trackcrop.avi, gh_timestamps.csv, harp_motion.csv), "
        "ordered ascending by week, recording the order/labels in manifest.csv."
    )
    parser.add_argument(
        "--path",
        type=Path,
        default=Path.cwd(),
        help="The collected mouse folder holding the per-week group subfolders "
        "(defaults to the current directory).",
    )
    parser.add_argument(
        "--keep-groups",
        action="store_true",
        help="Keep the per-week group folders instead of removing them after "
        "stitching.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the stitch order without writing any files.",
    )
    args = parser.parse_args()
    stitch_all(args.path, keep_groups=args.keep_groups, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
