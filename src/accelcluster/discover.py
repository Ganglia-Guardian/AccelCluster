"""Find recording parts under a mouse data root.

A *part* is any directory holding exactly one ``Harp-Motion*.bin``. Recordings that were
split (e.g. ``2hr_53min_1`` / ``1hr_7min_2``) are several parts of one *recording*
(the first path component under the root). Parts are ordered by the ISO time embedded
in the Harp file name, not by folder name.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

ISO_RE = re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}_\d{2}_\d{2})")


@dataclass(frozen=True)
class Part:
    part_id: str  # relative path with '/' -> '__', stable output key
    recording: str
    path: Path
    start: datetime
    harp_bin: Path
    gh_video: Path | None
    gh_trackcrop: Path | None
    gh_timestamps: Path | None
    centroid: Path | None

    def to_json(self) -> dict:
        d = asdict(self)
        return {k: (str(v) if isinstance(v, Path | datetime) else v) for k, v in d.items()}


def _one(folder: Path, pattern: str, exclude: str | None = None) -> Path | None:
    hits = sorted(p for p in folder.glob(pattern) if not p.name.startswith("._"))
    if exclude:
        hits = [p for p in hits if exclude not in p.name]
    if len(hits) > 1:
        raise ValueError(f"{folder}: expected at most one {pattern}, found {[h.name for h in hits]}")
    return hits[0] if hits else None


def _iso_time(name: str) -> datetime:
    m = ISO_RE.search(name)
    if not m:
        raise ValueError(f"no ISO timestamp in {name!r}")
    return datetime.strptime(m.group(1), "%Y-%m-%dT%H_%M_%S")


def discover(root: str | Path) -> list[Part]:
    root = Path(root)
    parts = []
    for harp in root.rglob("Harp-Motion*.bin"):
        if harp.name.startswith("._"):
            continue
        folder = harp.parent
        rel = folder.relative_to(root)
        if rel == Path("."):
            raise ValueError("data root must be the mouse folder containing recording folders")
        parts.append(
            Part(
                part_id="__".join(rel.parts),
                recording=rel.parts[0],
                path=folder,
                start=_iso_time(harp.name),
                harp_bin=harp,
                gh_video=_one(folder, "gh_20*.avi"),
                gh_trackcrop=_one(folder, "gh_trackcrop*.avi"),
                gh_timestamps=_one(folder, "gh_timestamps_20*.csv"),
                centroid=_one(folder, "mouse_centroid*.csv"),
            )
        )
    if not parts:
        raise FileNotFoundError(f"no Harp-Motion*.bin under {root}")
    return sorted(parts, key=lambda p: p.start)
