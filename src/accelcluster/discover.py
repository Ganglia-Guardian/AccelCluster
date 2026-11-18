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


MATCH_S = 5.0  # companion files of one acquisition are named within a second or two of its Harp log


def _one(folder: Path, pattern: str, exclude: str | None = None, harp_time: datetime | None = None,
         shared: bool = False) -> Path | None:
    """The file matching ``pattern`` that belongs to the Harp log started at ``harp_time``.

    One candidate in a folder with one Harp log: that file. Otherwise the candidate whose ISO time is within
    ``MATCH_S`` of ``harp_time``; with ``shared`` (several Harp logs in the folder) a log with no candidate that close
    gets None rather than another acquisition's file.
    """
    hits = sorted(p for p in folder.glob(pattern) if not p.name.startswith("._"))
    if exclude:
        hits = [p for p in hits if exclude not in p.name]
    if not hits:
        return None
    if len(hits) == 1 and not shared:
        return hits[0]
    near = [p for p in hits if harp_time is not None and ISO_RE.search(p.name)
            and abs((_iso_time(p.name) - harp_time).total_seconds()) <= MATCH_S]
    if len(near) == 1:
        return near[0]
    if not near and shared:
        return None
    raise ValueError(f"{folder}: can't tell which {pattern} belongs to the Harp log of {harp_time}: "
                     f"{[h.name for h in hits]}")


def _iso_time(name: str) -> datetime:
    m = ISO_RE.search(name)
    if not m:
        raise ValueError(f"no ISO timestamp in {name!r}")
    return datetime.strptime(m.group(1), "%Y-%m-%dT%H_%M_%S")


ANALYSIS_DIR_RE = re.compile(r"cluster_output|clustering|compare|comp_video|copy|temp|results|stitch", re.I)
PART_TOKENS_RE = re.compile(r"\d+|hours?|hrs?|h|minutes?|mins?|m|seconds?|secs?|s|part|[\s_\-.]", re.I)
NOTE_RE = re.compile(r"\([^)]*\)")  # e.g. "3 (26 mins then stop by error)"


def is_part_folder(name: str) -> bool:
    """A folder that only splits a recording: an index or a duration, in any of the lab's spellings (``2``, ``hr2``,
    ``52min_1``, ``2hr 15mins``, ``1hour58mins``, ``24.46 min``, ``3 (26 mins then stop by error)``)."""
    bare = NOTE_RE.sub("", name)
    return bool(re.search(r"\d", bare)) and PART_TOKENS_RE.sub("", bare) == ""


def recording_of(rel_folder: Path) -> str:
    """The recording a Harp log belongs to: the deepest folder on its path that names an arena (every recording folder
    does: ``…_3d_arena_h_…``, ``…_open_arena_…``, ``large_open_field…``; folders below it like ``52min_1``,
    ``Day2_052125`` or a mouse-named folder, and week folders above it, are skipped). If no folder names an arena: the
    Harp log's folder, stepping up past part folders (``is_part_folder``)."""
    from .dataset import arena_of  # local import: dataset doesn't import discover, but keep the module light

    parts = list(rel_folder.parts)
    for name in reversed(parts):
        if arena_of(name) != name:
            return name
    while len(parts) > 1 and is_part_folder(parts[-1]):
        parts.pop()
    return parts[-1]


def _dedupe(harps: list[Path], root: Path, excluded: list[dict] | None) -> list[Path]:
    """One path per Harp log (same file name and size = the same log copied elsewhere, e.g. into an analysis
    folder): prefer a path outside analysis folders, then the shallowest, then the first alphabetically."""
    groups: dict[tuple[str, int], list[Path]] = {}
    for h in harps:
        groups.setdefault((h.name, h.stat().st_size), []).append(h)
    keep = []
    for paths in groups.values():
        ranked = sorted(paths, key=lambda p: (bool(ANALYSIS_DIR_RE.search(str(p.relative_to(root).parent))),
                                              len(p.relative_to(root).parts), str(p)))
        keep.append(ranked[0])
        if excluded is not None:
            excluded += [{"harp_bin": str(p), "reason": f"duplicate of {ranked[0]}"} for p in ranked[1:]]
    return keep


def discover(root: str | Path, excluded: list[dict] | None = None, harps: list[Path] | None = None) -> list[Part]:
    """Parts under a mouse folder. A folder holding several Harp logs (two acquisitions saved together) gives one
    part per log, its ``part_id`` suffixed with the log's ISO time; companion files are matched by that time.
    Copies of a Harp log elsewhere under the root are skipped (``_dedupe``; appended to ``excluded`` if given). The
    recording is the Harp log's folder, or the nearest ancestor that isn't a part folder (``recording_of``), so
    ``week16_052726/030926_f6mp_3d_arena_h_052926wk16/52min_1`` and ``Session 1/022825_22_restricted_arena_3_12_25/1``
    both resolve to the recording folder.
    ``harps``: known Harp log paths (e.g. from the NAS inventory) instead of walking ``root``; only those under ``root``
    are used. Walking a NAS mouse folder can take many minutes when it also holds analysis output (frame exports)."""
    root = Path(root)
    parts = []
    if harps is not None:
        found = [Path(h) for h in harps if root in Path(h).parents]
    else:
        found = list(root.rglob("Harp-Motion*.bin"))
    harps = _dedupe([h for h in found if not h.name.startswith("._")], root, excluded)
    per_folder: dict[Path, int] = {}
    for h in harps:
        per_folder[h.parent] = per_folder.get(h.parent, 0) + 1
    for harp in harps:
        folder = harp.parent
        rel = folder.relative_to(root)
        if rel == Path("."):
            raise ValueError("data root must be the mouse folder containing recording folders")
        start = _iso_time(harp.name)
        shared = per_folder[folder] > 1
        pid = "__".join(rel.parts) + (f"__{start:%Y-%m-%dT%H_%M_%S}" if shared else "")
        parts.append(
            Part(
                part_id=pid,
                recording=recording_of(rel),
                path=folder,
                start=start,
                harp_bin=harp,
                gh_video=_one(folder, "gh_20*.avi", harp_time=start, shared=shared),
                gh_trackcrop=_one(folder, "gh_trackcrop*.avi", harp_time=start, shared=shared),
                gh_timestamps=_one(folder, "gh_timestamps_20*.csv", harp_time=start, shared=shared),
                centroid=_one(folder, "mouse_centroid*.csv", harp_time=start, shared=shared),
            )
        )
    if not parts:
        raise FileNotFoundError(f"no Harp-Motion*.bin under {root}")
    return sorted(parts, key=lambda p: p.start)
