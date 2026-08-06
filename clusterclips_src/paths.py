"""Locate pipeline inputs inside a collection root.

Expected layout (as produced by stitched.py):

    <root>/
        week8/  week9/  ...
            gh.avi
            gh_trackcrop.avi
            gh_timestamps.csv
            harp_motion.csv
        Combined_Results/
            combined_harp_motion_data.csv
            Results/test1/Cluster_detail_results.csv
"""

from __future__ import annotations

from pathlib import Path

CLUSTER_CSV = Path("Combined_Results") / "Results" / "test1" / "Cluster_detail_results.csv"
HARP_CSV = Path("Combined_Results") / "combined_harp_motion_data.csv"

SOURCE_FILES = {
    "full": "gh.avi",
    "trackcrop": "gh_trackcrop.avi",
    "blackfly": "bf.avi"
}


def cluster_csv(root: Path) -> Path:
    path = root / CLUSTER_CSV
    if not path.exists():
        raise FileNotFoundError(
            f"Cluster_detail_results.csv not found at {path}. Pass --cluster-csv to override."
        )
    return path


def harp_csv(root: Path) -> Path:
    path = root / HARP_CSV
    if not path.exists():
        raise FileNotFoundError(
            f"combined_harp_motion_data.csv not found at {path}. Pass --harp-csv to override."
        )
    return path


# def video_for(root: Path, folder: str, source: str) -> Path:
#     name = SOURCE_FILES[source]
#     path = root / folder / name
#     if not path.exists():
#         raise FileNotFoundError(f"No {name} for {folder} (looked in {path.parent})")
#     return path
# --- Changed by Hadent 8/6/26 to glob for base
def video_for(root: Path, folder: str, source: str) -> Path:
    name = SOURCE_FILES[source]
    base = Path(name).stem  # "camera" from "camera.mp4"

    matches = list((root / folder).glob(f"{base}*"))

    if not matches:
        raise FileNotFoundError(
            f"No file starting with '{base}' for {folder} "
            f"(looked in {root / folder})"
        )

    return matches[0]  # or choose however you want


def parse_int_list(spec: str | None) -> set[int] | None:
    """Parse "1,5,9" or "1-10" or "1-4,9,20-22" into a set of ints."""
    if not spec:
        return None
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part.lstrip("-"):
            lo, hi = part.split("-", 1)
            out.update(range(int(lo), int(hi) + 1))
        else:
            out.add(int(part))
    return out


def parse_str_list(spec: str | None) -> set[str] | None:
    if not spec:
        return None
    return {p.strip() for p in spec.split(",") if p.strip()}
