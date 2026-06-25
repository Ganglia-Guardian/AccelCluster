"""Collect the per-recording behavior/IMU files for a single MitoPark mouse.

For one mouse in the ``mitopark_042025`` cohort this walks weeks 8-24 plus the
two week-24 high-tier L-DOPA challenge folders, finds every real recording, and
copies four files out of each into a clean, flat, per-recording layout:

    Harp-Motion{datetime}.bin
    gh_trackcrop_{datetime}.avi
    gh_timestamps_{datetime}.csv
    gh_{datetime}.avi

Source layout (per mouse, e.g. ``Y:\\mitopark_042025\\042025_1mp``)::

    week8_062625/
        042025_1mp_3d_arenah_062725w8/          <- high-tier arena recording(s)
            <four files>                          (single recording: files direct)
            clutering output/                     (IGNORED)
        042025_1mp_open_arena_062625w8/          <- open field (IGNORED)
    ...
    L_DOPA_for_week24_101625_hightier_saline/
        ..._post_saline/  <four files>            (we take the POST subfolder)
        ..._pre_saline/                           (IGNORED)

Weeks occasionally hold several recordings, each in its own sub-folder
(``1 hr_1``, ``45min_2``, ...); every one is collected. Anything under a
``Combined_Results`` tree, a clustering-output folder, or a "- Copy"/multi-week
comparison folder is deliberately skipped.

Output layout::

    <out>/<mouse>/
        week8/<datetime>/<four files>
        ...
        week24/<datetime>/<four files>
        LDOPA_week24_hightier_saline/<datetime>/<four files>
        LDOPA_week24_hightier_ldopa/<datetime>/<four files>
        manifest.csv

This is step 1 of a 3-step analysis; the manifest keys every recording by its
embedded ``datetime`` so later steps can join back to provenance.
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

# Timestamp embedded in every recording filename, e.g. 2025-07-07T10_15_49.
_DT = r"(\d{4}-\d{2}-\d{2}T\d{2}_\d{2}_\d{2})"
_DT_FMT = "%Y-%m-%dT%H_%M_%S"

# The Harp logger and the camera system stamp filenames with their own clocks,
# which can differ by a second or two for the *same* recording (and even the
# gh_* files within one recording are sometimes split across two seconds). Files
# whose timestamps fall within this window are treated as one recording.
_GROUP_TOLERANCE_S = 5.0

# Exact filename matchers for the four files we export, keyed by output label.
# Harp-Motion is preferred as .bin but occasionally only exists as .csv.
# The .csv matcher intentionally rejects the "...metadata.csv" sidecar.
_WANTED = {
    "harp_motion_bin": re.compile(rf"^Harp-Motion{_DT}\.bin$"),
    "harp_motion_csv": re.compile(rf"^Harp-Motion{_DT}\.csv$"),
    "gh_trackcrop": re.compile(rf"^gh_trackcrop_{_DT}\.avi$"),
    "gh_timestamps": re.compile(rf"^gh_timestamps_{_DT}\.csv$"),
    "gh": re.compile(rf"^gh_{_DT}\.avi$"),
}

# A valid week folder is exactly "week<N>_<date>" (e.g. week8_062625). This
# excludes "week11_071425 - Copy", "week8-10-12-14-18Comp_video",
# "weeks8_10_12_14_24_clustering10hr", etc.
_WEEK_DIR = re.compile(r"^week(\d+)_\d+$")

# Arena recording-folder matchers, by --arena choice (matched case-insensitively
# against the folder name). "arena_?h/l/m" catches "arenaH"/"arena_h"/"arenah";
# "restric.?ed" tolerates the "restriced" misspelling seen in the wildtype data.
# Never matches "open_arena" for the tier letters (no h/l/m follows "arena" there).
_ARENA_MATCHERS = {
    "high": re.compile(r"arena_?h", re.IGNORECASE),        # mitopark high-tier
    "open": re.compile(r"open_?arena", re.IGNORECASE),
    "high_tier": re.compile(r"arena_?h", re.IGNORECASE),   # wildtype tiers
    "mid_tier": re.compile(r"arena_?m", re.IGNORECASE),
    "low_tier": re.compile(r"arena_?l", re.IGNORECASE),
    "restricted": re.compile(r"restric.?ed_?arena", re.IGNORECASE),
}

# Mitopark only: L-DOPA folders are ..._hightier_<cond> / ..._openarena_<cond>.
_LDOPA_TIER = {"high": "hightier", "open": "openarena"}

# Wildtype mouse folder: a "{date}_{id}" prefix, e.g. 011625_2 (date=6 digits,
# id=int). Excludes Video_Clip_Example, the .xlsx/.txt sidecars, etc.
_MOUSE_DIR = re.compile(r"^\d{6}_\d+")

# Any path component containing one of these markers is not a real recording
# directory (clustering artefacts, dupes, multi-week comparison bundles).
_EXCLUDE_MARKERS = (
    "combined_results",
    "clustering",
    "clutering",  # common misspelling seen in the data
    "cluster_output",
    "accprocesseddata",
    "videoanalysis",
    "results",
    "comp",
    " - copy",
    # Wildtype extras: analysis/visualization bundles, climbing paradigm, examples.
    "all_arenas",
    "climbing",
    "video_clip",
    "partition",
    "partion",  # misspelling seen in the data ("Partion-evaluation")
    "evaluation",
    "viz",
)

# Output labels and the wanted-key(s) that satisfy each, in preference order.
_OUTPUT_FILES = {
    "harp_motion": ("harp_motion_bin", "harp_motion_csv"),
    "gh_trackcrop": ("gh_trackcrop",),
    "gh_timestamps": ("gh_timestamps",),
    "gh": ("gh",),
}


@dataclass
class _FileHit:
    key: str  # one of _WANTED
    dt: str
    seconds: float
    path: Path


@dataclass
class Recording:
    datetime: str  # representative (camera) timestamp, used as the output id
    source_dir: Path
    present: dict[str, Path] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _is_excluded(rel: Path) -> bool:
    """True if any directory component of *rel* is a non-recording marker."""
    for part in rel.parts:
        low = part.lower()
        if any(marker in low for marker in _EXCLUDE_MARKERS):
            return True
    return False


def _scan_dir(rec_dir: Path) -> list[_FileHit]:
    """Return wanted-file hits directly inside *rec_dir*."""
    hits: list[_FileHit] = []
    for child in rec_dir.iterdir():
        if not child.is_file():
            continue
        for key, pattern in _WANTED.items():
            m = pattern.match(child.name)
            if m:
                dt = m.group(1)
                seconds = datetime.strptime(dt, _DT_FMT).timestamp()
                hits.append(_FileHit(key=key, dt=dt, seconds=seconds, path=child))
                break
    return hits


def _group_hits(hits: list[_FileHit]) -> list[list[_FileHit]]:
    """Single-linkage grouping along time: consecutive hits within tolerance
    form one recording. Distinct recordings in the same folder (minutes apart)
    stay separate; Harp/camera clock skew (a second or two) is absorbed."""
    groups: list[list[_FileHit]] = []
    last_sec: float | None = None
    for hit in sorted(hits, key=lambda h: h.seconds):
        if last_sec is not None and hit.seconds - last_sec <= _GROUP_TOLERANCE_S:
            groups[-1].append(hit)
        else:
            groups.append([hit])
        last_sec = hit.seconds
    return groups


def _build_recording(group: list[_FileHit], rec_dir: Path) -> Recording:
    by_key: dict[str, list[_FileHit]] = {}
    for hit in group:
        by_key.setdefault(hit.key, []).append(hit)

    # Representative timestamp = the camera (trackcrop > gh > timestamps) clock,
    # which is what downstream video/behavior steps key on.
    for cam_key in ("gh_trackcrop", "gh", "gh_timestamps"):
        if cam_key in by_key:
            rep_dt = by_key[cam_key][0].dt
            break
    else:
        rep_dt = min(group, key=lambda h: h.seconds).dt
    rep_sec = datetime.strptime(rep_dt, _DT_FMT).timestamp()

    def pick(key: str) -> Path | None:
        cands = by_key.get(key)
        if not cands:
            return None
        return min(cands, key=lambda h: abs(h.seconds - rep_sec)).path

    rec = Recording(datetime=rep_dt, source_dir=rec_dir)
    for label, keys in _OUTPUT_FILES.items():
        chosen: Path | None = None
        for k in keys:
            chosen = pick(k)
            if chosen is not None:
                if label == "harp_motion" and k == "harp_motion_csv":
                    rec.notes.append("harp_motion is .csv (no .bin present)")
                break
        if chosen is not None:
            rec.present[label] = chosen
        else:
            rec.missing.append(label)

    for key, cands in by_key.items():
        if len(cands) > 1:
            rec.notes.append(f"{len(cands)}x {key} in folder; took nearest to {rep_dt}")
    return rec


def find_recordings(search_root: Path) -> list[Recording]:
    """Find every real recording under *search_root*.

    A recording directory is one that directly holds one of the wanted files
    and is not inside a clustering/comparison folder. Within a directory, files
    are grouped by timestamp proximity so a single recording stays whole even
    when the Harp logger and camera disagree by a second or two.
    """
    candidate_dirs: set[Path] = set()
    for pattern in ("Harp-Motion*.bin", "Harp-Motion*.csv", "gh_trackcrop_*.avi", "gh_*.avi"):
        for f in search_root.rglob(pattern):
            rec_dir = f.parent
            try:
                rel = rec_dir.relative_to(search_root)
            except ValueError:
                continue
            if _is_excluded(rel):
                continue
            candidate_dirs.add(rec_dir)

    recordings: list[Recording] = []
    for rec_dir in sorted(candidate_dirs):
        hits = _scan_dir(rec_dir)
        for group in _group_hits(hits):
            rec = _build_recording(group, rec_dir)
            # Keep only groups that carry a real recording signal.
            if "harp_motion" in rec.present or "gh_trackcrop" in rec.present:
                recordings.append(rec)
    return recordings


def _week_search_roots(week_dir: Path, arena: str = "high") -> list[Path]:
    """The arena recording folder(s) of the chosen type inside a week directory."""
    matcher = _ARENA_MATCHERS[arena]
    return sorted(
        child
        for child in week_dir.iterdir()
        if child.is_dir() and matcher.search(child.name)
    )


def _ldopa_post_roots(ldopa_dir: Path) -> list[Path]:
    """The 'post' subfolder(s) inside an L-DOPA challenge directory."""
    return sorted(
        child
        for child in ldopa_dir.iterdir()
        if child.is_dir() and "post" in child.name.lower()
    )


def discover_sets(
    mouse_dir: Path, week_min: int, week_max: int, arena: str = "high"
) -> list[tuple[str, Path]]:
    """Return (output_set_name, search_root) pairs to collect from."""
    sets: list[tuple[str, Path]] = []
    tier = _LDOPA_TIER.get(arena)

    # Weeks 8-24: the chosen arena recording folder.
    week_children = []
    for child in mouse_dir.iterdir():
        if not child.is_dir():
            continue
        m = _WEEK_DIR.match(child.name)
        if not m:
            continue
        n = int(m.group(1))
        if week_min <= n <= week_max:
            week_children.append((n, child))

    for n, week_dir in sorted(week_children):
        roots = _week_search_roots(week_dir, arena)
        if not roots:
            print(f"  ! week{n}: no {arena}-arena folder under {week_dir.name}", file=sys.stderr)
            continue
        if len(roots) == 1:
            sets.append((f"week{n}", roots[0]))
        else:
            # Unusual, but keep them distinct rather than silently dropping.
            for root in roots:
                sets.append((f"week{n}__{root.name}", root))

    # Week-24 L-DOPA challenges (saline + ldopa) of the chosen arena, 'post' only.
    # Only the high/open arenas have L-DOPA folders (hightier/openarena).
    if tier:
        for condition in ("saline", "ldopa"):
            matches = sorted(mouse_dir.glob(f"L_DOPA_for_week24_*_{tier}_{condition}"))
            for ldopa_dir in matches:
                post_roots = _ldopa_post_roots(ldopa_dir)
                if not post_roots:
                    print(
                        f"  ! L-DOPA {condition}: no 'post' folder under {ldopa_dir.name}",
                        file=sys.stderr,
                    )
                    continue
                label = f"LDOPA_week24_{tier}_{condition}"
                if len(post_roots) == 1:
                    sets.append((label, post_roots[0]))
                else:
                    for root in post_roots:
                        sets.append((f"{label}__{root.name}", root))

    return sets


def discover_sets_wildtype(
    mouse_dirs: list[Path], arena: str
) -> list[tuple[str, Path]]:
    """Wildtype layout: one (mouse_id, arena_folder) set per mouse.

    Each ``{date}_{id}`` mouse folder holds one recording folder per arena type
    (high/mid/low tier, open, restricted). We pick the chosen arena's folder and
    let ``find_recordings`` discover the recording(s) inside it, exactly as for a
    mitopark week. Clustering/visualization/example folders are skipped.
    """
    matcher = _ARENA_MATCHERS[arena]
    sets: list[tuple[str, Path]] = []
    for mouse_dir in sorted(mouse_dirs):
        arena_folders = sorted(
            child
            for child in mouse_dir.iterdir()
            if child.is_dir()
            and matcher.search(child.name)
            and not _is_excluded(Path(child.name))
        )
        if not arena_folders:
            print(f"  ! {mouse_dir.name}: no {arena} arena folder", file=sys.stderr)
            continue
        if len(arena_folders) == 1:
            sets.append((mouse_dir.name, arena_folders[0]))
        else:
            # Rare; keep them distinct rather than silently dropping.
            for folder in arena_folders:
                sets.append((f"{mouse_dir.name}__{folder.name}", folder))
    return sets


def collect(
    sets: list[tuple[str, Path]],
    out_root: Path,
    dry_run: bool,
    overwrite: bool,
    convert_harp: bool = False,
    keep_bin: bool = False,
) -> list[dict[str, str]]:
    manifest: list[dict[str, str]] = []
    if not sets:
        print("No matching arena folders / recordings found.", file=sys.stderr)
        return manifest

    convert_bin_to_csv = None
    if convert_harp:
        # Lazy import so plain collection works without harp-python installed.
        _src = Path(__file__).resolve().parent / "src"
        if str(_src) not in sys.path:
            sys.path.insert(0, str(_src))
        from harpConvert import convert_bin_to_csv  # noqa: E402

    total_files = 0
    total_converted = 0
    for set_name, search_root in sets:
        recordings = find_recordings(search_root)
        print(f"[{set_name}] {len(recordings)} recording(s) in {search_root.name}")
        if not recordings:
            print(f"  ! no recordings found under {search_root}", file=sys.stderr)

        for rec in recordings:
            dest_dir = out_root / set_name / rec.datetime
            note_parts: list[str] = []
            if rec.missing:
                note_parts.append("missing=" + "|".join(rec.missing))
            note_parts.extend(rec.notes)
            note = "; ".join(note_parts)
            if note:
                print(f"  ! {rec.datetime}: {note} (in {rec.source_dir})", file=sys.stderr)

            print(f"  - {rec.datetime}: {len(rec.present)}/4 files -> {dest_dir}")
            if not dry_run:
                dest_dir.mkdir(parents=True, exist_ok=True)
            for label, src in rec.present.items():
                dest = dest_dir / src.name
                if dest.exists() and not overwrite:
                    pass
                elif not dry_run:
                    shutil.copy2(src, dest)
                total_files += 1

            # Step 2: convert the copied Harp .bin to CSV, then drop the .bin so
            # only the data CSV remains. The .csv fallback case has nothing to do.
            if convert_harp and not dry_run and "harp_motion" in rec.present:
                harp_dest = dest_dir / rec.present["harp_motion"].name
                if harp_dest.suffix.lower() == ".bin" and harp_dest.exists():
                    csv_out = harp_dest.with_suffix(".csv")
                    if csv_out.exists() and not overwrite and not harp_dest.exists():
                        pass
                    else:
                        convert_bin_to_csv(harp_dest, csv_out, delete_bin=not keep_bin)
                        total_converted += 1
                        note_parts.append("harp->csv" + ("" if keep_bin else " (bin removed)"))
                        note = "; ".join(note_parts)
                        print(f"    converted {harp_dest.name} -> {csv_out.name}")

            manifest.append(
                {
                    "set": set_name,
                    "datetime": rec.datetime,
                    "source_dir": str(rec.source_dir),
                    "dest_dir": str(dest_dir),
                    "files_present": str(len(rec.present)),
                    "note": note,
                }
            )

    verb = "Would copy" if dry_run else "Copied"
    print(f"\n{verb} {total_files} file(s) across {len(manifest)} recording(s).")
    if convert_harp and not dry_run:
        print(f"Converted {total_converted} Harp .bin -> .csv.")
    return manifest


def _materialize_imu_csv(harp_src: Path, dest_dir: Path, convert_fn, keep_bin: bool) -> Path:
    """Place the recording's IMU CSV in ``dest_dir`` from its NAS source.

    A ``.bin`` is transferred whole then converted (the combined stream must be
    fully demuxed before any timestamp is known); a ``.csv`` Harp log is copied
    as-is. Returns the local CSV path.
    """
    if harp_src.suffix.lower() == ".bin":
        bin_local = dest_dir / harp_src.name
        shutil.copy2(harp_src, bin_local)
        csv_local = bin_local.with_suffix(".csv")
        convert_fn(bin_local, csv_local, delete_bin=not keep_bin)
        return csv_local
    csv_local = dest_dir / harp_src.name
    shutil.copy2(harp_src, csv_local)
    return csv_local


# The four labels a recording must carry to be cut directly from source.
_SOURCE_REQUIRED = ("gh", "gh_trackcrop", "gh_timestamps", "harp_motion")


def collect_from_source(
    sets: list[tuple[str, Path]],
    out_root: Path,
    dry_run: bool,
    overwrite: bool,
    partition_hours: float,
    keep_intermediate: bool = False,
    keep_bin: bool = False,
) -> list[dict[str, str]]:
    """Pull a partitioned slice of each recording straight from the NAS.

    The Harp ``.bin`` and the camera-timestamp ``.csv`` are transferred whole,
    the ``.bin`` is converted to the IMU CSV, and only the leading seconds of
    each video are copied across (ffmpeg reads just that much of the source). The
    ``partition_hours`` budget is split evenly across non-empty sets and consumed
    front-to-back within each set, so recordings past the budget are never
    touched. Each set is then collapsed to the four standard files, exactly as
    the copy-data + partition flow would produce.
    """
    # Lazy imports so plain --copy-data collection works without these installed.
    # partition pulls no heavy deps; harp-python (via harpConvert) and ffmpeg are
    # only needed for a real run, so a dry-run plan works without them.
    _src = Path(__file__).resolve().parent / "src"
    if str(_src) not in sys.path:
        sys.path.insert(0, str(_src))
    from partition import (  # noqa: E402
        FINAL_NAMES,
        _cut_recording,
        _finalize_group,
        ensure_ffmpeg,
        seconds_per_group,
    )

    # Discover each set's recordings up front so the budget divides over the
    # sets that actually yield data (matching partition()'s group count).
    set_recs: list[tuple[str, Path, list[Recording]]] = []
    for set_name, search_root in sets:
        recordings = find_recordings(search_root)
        print(f"[{set_name}] {len(recordings)} recording(s) in {search_root.name}")
        if not recordings:
            print(f"  ! no recordings found under {search_root}", file=sys.stderr)
            continue
        set_recs.append((set_name, search_root, sorted(recordings, key=lambda r: r.datetime)))

    manifest: list[dict[str, str]] = []
    if not set_recs:
        print("No matching arena folders / recordings found.", file=sys.stderr)
        return manifest

    per_group = seconds_per_group(partition_hours, len(set_recs))
    print(
        f"\nSource mode: {partition_hours} h split across {len(set_recs)} group(s) "
        f"= {per_group / 60:.1f} min each (front-loaded within a group)."
        f"{'  (dry run)' if dry_run else ''}"
    )

    ffmpeg = ffprobe = convert_bin_to_csv = None
    if not dry_run:
        from harpConvert import convert_bin_to_csv  # noqa: E402
        ffmpeg, ffprobe = ensure_ffmpeg()

    for set_name, search_root, recordings in set_recs:
        group_dir = out_root / set_name
        if (
            not overwrite
            and not dry_run
            and all((group_dir / name).exists() for name in FINAL_NAMES.values())
        ):
            print(f"[{set_name}] already finalized; skipping (use --overwrite to rebuild).")
            continue

        print(f"[{set_name}] -> {group_dir}")
        remaining = per_group
        for rec in recordings:
            dest_dir = group_dir / rec.datetime
            note_parts: list[str] = []
            if rec.missing:
                note_parts.append("missing=" + "|".join(rec.missing))
            note_parts.extend(rec.notes)

            if remaining <= 0:
                print(f"  - {rec.datetime}: skipped (group budget spent)")
                note_parts.append("skipped: group budget spent")
                manifest.append(_source_manifest_row(set_name, rec, "", note_parts))
                continue

            absent = [k for k in _SOURCE_REQUIRED if k not in rec.present]
            if absent:
                print(
                    f"  ! {rec.datetime}: missing {'|'.join(absent)}; skipped "
                    f"(in {rec.source_dir})",
                    file=sys.stderr,
                )
                note_parts.append("skipped: missing " + "|".join(absent))
                manifest.append(_source_manifest_row(set_name, rec, "", note_parts))
                continue

            req_min = remaining / 60
            print(f"  - {rec.datetime}: pull <= {req_min:.1f} min -> {dest_dir}")
            if dry_run:
                manifest.append(
                    _source_manifest_row(set_name, rec, str(dest_dir), note_parts)
                )
                # Assume the recording can satisfy the whole remaining budget; a
                # short recording would leave more for the next, so this is the
                # conservative (fewest-recordings) preview.
                remaining = 0
                continue

            try:
                dest_dir.mkdir(parents=True, exist_ok=True)
                imu_csv = _materialize_imu_csv(
                    rec.present["harp_motion"], dest_dir, convert_bin_to_csv, keep_bin
                )
                ts_local = dest_dir / rec.present["gh_timestamps"].name
                shutil.copy2(rec.present["gh_timestamps"], ts_local)

                consumed = _cut_recording(
                    ffmpeg,
                    ffprobe,
                    rec.present["gh"],             # video, read from the NAS
                    rec.present["gh_trackcrop"],   # trackcrop video, from the NAS
                    ts_local,                      # full timestamps CSV, local
                    imu_csv,                       # converted IMU CSV, local
                    dest_dir / "partitions",
                    remaining,
                )
            except Exception as exc:  # keep one bad recording from sinking the set
                print(f"  ! {rec.datetime}: failed: {exc}", file=sys.stderr)
                note_parts.append(f"failed: {exc}")
                manifest.append(_source_manifest_row(set_name, rec, str(dest_dir), note_parts))
                continue

            note_parts.append(f"consumed={consumed:.0f}s")
            remaining -= consumed
            manifest.append(_source_manifest_row(set_name, rec, str(dest_dir), note_parts))

        if not dry_run:
            try:
                _finalize_group(ffmpeg, ffprobe, group_dir, keep_intermediate=keep_intermediate)
            except Exception as exc:  # keep one bad group from aborting the rest
                print(f"  ! {set_name}: finalize failed: {exc}", file=sys.stderr)

    verb = "Would pull" if dry_run else "Pulled"
    if dry_run:
        materialized = sum(1 for m in manifest if m["dest_dir"] and "skipped" not in m["note"])
    else:
        materialized = sum(1 for m in manifest if "consumed=" in m["note"])
    print(f"\n{verb} {materialized} recording slice(s) across {len(set_recs)} group(s).")
    return manifest


def _source_manifest_row(
    set_name: str, rec: Recording, dest_dir: str, note_parts: list[str]
) -> dict[str, str]:
    return {
        "set": set_name,
        "datetime": rec.datetime,
        "source_dir": str(rec.source_dir),
        "dest_dir": dest_dir,
        "files_present": str(len(rec.present)),
        "note": "; ".join(note_parts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect per-recording behavior/IMU files for a mitopark or "
        "wildtype mouse. By default a partitioned slice is pulled straight from "
        "the NAS (videos are read only up to the budget, never copied whole); use "
        "--copy-data for the old copy-everything-then-process flow."
    )
    parser.add_argument(
        "--mouse",
        default=None,
        help="Mouse ID folder name, e.g. 042025_1mp (mitopark) or 011625_2 "
        "(wildtype). Required for mitopark; optional with --wildtype (omit to "
        "process every {date}_{id} mouse in the cohort).",
    )
    parser.add_argument(
        "--cohort-root",
        type=Path,
        default=Path(r"Y:\3darena_behavior\mitopark_042025"),
        help="Root of the cohort (default: Y:\\3darena_behavior\\mitopark_042025). "
        "For wildtype, point this at e.g. Y:\\3darena_behavior\\wildtype_062425.",
    )
    parser.add_argument(
        "--wildtype",
        action="store_true",
        help="Use the wildtype cohort layout: iterate {date}_{id} mouse folders and "
        "pull the --arena recording from each. Ignores Video_Clip_Example and other "
        "non-mouse folders.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("./collected"),
        help="Parent output directory (a per-mouse/cohort subfolder is created inside).",
    )
    parser.add_argument("--week-min", type=int, default=8, help="Mitopark only.")
    parser.add_argument("--week-max", type=int, default=24, help="Mitopark only.")
    parser.add_argument(
        "--arena",
        choices=("high", "open", "high_tier", "mid_tier", "low_tier", "restricted"),
        default=None,
        help="Which arena recording to pull. Mitopark: 'high' (default) or 'open'. "
        "Wildtype: 'high_tier' (default), 'mid_tier', 'low_tier', 'open', "
        "'restricted'.",
    )
    parser.add_argument(
        "--copy-data",
        action="store_true",
        help="Opt in to the old flow: copy every file whole, then optionally "
        "--convert-harp and --partition the local copies. Without this flag the "
        "default is source mode: transfer the Harp .bin and timestamps .csv whole, "
        "convert the .bin, and pull only the budgeted leading seconds of each video "
        "directly from the NAS.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report the plan without copying any files.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-copy files that already exist in the output. In source mode, "
        "rebuild a group whose 4 final files already exist.",
    )
    parser.add_argument(
        "--convert-harp",
        action="store_true",
        help="--copy-data only: convert each Harp-Motion*.bin to CSV (harp-python) "
        "and delete the .bin so only the data CSV remains. (Source mode always "
        "converts.)",
    )
    parser.add_argument(
        "--keep-bin",
        action="store_true",
        help="Keep the source .bin alongside the converted CSV (both flows).",
    )
    parser.add_argument(
        "--partition",
        action="store_true",
        help="--copy-data only: after copying/converting, trim each group to a "
        "slice of data (see --partition-hours). Source mode always partitions.",
    )
    parser.add_argument(
        "--partition-hours",
        type=float,
        default=9.5,
        help="Total hours of data to keep, split evenly across groups (default: "
        "9.5). The budget for source mode, and for --copy-data --partition.",
    )
    parser.add_argument(
        "--keep-intermediate",
        action="store_true",
        help="Keep recording subfolders and unpartitioned originals instead of "
        "collapsing each group to the 4 final files (both flows).",
    )
    parser.add_argument(
        "--stitch",
        action="store_true",
        help="After collecting, concatenate the per-week groups into one file of "
        "each kind (gh.avi, gh_trackcrop.avi, gh_timestamps.csv, harp_motion.csv) "
        "ordered ascending by week, leaving <out> as just the 4 stitched files plus "
        "a manifest of the stitch order/labels. Needs finalized groups: source mode "
        "(default) or --copy-data --partition.",
    )
    parser.add_argument(
        "--keep-groups",
        action="store_true",
        help="With --stitch, keep the per-week group folders instead of removing "
        "them after stitching.",
    )
    args = parser.parse_args()

    cohort_root = args.cohort_root.resolve()
    arena = args.arena or ("high_tier" if args.wildtype else "high")

    if args.wildtype:
        if args.mouse:
            mouse_dirs = [(cohort_root / args.mouse).resolve()]
            if not mouse_dirs[0].is_dir():
                raise FileNotFoundError(f"Mouse directory not found: {mouse_dirs[0]}")
            out_name, source_desc = args.mouse, mouse_dirs[0]
        else:
            mouse_dirs = [
                child
                for child in sorted(cohort_root.iterdir())
                if child.is_dir()
                and _MOUSE_DIR.match(child.name)
                and not _is_excluded(Path(child.name))
            ]
            out_name, source_desc = cohort_root.name, cohort_root
        sets = discover_sets_wildtype(mouse_dirs, arena)
    else:
        if not args.mouse:
            parser.error("--mouse is required unless --wildtype is set")
        mouse_dir = (cohort_root / args.mouse).resolve()
        if not mouse_dir.is_dir():
            raise FileNotFoundError(f"Mouse directory not found: {mouse_dir}")
        sets = discover_sets(mouse_dir, args.week_min, args.week_max, arena)
        out_name, source_desc = args.mouse, mouse_dir

    out_root = (args.out / out_name).resolve()
    flow = "copy-data" if args.copy_data else f"source ({args.partition_hours} h)"
    print(f"Source: {source_desc}")
    print(f"Mode  : {'wildtype' if args.wildtype else 'mitopark'}  |  arena: {arena}  |  flow: {flow}")
    print(f"Output: {out_root}{'  (dry run)' if args.dry_run else ''}")
    print(
        "Note: each arena type reuses the same group output names; use a separate "
        "--out per arena to avoid mixing.",
        file=sys.stderr,
    )
    print()

    if args.copy_data:
        manifest = collect(
            sets=sets,
            out_root=out_root,
            dry_run=args.dry_run,
            overwrite=args.overwrite,
            convert_harp=args.convert_harp,
            keep_bin=args.keep_bin,
        )
    else:
        if args.convert_harp or args.partition:
            print(
                "Note: source mode always converts Harp and partitions; "
                "--convert-harp/--partition are redundant here.",
                file=sys.stderr,
            )
        manifest = collect_from_source(
            sets=sets,
            out_root=out_root,
            dry_run=args.dry_run,
            overwrite=args.overwrite,
            partition_hours=args.partition_hours,
            keep_intermediate=args.keep_intermediate,
            keep_bin=args.keep_bin,
        )

    if manifest and not args.dry_run:
        out_root.mkdir(parents=True, exist_ok=True)
        manifest_path = out_root / "manifest.csv"
        with manifest_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=["set", "datetime", "source_dir", "dest_dir", "files_present", "note"],
            )
            writer.writeheader()
            writer.writerows(manifest)
        print(f"Wrote manifest: {manifest_path}")

    # The copy-data flow leaves whole files on disk; partition them as a second
    # step. Source mode has already produced the partitioned 4-file groups.
    if args.copy_data and args.partition and not args.dry_run:
        if not args.convert_harp:
            print(
                "Note: partitioning needs the converted Harp CSV; "
                "re-run with --convert-harp if recordings still hold .bin files.",
                file=sys.stderr,
            )
        _src = Path(__file__).resolve().parent / "src"
        if str(_src) not in sys.path:
            sys.path.insert(0, str(_src))
        from partition import partition  # noqa: E402

        print(f"\nPartitioning {out_root} to {args.partition_hours} h ...")
        partition(out_root, args.partition_hours, keep_intermediate=args.keep_intermediate)

    # Final step: collapse the per-week groups into one stitched file of each kind
    # (ascending by week), leaving <out> as the 4 stitched files plus the manifest.
    if args.stitch and not args.dry_run:
        if args.keep_intermediate:
            print(
                "Note: --stitch needs finalized 4-file groups; --keep-intermediate "
                "leaves recording subfolders, so some groups may be skipped.",
                file=sys.stderr,
            )
        _src = Path(__file__).resolve().parent / "src"
        if str(_src) not in sys.path:
            sys.path.insert(0, str(_src))
        from stitch import stitch_all  # noqa: E402

        print(f"\nStitching groups in {out_root} into one file per kind ...")
        stitch_all(out_root, keep_groups=args.keep_groups)


if __name__ == "__main__":
    main()
