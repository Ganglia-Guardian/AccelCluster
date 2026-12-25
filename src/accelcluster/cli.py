"""Console entry points. One per stage so each can run as an orchestrated wheel task."""

from __future__ import annotations

import argparse
import json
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


def discover_main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="List the recordings and parts under a mouse folder (reads names only)")
    p.add_argument("--data-root", type=Path, required=True, help="mouse folder containing recordings")
    p.add_argument("--out", type=Path, required=True, help="output directory for this mouse")
    a = p.parse_args(argv)
    info = stages.run_discover(a.data_root, a.out)
    for q in info["parts"]:
        missing = [k for k in ("gh_trackcrop", "centroid") if q[k] in (None, "None")]
        print(f"{q['start']}  {q['arena']:<17} {q['part_id']}" + (f"  (no {', '.join(missing)})" if missing else ""))
    print(f"{len(info['parts'])} parts of {info['n_recordings']} recordings; {len(info['excluded_parts'])} duplicates")


def preprocess_main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Data quality per part: sample loss, board off the animal")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args(argv)
    info = stages.run_preprocess(a.out, jobs=a.jobs)
    for q in info["parts"]:
        for e in q["sensor_off"]:
            print(f"board off {e['start_s'] / 60:.1f}-{e['end_s'] / 60:.1f} of {q['seconds'] / 60:.1f} min "
                  f"({e['kind']}): {q['part_id']}")
    print(f"{len(info['parts'])} parts; board off {info['sensor_off_s'] / 60:.1f} min in total")


def windows_main(argv: list[str] | None = None) -> None:
    from .features import ProcessingOptions

    p = argparse.ArgumentParser(description="Clean, filter, featurise and histogram decoded parts")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--highpass", choices=["filtfilt", "legacy_manual", "manual"], default="filtfilt",
                   help="filtfilt: processData.m 2025; legacy_manual: 2026-03-28 (sign error); manual: fixed")
    p.add_argument("--medfilt", choices=["zeropad", "legacy_shrink", "none"], default="zeropad")
    p.add_argument("--arena", choices=["3d", "of_sb", "auto"], default="3d", help="legacy variant; auto = from name")
    p.add_argument("--connection", choices=["wireless", "wired"], default="wireless")
    p.add_argument("--feature-set", choices=["legacy", "world", "rhythm"], default="legacy")
    p.add_argument("--connection-map", type=Path,
                   help='JSON {"regex on recording name": "wired"|"wireless"}; unmatched use --connection')
    p.add_argument("--lateral-axis", type=int, default=None,
                   help="override the device axis nearest the body's lateral axis (world; default from axes.py)")
    p.add_argument("--world-bins", type=int, default=8)
    p.add_argument("--edges", type=Path, help="reuse bin edges from an edges.json (world)")
    p.add_argument("--decoded-from", type=Path, help="link decoded data from another output dir (feature variants)")
    p.add_argument("--exclude-from", type=Path, help="drop windows overlapping that dir's windows (hold-out)")
    p.add_argument("--rotation-map", type=Path,
                   help="JSON {part_id: 3x3 rotation} applied to raw acc/gyro first (scripts/mounting_rotations.py)")
    p.add_argument("--keep-sensor-off", action="store_true",
                   help="keep windows recorded while the board was off the animal (default: dropped)")
    a = p.parse_args(argv)
    if a.decoded_from is not None:
        a.out.mkdir(parents=True, exist_ok=True)
        for name in ("decoded", "decode.manifest.json"):
            link = a.out / name
            if not link.exists():
                link.symlink_to((a.decoded_from / name).resolve())
    from .axes import load_connection_map

    opt = ProcessingOptions(highpass=a.highpass, medfilt=a.medfilt, arena="3d" if a.arena == "auto" else a.arena,
                            connection=a.connection, feature_set=a.feature_set, lateral_axis=a.lateral_axis,
                            world_bins=a.world_bins)
    meta = stages.run_windows(a.out, opt, edges_file=a.edges, connection_map=load_connection_map(a.connection_map),
                              arena_auto=a.arena == "auto", exclude_from=a.exclude_from,
                              rotation_map=json.loads(a.rotation_map.read_text()) if a.rotation_map else None,
                              drop_sensor_off=not a.keep_sensor_off)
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
