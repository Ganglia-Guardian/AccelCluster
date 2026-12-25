"""Stage 6 (SPEC): cluster results tables for downstream use, with the two-level output (fine states + groups).

    ac-results --out <dataset or cohort dir> --model <model.pkl> --name <run> [--levels <levels.pkl> --kinematic 14
               --transition 4]
    ac-results --out <dir> --labels <window labels .npy> --name <run> ...

Writes ``<out>/results/<name>/``:
- ``cluster_detail_results.csv``: one row per 0.3 s window. The first three columns are the MATLAB pipeline's
  (VPAPPAxes.m: ``ClusterIdx``, ``Timestamp``, ``Folder_Name``), so existing readers keep working. ``Timestamp`` is
  the Harp time of the window's first sample on the real per-part clock (MATLAB/stitched.py used a synthetic clock
  after the first folder, DEV-008); ``Folder_Name`` is the part id. Then: part_id, recording, mouse, arena, window,
  t_start, t_end, frame_start, frame_end (video frames via camera pulses), time_in_session_min (from the start of the
  recording; session drift, LABNOTES), centroid_speed (cleaned track), kinematic_group, transition_group.
- ``cluster_library.csv``: per fine state: windows, share, median centroid speed, median bout length, the
  kinematic/transition group most of its windows belong to and that share (purity).
- ``qc_report.json``: per part: motion samples, kept and dropped windows (data loss), camera pulses vs labelled
  frames; parts excluded at decode.

Groups come from a levels file written by ``ac-level-stability`` / ``ac-groups`` for the model whose states define
them (``labels`` per window + ``graphs[name][n]`` = group of each state); ``--kinematic`` / ``--transition`` choose n.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import CohortDataset, Dataset, arena_of, open_dataset, session_time
from .features import WIN

COLUMNS = ["ClusterIdx", "Timestamp", "Folder_Name", "part_id", "recording", "mouse", "arena", "window", "t_start",
           "t_end", "frame_start", "frame_end", "time_in_session_min", "centroid_speed", "kinematic_group",
           "transition_group"]


def group_labels(levels: dict, graph: str, n: int, n_windows: int) -> np.ndarray:
    """Group (1..n) of every window from a levels dict: ``labels`` (state per window) and ``graphs[graph][n]``."""
    if len(levels["labels"]) != n_windows:
        raise ValueError(f"levels file labels {len(levels['labels'])} windows, the dataset has {n_windows}")
    parts = levels["graphs"][graph]
    if n not in parts:
        raise ValueError(f"no {graph} level with {n} groups; available: {sorted(parts)}")
    lab = np.asarray(levels["labels"])
    out = np.zeros(len(lab), dtype=np.int64)
    ok = lab > 0
    out[ok] = np.asarray(parts[n])[lab[ok] - 1] + 1
    return out


def state_groups(levels: dict, graph: str, n: int, states: np.ndarray, K: int) -> np.ndarray:
    """Group (1..n) of every window from its model state: for labels by the model the levels were made from, on any
    data (e.g. a frozen model on new animals)."""
    parts = levels["graphs"][graph]
    if n not in parts:
        raise ValueError(f"no {graph} level with {n} groups; available: {sorted(parts)}")
    g = np.asarray(parts[n])
    if len(g) != K:
        raise ValueError(f"the levels file groups {len(g)} states, the model has {K}")
    return np.where(states > 0, g[np.maximum(states, 1) - 1] + 1, 0)


def detail_table(ds: Dataset, fine: np.ndarray, kin: np.ndarray | None, trans: np.ndarray | None) -> pd.DataFrame:
    w = ds.windows
    mouse = w["mouse"].to_numpy() if "mouse" in w else np.array([ds.mouse_of(p) for p in w["part_id"]])
    df = pd.DataFrame({
        "ClusterIdx": fine, "Timestamp": w["t_start"].to_numpy(), "Folder_Name": w["part_id"].to_numpy(),
        "part_id": w["part_id"].to_numpy(), "recording": w["recording"].to_numpy(), "mouse": mouse,
        "arena": [arena_of(r) for r in w["recording"]], "window": w["window"].to_numpy(),
        "t_start": w["t_start"].to_numpy(), "t_end": w["t_end"].to_numpy(),
        "frame_start": w["frame_start"].to_numpy(), "frame_end": w["frame_end"].to_numpy(),
        "time_in_session_min": session_time(ds) / 60.0, "centroid_speed": w["centroid_speed"].to_numpy(),
        "kinematic_group": kin if kin is not None else 0, "transition_group": trans if trans is not None else 0})
    return df[COLUMNS]


def library_table(df: pd.DataFrame) -> pd.DataFrame:
    run = (df["ClusterIdx"] != df["ClusterIdx"].shift()) | (df["part_id"] != df["part_id"].shift())
    bout_id = run.cumsum()
    bouts = df.groupby(bout_id).agg(state=("ClusterIdx", "first"), n=("ClusterIdx", "size"))
    rows = []
    for s in sorted(df["ClusterIdx"].unique()):
        d = df[df["ClusterIdx"] == s]
        row = {"state": int(s), "windows": len(d), "share": len(d) / len(df),
               "median_centroid_speed": float(d["centroid_speed"].median()),
               "median_bout_s": float(bouts.loc[bouts.state == s, "n"].median() * WIN / 200.0)}
        for g in ("kinematic_group", "transition_group"):
            if (d[g] > 0).any():
                vc = d[g].value_counts(normalize=True)
                row[g], row[g + "_purity"] = int(vc.index[0]), float(vc.iloc[0])
        rows.append(row)
    return pd.DataFrame(rows)


def qc_report(ds: Dataset, df: pd.DataFrame) -> dict:
    members = ds.members if isinstance(ds, CohortDataset) else [ds]
    out: dict = {"windows": int(len(df)), "parts": [], "excluded_parts": []}
    for m in members:
        dec = json.loads((m.out / "decode.manifest.json").read_text())
        out["excluded_parts"] += [{"part_id": e.get("part_id", e.get("harp_bin")), "reason": e["reason"]}
                                  for e in dec.get("excluded_parts", [])]
        wm = json.loads((m.out / "windows.manifest.json").read_text())
        off = wm.get("sensor_off_windows", {})
        prefix = f"{m.out.name}/" if isinstance(ds, CohortDataset) and ds.prefixed else ""
        for p in dec["parts"]:
            n_kept = int((df["part_id"] == prefix + p["part_id"]).sum())
            n_off = int(off.get(p["part_id"], 0))
            n_motion = p.get("n_motion")
            possible = n_motion // WIN if n_motion else None
            out["parts"].append({"part_id": prefix + p["part_id"], "motion_samples": n_motion, "windows_kept": n_kept,
                                 "windows_dropped": None if possible is None else max(possible - n_kept - n_off, 0),
                                 "windows_board_off": n_off,
                                 "camera_pulses": p.get("n_cam_pulses")})
    return out


def write_results(out: Path, name: str, *, model: Path | None = None, labels: Path | None = None,
                  levels: Path | None = None, kinematic: int | None = None, transition: int | None = None) -> Path:
    """The stage as a function; exactly one of ``model`` / ``labels``. Returns the results directory."""
    ds = open_dataset(out)
    lev = pickle.loads(levels.read_bytes()) if levels else None
    want = {"kinematic": kinematic, "transition": transition}
    groups: dict[str, np.ndarray | None] = {"kinematic": None, "transition": None}
    if model:
        m = pickle.loads(model.read_bytes())
        fine = np.asarray(m.window_labels(ds))
        for g, n in want.items():
            if lev and n:
                groups[g] = state_groups(lev, g, n, fine, int(m.info["K"]))
    elif labels:
        fine = np.load(labels)
        for g, n in want.items():
            if lev and n:
                groups[g] = group_labels(lev, g, n, len(fine))
    else:
        raise ValueError("give a model or labels")
    if len(fine) != len(ds.windows):
        raise SystemExit(f"{len(fine)} labels for {len(ds.windows)} windows")
    df = detail_table(ds, fine, groups["kinematic"], groups["transition"])
    d = out / "results" / name
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / "cluster_detail_results.csv", index=False)
    library_table(df).to_csv(d / "cluster_library.csv", index=False)
    meta = {"source": str(model or labels), "levels": str(levels) if levels else None,
            "kinematic_groups": kinematic, "transition_groups": transition, **qc_report(ds, df)}
    (d / "qc_report.json").write_text(json.dumps(meta, indent=1))
    print(f"{len(df)} windows, {df['ClusterIdx'].nunique()} states -> {d}")
    return d


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Cluster results tables (two-level output) for downstream use")
    p.add_argument("--out", type=Path, required=True, help="dataset dir, or a dir of per-animal outputs")
    p.add_argument("--name", required=True, help="results/<name>/")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--model", type=Path, help="pickled method (labels = its window_labels)")
    src.add_argument("--labels", type=Path, help=".npy window labels (1..K, rows = the dataset's windows)")
    p.add_argument("--levels", type=Path, help="levels pickle (ac-level-stability / ac-groups) for the groups")
    p.add_argument("--kinematic", type=int, help="number of kinematic groups (from --levels)")
    p.add_argument("--transition", type=int, help="number of transition groups (from --levels)")
    a = p.parse_args(argv)
    write_results(a.out, a.name, model=a.model, labels=a.labels, levels=a.levels, kinematic=a.kinematic,
                  transition=a.transition)
