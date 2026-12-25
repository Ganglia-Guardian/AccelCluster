"""Pipeline stages. Each reads/writes under one output directory and records a manifest."""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from . import features as features_mod
from . import harp
from .discover import Part, discover

if TYPE_CHECKING:
    from .sensor_off import SensorOffOptions

QC_REGISTERS = {43: "temperature", 44: "tx_retries", 45: "battery", 55: "rx_quality"}


def _write_manifest(out: Path, stage: str, info: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{stage}.manifest.json").write_text(json.dumps(info, indent=1, default=str))


def run_discover(data_root: Path, out: Path) -> dict:
    """Stage 1: what ``run_decode`` would process: every part with its companion files, and skipped duplicate logs."""
    from .dataset import arena_of

    duplicates: list[dict] = []
    parts = discover(data_root, excluded=duplicates)
    info = {"data_root": str(data_root), "n_recordings": len({p.recording for p in parts}),
            "parts": [{**p.to_json(), "arena": arena_of(p.recording)} for p in parts], "excluded_parts": duplicates}
    _write_manifest(out, "discover", info)
    return info


def run_decode(data_root: Path, out: Path, *, force: bool = False) -> list[Part]:
    """Stage 2: Harp .bin -> Parquet per part (motion, camera pulses, DI, QC).

    A Harp log without at least one window of motion data (an aborted acquisition) is left out of ``parts`` and listed
    under ``excluded_parts`` in the manifest, so later stages never see it."""
    duplicates: list[dict] = []
    parts = discover(data_root, excluded=duplicates)
    t0 = time.perf_counter()
    info: dict = {"data_root": str(data_root), "parts": [], "excluded_parts": list(duplicates)}
    f = out / "decode.manifest.json"  # counts of parts decoded earlier; without them a part is decoded again
    previous = {p["part_id"]: p for p in json.loads(f.read_text())["parts"] if "n_motion" in p} if f.exists() else {}
    kept = []
    for part in parts:
        dst = out / "decoded" / part.part_id
        size = part.harp_bin.stat().st_size
        old = previous.get(part.part_id)
        if (dst / "motion.parquet").exists() and not force and old and old.get("harp_bytes", size) == size:
            info["parts"].append({**old, **part.to_json(), "harp_bytes": size, "skipped": True})
            kept.append(part)
            continue
        regs = harp.decode_file(part.harp_bin)
        motion = regs.get((harp.EVENT, harp.REG_MOTION))
        if motion is None or len(motion.timestamp) < features_mod.WIN:
            info["excluded_parts"].append({**part.to_json(), "reason": "no motion data" if motion is None else
                                           f"{len(motion.timestamp)} motion samples < one window"})
            continue
        dst.mkdir(parents=True, exist_ok=True)
        kept.append(part)
        mdf = pd.DataFrame(motion.values, columns=list(harp.MOTION_COLUMNS))
        mdf.insert(0, "t", motion.timestamp)
        mdf.to_parquet(dst / "motion.parquet", index=False)
        cam = regs.get((harp.EVENT, harp.REG_CAM1))
        pd.DataFrame({"t": cam.timestamp if cam else np.array([])}).to_parquet(
            dst / "cam_pulses.parquet", index=False
        )
        qc = {
            name: pd.DataFrame({"t": regs[(harp.EVENT, a)].timestamp, name: regs[(harp.EVENT, a)].values[:, 0]})
            for a, name in QC_REGISTERS.items()
            if (harp.EVENT, a) in regs
        }
        for name, df in qc.items():
            df.to_parquet(dst / f"qc_{name}.parquet", index=False)
        info["parts"].append(
            {
                **part.to_json(),
                "harp_bytes": size,
                "n_motion": len(mdf),
                "n_cam_pulses": 0 if cam is None else len(cam.timestamp),
                "registers": {f"{k[0]}:{k[1]}": len(v.timestamp) for k, v in regs.items()},
            }
        )
    info["seconds"] = round(time.perf_counter() - t0, 2)
    _write_manifest(out, "decode", info)
    return kept


def _part_quality(args: tuple[str, str, dict]) -> dict:
    from . import sensor_off as so

    out, part_id, opt = args
    m = pd.read_parquet(Path(out) / "decoded" / part_id / "motion.parquet")
    t, v = m["t"].to_numpy(), m[list(harp.MOTION_COLUMNS)].to_numpy(np.int64)
    cm = features_mod.clean_motion(t, v)
    sec = so.per_second(t, v)
    ev = so.off_events(sec, so.SensorOffOptions(**opt))
    kept, lost = len(cm.window_start), len(cm.dropped_window_t)
    return {"part_id": part_id, "seconds": len(sec), "n_motion": len(t), "n_missing": cm.n_inserted,
            "windows_kept_after_loss": kept, "windows_dropped_loss": lost,
            "loss_pct": round(100 * lost / max(kept + lost, 1), 2),
            "sensor_off": ev, "sensor_off_s": int(sum(e["end_s"] - e["start_s"] for e in ev))}


def run_preprocess(out: Path, sensor_opt: SensorOffOptions | None = None, jobs: int = 1) -> dict:
    """Stage 3: data quality per decoded part: windows lost to dropped samples, and the periods when the board was
    off the animal (``sensor_off``). Writes ``preprocess.manifest.json``; ``run_windows`` drops those periods."""
    from .sensor_off import SensorOffOptions

    t0 = time.perf_counter()
    opt = (sensor_opt or SensorOffOptions()).to_json()
    dec = json.loads((out / "decode.manifest.json").read_text())
    rec = {p["part_id"]: p["recording"] for p in dec["parts"]}
    args = [(str(out), pid, opt) for pid in rec]
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            parts = list(ex.map(_part_quality, args))
    else:
        parts = [_part_quality(a) for a in args]
    info = {"sensor_off_options": opt, "parts": [{**q, "recording": rec[q["part_id"]]} for q in parts],
            "sensor_off_s": sum(q["sensor_off_s"] for q in parts), "seconds": round(time.perf_counter() - t0, 2)}
    _write_manifest(out, "preprocess", info)
    return info


def _sensor_off_events(out: Path) -> dict[str, list[dict]]:
    """Board-off events per part from the preprocess manifest; the stage is run first if it hasn't been, or if it
    doesn't cover every decoded part."""
    f = out / "preprocess.manifest.json"
    ids = {p["part_id"] for p in json.loads((out / "decode.manifest.json").read_text())["parts"]}
    info = json.loads(f.read_text()) if f.exists() else {"parts": []}
    if ids - {q["part_id"] for q in info["parts"]}:
        info = run_preprocess(out)
    return {q["part_id"]: q["sensor_off"] for q in info["parts"]}


def _centroid_speed(centroid_csv: Path | None, f0: np.ndarray, f1: np.ndarray, fps: float = 30.0,
                    clean: bool = True) -> np.ndarray:
    """Mean video-tracked centroid speed (px/s) over each window's frames [f0, f1). NaN if unavailable.
    ``clean``: remove tracker jumps first (``tracking.clean_track``; outputs before 2026-11-17 used the raw track)."""
    if centroid_csv is None:
        return np.full(len(f0), np.nan)
    xy = pd.read_csv(centroid_csv, header=None, usecols=[4, 5]).to_numpy(float)
    if clean:
        from .tracking import clean_track

        xy = clean_track(xy)[0]
    step = np.r_[np.nan, np.hypot(*np.diff(xy, axis=0).T)]
    cs = np.r_[0.0, np.cumsum(np.nan_to_num(step))]
    valid = np.r_[0, np.cumsum(np.isfinite(step))]
    f0c, f1c = np.clip(f0, 0, len(xy)), np.clip(f1, 0, len(xy))
    n = valid[f1c] - valid[f0c]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, (cs[f1c] - cs[f0c]) / n * fps, np.nan)


def _overlaps(meta: pd.DataFrame, other: pd.DataFrame) -> np.ndarray:
    """Windows of ``meta`` that overlap the [first t_start, last t_end] span of ``other``'s windows in the same part."""
    span = other.groupby("part_id").agg(lo=("t_start", "min"), hi=("t_end", "max"))
    lo = meta["part_id"].map(span["lo"]).to_numpy(dtype=float)
    hi = meta["part_id"].map(span["hi"]).to_numpy(dtype=float)
    return (meta["t_end"].to_numpy() >= lo) & (meta["t_start"].to_numpy() <= hi)  # NaN span -> False


def run_windows(out: Path, opt: features_mod.ProcessingOptions, edges_file: Path | None = None,
                connection_map: dict[str, str] | None = None, arena_auto: bool = False,
                exclude_from: Path | None = None, rotation_map: dict[str, list] | None = None,
                drop_sensor_off: bool = True) -> pd.DataFrame:
    """Stage 4: clean, filter, featurise and histogram every part. Writes windows.parquet + hist.npy.

    ``feature_set="world"``: bin edges are equal-mass quantiles of this dataset's pooled samples, saved to
    ``edges.json``; pass ``edges_file`` to reuse fixed edges (e.g. one set for a whole cohort).
    ``connection_map`` ({regex on recording name: "wired" | "wireless"}) sets the board per recording (default
    ``opt.connection``); ``arena_auto`` sets the legacy arena variant from the recording name.
    ``feature_set="rhythm"``: world features + band power of a_vert, binned like world.
    ``exclude_from``: drop windows that overlap, in the same part, the time span of that dataset's windows (a held-out
    set, e.g. full minus dev30). Quantile edges are still fitted on all samples unless ``edges_file`` is given.
    ``rotation_map``: {part_id: 3x3 rotation} applied to each part's raw acc/gyro before the features (mounting
    correction, ``scripts/mounting_rotations.py``); parts not in the map are left as recorded.
    ``drop_sensor_off``: leave out windows recorded while the board was off the animal (``run_preprocess``).
    """
    from dataclasses import replace

    from .axes import connection_of
    from .dataset import arena_of
    from .sensor_off import windows_off

    t0 = time.perf_counter()
    dec = json.loads((out / "decode.manifest.json").read_text())
    metas, feats, cms, conns, offs, firsts = [], [], [], [], [], []
    events = _sensor_off_events(out) if drop_sensor_off else {}
    for p in dec["parts"]:
        d = out / "decoded" / p["part_id"]
        m = pd.read_parquet(d / "motion.parquet")
        cm = features_mod.clean_motion(m["t"].to_numpy(), m[list(harp.MOTION_COLUMNS)].to_numpy(np.int64))
        conn = connection_of(p["recording"], connection_map or {}, opt.connection)
        arena = ("3d" if arena_of(p["recording"]).startswith("3d") else "of_sb") if arena_auto else opt.arena
        popt = replace(opt, connection=conn, arena=arena)  # type: ignore[arg-type]
        rot = np.asarray(rotation_map[p["part_id"]]) if rotation_map and p["part_id"] in rotation_map else None
        conns.append(conn)
        if opt.feature_set == "world":
            feats.append(features_mod.world_features(cm.raw, popt, rot))
        elif opt.feature_set == "rhythm":
            feats.append(features_mod.rhythm_features(cm.raw, popt, rot))
        else:
            feats.append(features_mod.features(cm.raw, popt, rot))
        ts, te = cm.t[cm.window_start], cm.t[cm.window_start + features_mod.WIN - 1]
        offs.append(windows_off(ts, te, float(m["t"].iloc[0]), events.get(p["part_id"], [])))
        firsts.append(float(m["t"].iloc[0]))
        cms.append((cm.t, cm.window_start))  # keep timing only, not the raw signal
    if opt.feature_set in ("world", "rhythm"):
        names = list(features_mod.WORLD_NAMES if opt.feature_set == "world" else features_mod.RHYTHM_NAMES)
        if edges_file is not None:
            edges = [np.asarray(e) for e in json.loads(Path(edges_file).read_text())["edges"]]
        else:
            on = [f[~np.repeat(o, features_mod.WIN)] for f, o in zip(feats, offs, strict=True)]
            edges = features_mod.quantile_edges(np.vstack(on), opt.world_bins)
        (out / "edges.json").write_text(json.dumps({"names": names, "edges": [e.tolist() for e in edges]}))
        log_flags = (False,) * len(names)
    else:
        names = ["-x_GA", "-z", "-gyro_z", "log_tot_BA"]
        edges, log_flags = list(features_mod.HARD_EDGES), features_mod.LOG_FEATURE
    bin_counts = [len(e) + 1 for e in edges]
    hists = []
    for p, f, (t, ws), conn, t_first in zip(dec["parts"], feats, cms, conns, firsts, strict=True):
        d = out / "decoded" / p["part_id"]
        hists.append(features_mod.window_histograms(f, ws, edges_list=edges, log_feature=log_flags))
        ts = t[ws]
        te = t[ws + features_mod.WIN - 1]
        pulses = np.sort(pd.read_parquet(d / "cam_pulses.parquet")["t"].to_numpy())
        f0 = np.searchsorted(pulses, ts, side="right") - 1  # frame k <-> pulse k (measured 1:1)
        f1 = np.searchsorted(pulses, te, side="right")
        centroid = p.get("centroid")
        metas.append(pd.DataFrame({
            "part_id": p["part_id"], "recording": p["recording"], "t_start": ts, "t_end": te,
            "part_s": ts - t_first, "frame_start": np.maximum(f0, 0), "frame_end": f1, "connection": conn,
            "centroid_speed": _centroid_speed(Path(centroid) if centroid and centroid != "None" else None, f0, f1),
        }))
    meta = pd.concat(metas, ignore_index=True)
    H = np.vstack(hists)
    off = np.concatenate(offs)
    n_off = meta.loc[off].groupby("part_id").size().to_dict()
    meta, H = meta.loc[~off].reset_index(drop=True), H[~off]
    n_excluded = 0
    if exclude_from is not None:
        keep = ~_overlaps(meta, pd.read_parquet(Path(exclude_from) / "windows.parquet"))
        n_excluded = int((~keep).sum())
        meta, H = meta.loc[keep].reset_index(drop=True), H[keep]
    meta.insert(0, "window", np.arange(len(meta)))
    meta.to_parquet(out / "windows.parquet", index=False)
    np.save(out / "hist.npy", H)
    _write_manifest(out, "windows", {"options": opt.__dict__, "n_windows": len(meta), "feature_names": names,
                                     "bin_counts": bin_counts, "connection_map": connection_map or {},
                                     "arena_auto": arena_auto,
                                     "exclude_from": str(exclude_from) if exclude_from else None,
                                     "n_excluded": n_excluded,
                                     "drop_sensor_off": drop_sensor_off, "n_sensor_off": int(off.sum()),
                                     "sensor_off_windows": n_off,
                                     "rotation_map": rotation_map or {},
                                     "seconds": round(time.perf_counter() - t0, 2)})
    return meta
