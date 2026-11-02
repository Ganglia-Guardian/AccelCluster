"""Pipeline stages. Each reads/writes under one output directory and records a manifest."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import features as features_mod
from . import harp
from .discover import Part, discover

QC_REGISTERS = {43: "temperature", 44: "tx_retries", 45: "battery", 55: "rx_quality"}


def _write_manifest(out: Path, stage: str, info: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{stage}.manifest.json").write_text(json.dumps(info, indent=1, default=str))


def run_decode(data_root: Path, out: Path, *, force: bool = False) -> list[Part]:
    """Stage 2: Harp .bin -> Parquet per part (motion, camera pulses, DI, QC)."""
    parts = discover(data_root)
    t0 = time.perf_counter()
    info = {"data_root": str(data_root), "parts": []}
    for part in parts:
        dst = out / "decoded" / part.part_id
        if (dst / "motion.parquet").exists() and not force:
            info["parts"].append({**part.to_json(), "skipped": True})
            continue
        dst.mkdir(parents=True, exist_ok=True)
        regs = harp.decode_file(part.harp_bin)
        motion = regs[(harp.EVENT, harp.REG_MOTION)]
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
                "n_motion": len(mdf),
                "n_cam_pulses": 0 if cam is None else len(cam.timestamp),
                "registers": {f"{k[0]}:{k[1]}": len(v.timestamp) for k, v in regs.items()},
            }
        )
    info["seconds"] = round(time.perf_counter() - t0, 2)
    _write_manifest(out, "decode", info)
    return parts


def _centroid_speed(centroid_csv: Path | None, f0: np.ndarray, f1: np.ndarray, fps: float = 30.0) -> np.ndarray:
    """Mean video-tracked centroid speed (px/s) over each window's frames [f0, f1). NaN if unavailable."""
    if centroid_csv is None:
        return np.full(len(f0), np.nan)
    xy = pd.read_csv(centroid_csv, header=None, usecols=[4, 5]).to_numpy(float)
    step = np.r_[np.nan, np.hypot(*np.diff(xy, axis=0).T)]
    cs = np.r_[0.0, np.cumsum(np.nan_to_num(step))]
    valid = np.r_[0, np.cumsum(np.isfinite(step))]
    f0c, f1c = np.clip(f0, 0, len(xy)), np.clip(f1, 0, len(xy))
    n = valid[f1c] - valid[f0c]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, (cs[f1c] - cs[f0c]) / n * fps, np.nan)


def run_windows(out: Path, opt: features_mod.ProcessingOptions) -> pd.DataFrame:
    """Stages 3+4: clean, filter, featurise and histogram every part. Writes windows.parquet + hist.npy."""
    t0 = time.perf_counter()
    dec = json.loads((out / "decode.manifest.json").read_text())
    metas, hists = [], []
    for p in dec["parts"]:
        d = out / "decoded" / p["part_id"]
        m = pd.read_parquet(d / "motion.parquet")
        cm = features_mod.clean_motion(m["t"].to_numpy(), m[list(harp.MOTION_COLUMNS)].to_numpy(np.int64))
        f = features_mod.features(cm.raw, opt)
        hists.append(features_mod.window_histograms(f, cm.window_start))
        ts = cm.t[cm.window_start]
        te = cm.t[cm.window_start + features_mod.WIN - 1]
        pulses = np.sort(pd.read_parquet(d / "cam_pulses.parquet")["t"].to_numpy())
        f0 = np.searchsorted(pulses, ts, side="right") - 1  # frame k <-> pulse k (measured 1:1)
        f1 = np.searchsorted(pulses, te, side="right")
        centroid = p.get("centroid")
        metas.append(pd.DataFrame({
            "part_id": p["part_id"], "recording": p["recording"], "t_start": ts, "t_end": te,
            "frame_start": np.maximum(f0, 0), "frame_end": f1,
            "centroid_speed": _centroid_speed(Path(centroid) if centroid and centroid != "None" else None, f0, f1),
        }))
    meta = pd.concat(metas, ignore_index=True)
    meta.insert(0, "window", np.arange(len(meta)))
    H = np.vstack(hists)
    meta.to_parquet(out / "windows.parquet", index=False)
    np.save(out / "hist.npy", H)
    _write_manifest(out, "windows", {"options": opt.__dict__, "n_windows": len(meta),
                                     "seconds": round(time.perf_counter() - t0, 2)})
    return meta
