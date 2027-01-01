"""Extended IMU features per 0.3 s window, from the raw 200 Hz signal (SPEC "Paper 1 protocol" amendment 4).

    python scripts/paper1_imu_features.py --root /work/ac-out/paper1 --round r1 --out /work/ac-out/paper1/disamb

Signed rotation rates, vertical / forward / lateral acceleration, step rhythm (band power and autocorrelation over 1 s),
jerk, vertical velocity by integration, tilt change. No labels and no normalisation here. The magnetometer is left out
on purpose: it encodes the place in the arena. Writes ``<out>/<round>/<mouse>.parquet``, rows = the dataset's windows.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal
from scipy.ndimage import uniform_filter1d

from accelcluster.dataset import Dataset
from accelcluster.features import FS, WIN, ProcessingOptions, _highpass

BANDS = ((2, 5), (5, 10), (10, 20), (20, 40))  # Hz
SECOND = int(FS)


def _band(x: np.ndarray, lo: float, hi: float, order: int = 4) -> np.ndarray:
    return signal.sosfiltfilt(signal.butter(order, [lo, hi], "bandpass", fs=FS, output="sos"), x)


def _log_rms(x: np.ndarray, eps: float) -> np.ndarray:
    return np.log(np.sqrt(np.maximum(uniform_filter1d(x * x, SECOND), 0)) + eps)


def imu_features(raw: np.ndarray, start: np.ndarray) -> pd.DataFrame:
    """``raw``: cleaned samples (acc xyz, gyr xyz, ...); ``start``: first sample of each window. Lateral axis = y."""
    opt = ProcessingOptions()
    acc = raw[:, :3] * (opt.acc_range_g / 32768)
    gyr = raw[:, 3:6] * (opt.gyr_range_dps / 32768)
    ba = np.column_stack([_highpass(acc[:, i], "filtfilt") for i in range(3)])
    ga = acc - ba
    g = ga / np.maximum(np.linalg.norm(ga, axis=1, keepdims=True), 1e-9)
    lat = np.array([0.0, 1.0, 0.0]) - g[:, [1]] * g
    lat /= np.maximum(np.linalg.norm(lat, axis=1, keepdims=True), 1e-9)
    fwd = np.cross(g, lat)
    lin = {"av": (ba * g).sum(1), "af": (ba * fwd).sum(1), "al": (ba * lat).sum(1)}
    rot = {"pitch_rate": (gyr * lat).sum(1), "yaw_rate": (gyr * g).sum(1), "roll_rate": (gyr * fwd).sum(1)}
    tilt = np.degrees(np.arctan2(g[:, 2], -g[:, 0]))  # about the lateral axis
    n = len(raw)
    idx = np.minimum(start[:, None] + np.arange(WIN), n - 1)
    mid = idx[:, WIN // 2]
    f: dict[str, np.ndarray] = {}
    for name, x in rot.items():
        f[f"{name}_mean"] = x[idx].mean(1)
        f[f"{name}_rms"] = np.log(np.sqrt((x[idx] ** 2).mean(1)) + 0.1)
    for name, x in lin.items():
        f[f"{name}_rms"] = np.log(np.sqrt((x[idx] ** 2).mean(1)) + 1e-3)
        f[f"{name}_mean"], f[f"{name}_max"], f[f"{name}_min"] = x[idx].mean(1), x[idx].max(1), x[idx].min(1)
    f["jerk"] = np.log(np.linalg.norm(np.diff(acc, axis=0, prepend=acc[:1]), axis=1)[idx].mean(1) + 1e-3)
    for name, x in (("av", lin["av"]), ("af", lin["af"]), ("pit", rot["pitch_rate"])):
        for lo, hi in BANDS:
            f[f"{name}_{lo}_{hi}Hz"] = _log_rms(_band(x, lo, hi), 1e-4)[mid]
    b = _band(lin["av"], 2, 20, order=2)
    power = uniform_filter1d(b * b, SECOND) + 1e-9
    lags = np.arange(16, 61, 3)  # 3-12 steps per second
    ac = np.array([uniform_filter1d(b * np.roll(b, -k), SECOND)[mid] / power[mid] for k in lags])
    f["step_regular"], f["step_lag"] = ac.max(0), lags[ac.argmax(0)].astype(float)
    v = _band(np.cumsum(lin["av"] - lin["av"].mean()) / FS * 9.81, 0.3, 5, order=2)
    f["vz_mean"], f["vz_rms"] = v[idx].mean(1), _log_rms(v, 1e-3)[mid]

    def at(s: float) -> np.ndarray:
        return tilt[np.clip(mid + int(s * FS), 0, n - 1)]

    f["tilt"], f["tilt_change"], f["tilt_back"] = tilt[idx].mean(1), at(0.47) - at(-0.47), np.abs(at(1.5) - at(-1.5))
    var = uniform_filter1d(tilt ** 2, 2 * SECOND) - uniform_filter1d(tilt, 2 * SECOND) ** 2
    f["tilt_sd2s"] = np.log(np.sqrt(np.maximum(var, 0))[mid] + 0.1)
    return pd.DataFrame({k: x.astype(np.float32) for k, x in f.items()})


def part_features(job: tuple[str, str]) -> pd.DataFrame | None:
    out, part_id = job
    ds = Dataset(Path(out))
    w = ds.windows[ds.windows["part_id"] == part_id]
    if w.empty:
        return None
    t, raw = next(p for p in ds.parts if p.part_id == part_id).motion()
    f = imu_features(raw, np.searchsorted(t, w["t_start"].to_numpy()))
    f.insert(0, "window", w["window"].to_numpy())
    return f


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--round", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args(argv)
    s = pd.read_csv(a.root / "sessions.csv", keep_default_na=False)
    s = s[(s["round"] == a.round) & (s["complete"].astype(str) == "True")]
    jobs = [(str(a.root / a.round / m), p.part_id) for m, g in s.groupby("mouse")
            for p in Dataset(a.root / a.round / m).parts if p.recording in set(g["recording"])]
    with ProcessPoolExecutor(a.jobs) as ex:
        parts = list(ex.map(part_features, jobs))
    (a.out / a.round).mkdir(parents=True, exist_ok=True)
    for m in s["mouse"].unique():
        d = pd.concat([x for (o, _), x in zip(jobs, parts, strict=True) if Path(o).name == m and x is not None])
        d.sort_values("window").to_parquet(a.out / a.round / f"{m}.parquet", index=False)
        print(m, d.shape)


if __name__ == "__main__":
    main()
