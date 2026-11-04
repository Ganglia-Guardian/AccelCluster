"""Front-end diagnostics (LABNOTES iteration 4): histogram bin use, spectra, filter effects, gravity separation.

    uv run python scripts/feature_audit.py --out ~/ac-out/dev30 [--parts 3]

Prints JSON. Single core, minutes on dev30.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import signal

from accelcluster.dataset import Dataset
from accelcluster.features import BIN_COUNTS, FS, ProcessingOptions, _highpass, _medfilt, features

NAMES = ("-x_GA (pitch)", "-z raw", "-gyro z", "log|BA|")


def bin_use(hist: np.ndarray) -> dict:
    out, i = {}, 0
    for name, nb in zip(NAMES, BIN_COUNTS, strict=True):
        h = hist[:, i:i + nb]
        i += nb
        p = h.mean(0)
        win_ent = -(h * np.log2(np.where(h > 0, h, 1))).sum(1)
        out[name] = {"bins": nb, "mean_mass_per_bin": np.round(p, 3).tolist(),
                     "bins_with_<1%_mass": int((p < 0.01).sum()),
                     "pooled_entropy_bits": round(float(-(p[p > 0] * np.log2(p[p > 0])).sum()), 2),
                     "max_entropy_bits": round(float(np.log2(nb)), 2),
                     "windows_in_one_bin": round(float((h.max(1) == 1).mean()), 3),
                     "mean_within_window_entropy_bits": round(float(win_ent.mean()), 2)}
    return out


def part_audit(part) -> dict:
    opt = ProcessingOptions()
    _, raw = part.motion()
    acc = raw[:, 0:3] * (opt.acc_range_g / 32768.0)
    gyr = raw[:, 3:6] * (opt.gyr_range_dps / 32768.0)
    f, _ = signal.welch(acc[:, 0], fs=FS, nperseg=1024)
    bands = [(0, 0.5), (0.5, 2), (2, 5), (5, 10), (10, 20), (20, 40), (40, 100)]

    def band_share(x):
        _, pxx = signal.welch(x - x.mean(), fs=FS, nperseg=1024)
        tot = pxx[f > 0].sum()
        return {f"{lo}-{hi} Hz": round(float(pxx[(f > lo) & (f <= hi)].sum() / tot), 3) for lo, hi in bands}

    med = np.column_stack([_medfilt(acc[:, i], opt.medfilt) for i in range(3)])
    gmed = np.column_stack([_medfilt(gyr[:, i], opt.medfilt) for i in range(3)])
    ba = np.column_stack([_highpass(med[:, i], opt.highpass) for i in range(3)])
    ga = med - ba
    ga_norm = np.linalg.norm(ga, axis=1)
    # gravity estimate from a 2 s centred moving average, a common static/dynamic split (for comparison)
    k = int(2 * FS)
    ga_ma = np.column_stack([np.convolve(med[:, i], np.ones(k) / k, mode="same") for i in range(3)])
    feat = features(raw, opt)
    return {
        "part": part.part_id, "arena": part.arena, "samples": len(raw),
        "acc_spectrum_share": {ax: band_share(acc[:, i]) for i, ax in enumerate("xyz")},
        "gyro_spectrum_share": {ax: band_share(gyr[:, i]) for i, ax in enumerate("xyz")},
        "median_filter_removed_var_share": {
            **{f"acc_{ax}": round(float(np.var(acc[:, i] - med[:, i]) / np.var(acc[:, i])), 3)
               for i, ax in enumerate("xyz")},
            **{f"gyro_{ax}": round(float(np.var(gyr[:, i] - gmed[:, i]) / np.var(gyr[:, i])), 3)
               for i, ax in enumerate("xyz")}},
        "gravity_norm_g": {"hp1_0.5Hz": np.round(np.percentile(ga_norm, [1, 25, 50, 75, 99]), 3).tolist(),
                           "movavg_2s": np.round(np.percentile(np.linalg.norm(ga_ma, axis=1),
                                                               [1, 25, 50, 75, 99]), 3).tolist()},
        "corr_GA_vs_movavg_per_axis": [round(float(np.corrcoef(ga[:, i], ga_ma[:, i])[0, 1]), 3) for i in range(3)],
        "z_raw_var_share_gravity": round(float(np.var(ga[:, 2]) / np.var(med[:, 2])), 3),
        "unused_gyro_xy_vs_z_sd_dps": np.round(gmed.std(0), 1).tolist(),
        "feature_percentiles": {n: np.round(np.nanpercentile(feat[np.isfinite(feat[:, j]), j], [1, 5, 50, 95, 99]),
                                            3).tolist() for j, n in enumerate(NAMES)},
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--parts", type=int, default=3, help="parts to audit (one per arena first)")
    a = p.parse_args()
    ds = Dataset(a.out)
    seen, chosen = set(), []
    for part in ds.parts:
        if part.arena not in seen:
            seen.add(part.arena)
            chosen.append(part)
    res = {"bin_use": bin_use(np.load(a.out / "hist.npy")), "parts": [part_audit(q) for q in chosen[: a.parts]]}
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
