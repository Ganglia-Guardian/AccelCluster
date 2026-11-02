"""DEV-006 impact on real data: current MATLAB filters (legacy_manual/legacy_shrink) vs original toolbox filters.

    uv run scripts/filter_impact.py <out dir with decode.manifest.json> [--no-cluster]

Reports, per part and overall: body-acceleration magnitude and spectrum share above 50 Hz, feature-1/4
agreement, fraction of windows whose histogram changes, and (unless --no-cluster) exact-AP ARI between
the two variants next to the seed ceiling. Writes <out>/filter_impact.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from accelcluster import harp
from accelcluster.cluster import ap_exact
from accelcluster.distance import cdf_transform, similarity
from accelcluster.features import (
    BIN_COUNTS,
    FS,
    ProcessingOptions,
    _highpass,
    _medfilt,
    clean_motion,
    features,
    window_histograms,
)

LEGACY = ProcessingOptions(highpass="legacy_manual", medfilt="legacy_shrink")
ORIG = ProcessingOptions()


def hf_share(x: np.ndarray, f_lo: float = 50.0) -> float:
    p = np.abs(np.fft.rfft(x - x.mean())) ** 2
    f = np.fft.rfftfreq(len(x), 1 / FS)
    return float(p[f >= f_lo].sum() / p.sum())


def changed(a: np.ndarray, b: np.ndarray, cols: slice) -> float:
    """Fraction of windows whose histogram differs in the given columns."""
    return round(float(np.mean(np.any(np.abs(a[:, cols] - b[:, cols]) > 1e-12, axis=1))), 3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--no-cluster", action="store_true")
    a = ap.parse_args()
    dec = json.loads((a.out / "decode.manifest.json").read_text())
    rows, H = [], {"legacy": [], "orig": []}
    for p in dec["parts"]:
        m = pd.read_parquet(a.out / "decoded" / p["part_id"] / "motion.parquet")
        cm = clean_motion(m["t"].to_numpy(), m[list(harp.MOTION_COLUMNS)].to_numpy(np.int64))
        acc_x = _medfilt(cm.raw[:, 0] * 4 / 32768, "zeropad")
        ba_leg, ba_org = _highpass(acc_x, "legacy_manual"), _highpass(acc_x, "filtfilt")
        f_leg, f_org = features(cm.raw, LEGACY), features(cm.raw, ORIG)
        h_leg, h_org = window_histograms(f_leg, cm.window_start), window_histograms(f_org, cm.window_start)
        H["legacy"].append(h_leg)
        H["orig"].append(h_org)
        tot_leg, tot_org = np.exp(f_leg[:, 3]), np.exp(f_org[:, 3])
        rows.append({
            "part": p["part_id"][-28:],
            "raw_acc_x_hf_share>50Hz": round(hf_share(acc_x), 4),
            "x_BA_rms_g legacy/orig": f"{np.sqrt(np.mean(ba_leg**2)):.4f} / {np.sqrt(np.mean(ba_org**2)):.4f}",
            "x_BA_hf_share legacy/orig": f"{hf_share(ba_leg):.3f} / {hf_share(ba_org):.3f}",
            "corr x_BA": round(float(np.corrcoef(ba_leg, ba_org)[0, 1]), 3),
            "corr feat1 (x_GA)": round(float(np.corrcoef(f_leg[:, 0], f_org[:, 0])[0, 1]), 4),
            "frac totBA>e^-3 legacy/orig": f"{np.mean(tot_leg > np.exp(-3)):.3f} / {np.mean(tot_org > np.exp(-3)):.3f}",
            "windows_hist_changed": changed(h_leg, h_org, slice(None)),
            "feat1_bins_changed": changed(h_leg, h_org, slice(0, 11)),
            "feat4_bins_changed": changed(h_leg, h_org, slice(28, 30)),
        })
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    report: dict = {"parts": rows}
    if not a.no_cluster:
        lab = {}
        for k in ("legacy", "orig"):
            T = cdf_transform(np.vstack(H[k]), BIN_COUNTS)
            ex, centers, _ = ap_exact(similarity(T, T))
            lab[k] = ex
            report[f"K_{k}"] = len(centers)
        report["ari_legacy_vs_orig"] = float(adjusted_rand_score(lab["legacy"], lab["orig"]))
        print(f"exact AP: K legacy={report['K_legacy']} orig={report['K_orig']} "
              f"ARI legacy vs orig = {report['ari_legacy_vs_orig']:.3f} (seed ceiling 0.993-0.995)")
    (a.out / "filter_impact.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
