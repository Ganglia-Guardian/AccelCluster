"""V2: stage-by-stage parity against the original MATLAB code run under GNU Octave.

    uv run --with opencv-python-headless scripts/parity_octave.py <part dir> <work dir> [--minutes M]

1. cleaning: accelcluster.features.clean_motion vs stitched.py add_na_rows (imported from the repo).
2. Octave runs processData → findFeaturesWireless3DArena → runBuildMatrix → runDistanceSim → apclusterSparse
   for both processData variants ("current" manual filters, "orig2025" toolbox filters).
3. Python reproduces each stage from the same cleaned input; reports max differences and cluster ARI.
Writes <work dir>/parity.json.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io
from sklearn.metrics import adjusted_rand_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import stitched  # noqa: E402
from accelcluster import harp  # noqa: E402
from accelcluster.cluster import ap_exact, relabel  # noqa: E402
from accelcluster.distance import cdf_transform, similarity  # noqa: E402
from accelcluster.features import (  # noqa: E402
    BIN_COUNTS,
    ProcessingOptions,
    clean_motion,
    features,
    window_histograms,
)

VARIANTS = {
    "current": ProcessingOptions(highpass="legacy_manual", medfilt="legacy_shrink"),
    "orig2025": ProcessingOptions(highpass="filtfilt", medfilt="zeropad"),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("part_dir", type=Path)
    ap.add_argument("work", type=Path)
    ap.add_argument("--minutes", type=float, default=None, help="use only the first M minutes")
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    report: dict = {"part": str(a.part_dir)}

    m = harp.decode_file(next(a.part_dir.glob("Harp-Motion*.bin")))[(harp.EVENT, harp.REG_MOTION)]
    t, v = m.timestamp, m.values.astype(np.int64)
    if a.minutes:
        keep = t < t[0] + a.minutes * 60
        t, v = t[keep], v[keep]

    # 1. cleaning parity
    df = pd.DataFrame(v, columns=[f"DataElement{i}" for i in range(10)])
    df.insert(0, "Timestamp", t)
    df.insert(0, "RegisterAddress", 34)
    df.insert(0, "Command", 3)
    df[13] = "part"
    _, cleaned = stitched.add_na_rows(df)
    ref_t = cleaned["Timestamp"].to_numpy(float)
    ref_v = cleaned.iloc[:, 3:12].to_numpy(float)
    cm = clean_motion(t, v)
    n = min(len(ref_t), len(cm.t))
    report["cleaning"] = {
        "n_stitched": len(ref_t), "n_python": len(cm.t), "inserted": cm.n_inserted,
        "dropped_windows": len(cm.dropped_window_t),
        "max_abs_t": float(np.max(np.abs(ref_t[:n] - cm.t[:n]))),
        "values_equal": bool(np.array_equal(np.nan_to_num(ref_v[:n], nan=-9e9), np.nan_to_num(cm.raw[:n], nan=-9e9))),
    }

    # MATLAB DataOutput layout from the *stitched* cleaned rows (so later stages share identical input)
    counter = cleaned["DataElement9"].to_numpy(float)
    M = np.column_stack([np.full(len(ref_t), 34.0), ref_t, ref_v, counter])
    np.savetxt(a.work / "motion.csv", M, delimiter=",", fmt="%.10g")
    raw = ref_v
    starts = np.arange(len(raw) // 60) * 60

    mex = REPO / "reference/octave/emd.mex"
    if not mex.exists():  # compile the original MEX source for Octave
        subprocess.run(["mkoctfile", "--mex", "-o", str(mex), str(REPO / "Matlab code/Utilities/Online/emd.c")],
                       check=True, capture_output=True)

    for name, opt in VARIANTS.items():
        out = a.work / name
        t0 = time.perf_counter()
        r = subprocess.run(
            ["octave-cli", "--no-gui", "-q", str(REPO / "reference/octave/run_reference.m"),
             str(REPO), str(a.work / "motion.csv"), str(out), name],
            capture_output=True, text=True, cwd=a.work,
        )
        if r.returncode:
            print(r.stdout[-3000:], r.stderr[-3000:])
            raise SystemExit(f"octave failed for {name}")
        octave_wall = time.perf_counter() - t0
        ref = scipy.io.loadmat(out / "reference.mat")

        t1 = time.perf_counter()
        f = features(raw, opt)
        H = window_histograms(f, starts)
        T = cdf_transform(H, BIN_COUNTS)
        S = similarity(T, T)
        t_py_feat = time.perf_counter() - t1
        t2 = time.perf_counter()
        ex_of, _, n_iter = ap_exact(S, matlab_lower_triangle=True)
        t_py_ap = time.perf_counter() - t2
        lab_py = relabel(ex_of)

        # AP on Octave's own similarity matrix isolates the AP implementation from upstream differences
        ex_of_o, _, _ = ap_exact(ref["Dsim"], matlab_lower_triangle=True)
        lab_ref = ref["apClusters"].ravel()
        ff = ref["func"]
        finite = np.isfinite(ff) & np.isfinite(f)
        report[name] = {
            "octave_stdout": r.stdout.strip().splitlines()[-1],
            "octave_timing_s": dict(zip(["process", "features", "sim", "ap"], ref["timing"].ravel().round(3).tolist(),
                                        strict=True)),
            "octave_wall_s": round(octave_wall, 2),
            "python_s": {"process_features_sim": round(t_py_feat, 3), "ap": round(t_py_ap, 3)},
            "feature_max_abs_diff": [float(np.max(np.abs(ff[:, j] - f[:, j])[finite[:, j]])) for j in range(4)],
            "nonfinite_mismatch": int(np.sum(np.isfinite(ff) != np.isfinite(f))),
            "windows": [int(ref["newWin"].shape[0]), int(H.shape[0])],
            "hist_windows_differing": int(np.sum(np.any(np.abs(ref["newWin"] - H) > 1e-12, axis=1))),
            "sim_max_abs_diff_same_hist": float(np.max(np.abs(
                similarity(cdf_transform(ref["newWin"], BIN_COUNTS), cdf_transform(ref["newWin"], BIN_COUNTS))
                - ref["Dsim"]))),
            "K": {"octave": int(len(np.unique(lab_ref))), "python": int(lab_py.max()),
                  "python_on_octave_sim": int(len(np.unique(ex_of_o)))},
            "ari_python_vs_octave": float(adjusted_rand_score(lab_ref, lab_py)),
            "ari_python_ap_on_octave_sim": float(adjusted_rand_score(lab_ref, ex_of_o)),
            "python_ap_iter": n_iter,
        }
        print(name, json.dumps(report[name]))

    (a.work / "parity.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report["cleaning"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
