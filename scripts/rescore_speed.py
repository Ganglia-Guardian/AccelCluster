"""Re-score centroid-speed eta^2 of saved cluster runs with the raw and the cleaned video track (tracking.clean_track).

    python scripts/rescore_speed.py --out /work/ac-out-vega/mini5 /work/ac-out-vega/dev30 [--csv rescored.tsv]

For every ``<out>/clusters/<tag>/frame_labels.parquet``: eta^2 of grid speed by cluster and its permutation-null p99,
raw (as reported before 2026-11-17) and cleaned. Bout ratio and entropy rate don't use speed and are unchanged.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from accelcluster import metrics
from accelcluster.bench import load_frames
from accelcluster.dataset import Dataset
from accelcluster.evaluate import _grid_speed, grid


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, nargs="+", required=True)
    ap.add_argument("--csv", type=Path)
    a = ap.parse_args(argv)
    rows = []
    for out in a.out:
        ds = Dataset(out)
        speed = {k: np.concatenate(list(_grid_speed(ds, raw=k == "raw").values())) for k in ("raw", "clean")}
        for f in sorted((out / "clusters").glob("*/frame_labels.parquet")):
            g = grid(ds, load_frames(f))
            lab = np.concatenate([g[p.part_id] for p in ds.parts])
            ok = lab > 0
            row = {"dataset": out.name, "run": f.parent.name, "K": int(lab.max())}
            for k, s in speed.items():
                e = metrics.eta_squared(s[ok], lab[ok])
                row |= {f"eta2_{k}": round(e["eta2"], 4), f"null_p99_{k}": round(e["eta2_null_p99"], 4)}
            rows.append(row)
            print(f"{row['dataset']:8s} {row['run']:32s} K={row['K']:3d}  eta2 raw {row['eta2_raw']:.4f} "
                  f"(null p99 {row['null_p99_raw']:.4f}) -> clean {row['eta2_clean']:.4f} "
                  f"(null p99 {row['null_p99_clean']:.4f})", flush=True)
    if a.csv:
        pd.DataFrame(rows).to_csv(a.csv, sep="\t", index=False)


if __name__ == "__main__":
    main()
