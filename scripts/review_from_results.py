"""Blind video-review page for any label column of an ac-results table (fine states, kinematic or transition groups).

    python scripts/review_from_results.py --out /work/ac-out-vega/full --results <results dir> \
        --column kinematic_group --name kinematic14 --dest /work/reports/review/kinematic14
    python scripts/review_from_results.py ... --column ClusterIdx --keep 31 43 --name vertical

Rows of ``cluster_detail_results.csv`` are the dataset's windows in order. Windows whose label is not in ``--keep``
(default: all labels) are left unlabelled, so only the chosen clusters get clips. The page itself is
``review.build_review``: per cluster the longest bouts and random bouts across parts, decoy clusters mixed from
different real clusters, anonymous shuffled ids, ``key.json`` (truth) kept out of the page.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from accelcluster.dataset import open_dataset
from accelcluster.review import build_review


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True, help="dataset dir the results were made on")
    ap.add_argument("--results", type=Path, required=True, help="results/<name> dir with cluster_detail_results.csv")
    ap.add_argument("--column", default="ClusterIdx")
    ap.add_argument("--keep", type=int, nargs="*", help="labels to review (default: all)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--n-long", type=int, default=3)
    ap.add_argument("--n-random", type=int, default=5)
    ap.add_argument("--decoys", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    ds = open_dataset(a.out)
    res = pd.read_csv(a.results / "cluster_detail_results.csv", usecols=["window", "part_id", a.column])
    if len(res) != len(ds.windows) or not (res["window"].to_numpy() == ds.windows["window"].to_numpy()).all():
        raise SystemExit("results rows don't match the dataset's windows")
    lab = res[a.column].to_numpy().astype(np.int64)
    if a.keep:
        lab = np.where(np.isin(lab, a.keep), lab, 0)
    frames = ds.windows_to_frames(lab)
    dec = json.loads((a.out / "decode.manifest.json").read_text())
    trackcrop = {p["part_id"]: Path(p["gh_trackcrop"]) for p in dec["parts"]
                 if p.get("gh_trackcrop") not in (None, "None")}
    missing = [k for k, v in trackcrop.items() if not v.exists()]
    if missing:
        raise SystemExit(f"tracking videos not found for {missing}")
    info = build_review(a.dest, frames, trackcrop, n_long=a.n_long, n_random=a.n_random, n_decoys=a.decoys,
                        seed=a.seed, name=a.name)
    (a.dest / "source.json").write_text(json.dumps({"results": str(a.results), "column": a.column, "keep": a.keep,
                                                    **{k: v for k, v in info.items() if k != "key"}}, indent=1))
    print(json.dumps(info)[:400])


if __name__ == "__main__":
    main()
