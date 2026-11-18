"""Within-session drift (handoff item 5): does cluster usage change between the start and the end of long sessions?

    python scripts/session_drift.py --data /work/ac-out-vega/full --model .../model.pkl --out drift.json
    python scripts/session_drift.py --data /work/ac-out/wt1/legacy --labels .../legacy_all.npy --out drift.json

``--data`` is one output directory or a directory of per-animal outputs; window labels come from a pickled method
(``--model``) or a saved array (``--labels``). A session is a recording (its parts in time order); per session spanning
at least ``--min-minutes``: 30 s chunks of usage (CLR); early = first third of the session, late = last third. Readouts:
- leave-one-session-out logistic classification of early vs late chunks: balanced accuracy (0.5 = no drift that is
  consistent across sessions) vs a null with early/late permuted within each session;
- share of still windows (legacy features: |BA| < 0.05 g, the low bin of log|BA|) per 10-min bin of session time;
- the states whose usage changes most from early to late (mean CLR difference).
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

CHUNK_S = 30.0


def main(argv: list[str] | None = None) -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from accelcluster.dataset import CohortDataset, open_dataset

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--labels", type=Path)
    ap.add_argument("--min-minutes", type=float, default=60.0)
    ap.add_argument("--n-perm", type=int, default=100)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    ds = open_dataset(a.data)
    w = ds.windows
    lab = np.load(a.labels) if a.labels else pickle.loads(a.model.read_bytes()).window_labels(ds)
    k = int(lab.max())
    rec = w["recording"].astype(str).to_numpy()
    t0 = w.groupby("recording")["t_start"].transform("min").to_numpy()
    dur = w.groupby("recording")["t_start"].transform("max").to_numpy() - t0
    rel = (w["t_start"].to_numpy() - t0) / np.maximum(dur, 1e-9)
    keep = dur >= a.min_minutes * 60
    cid = pd.factorize(w["part_id"].astype(str).to_numpy() + "#"
                       + np.floor((w["t_start"].to_numpy() - t0) / CHUNK_S).astype(str))[0]
    u = np.zeros((cid.max() + 1, k))
    np.add.at(u, (cid[keep], lab[keep] - 1), 1)
    first = pd.Series(np.arange(len(w))).groupby(cid).first().to_numpy()
    c_rel = pd.Series(rel).groupby(cid).mean().to_numpy()
    c_rec = rec[first]
    n = u.sum(1)
    sel = (n >= CHUNK_S / 0.3 / 2) & ((c_rel < 1 / 3) | (c_rel > 2 / 3))
    x = np.log(u[sel] + 0.5) - np.log(u[sel] + 0.5).mean(1, keepdims=True)
    y = (c_rel[sel] > 2 / 3).astype(int)
    groups = c_rec[sel]
    if len(np.unique(groups)) < 3:
        raise SystemExit(f"only {len(np.unique(groups))} sessions span >= {a.min_minutes:g} min; nothing to test")
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))
    pred = cross_val_predict(clf, x, y, groups=groups, cv=LeaveOneGroupOut())
    acc = float(balanced_accuracy_score(y, pred))
    rng = np.random.default_rng(0)
    null = []
    for _ in range(a.n_perm):
        yp = y.copy()
        for g in np.unique(groups):
            ix = np.flatnonzero(groups == g)
            yp[ix] = rng.permutation(yp[ix])
        null.append(balanced_accuracy_score(yp, cross_val_predict(clf, x, yp, groups=groups, cv=LeaveOneGroupOut())))
    diff = x[y == 1].mean(0) - x[y == 0].mean(0)
    top = np.argsort(-np.abs(diff))[:6]
    res: dict = {"sessions": int(len(np.unique(groups))), "chunks": int(len(y)), "early_late_bal_acc": acc,
                 "null_p95": float(np.quantile(null, 0.95)),
                 "p": float((np.sum(np.array(null) >= acc) + 1) / (len(null) + 1)),
                 "top_states_clr_diff_late_minus_early": {int(s + 1): round(float(diff[s]), 3) for s in top}}
    if list(ds.bin_counts) == [11, 11, 6, 2]:  # legacy layout: column 28 = share of samples with |BA| < 0.05 g
        members = ds.members if isinstance(ds, CohortDataset) else [ds]
        still = np.vstack([np.load(m.out / "hist.npy") for m in members])[:, 28]
        tmin = (w["t_start"].to_numpy() - t0) / 60
        prof = pd.DataFrame({"bin10": (tmin[keep] // 10 * 10).astype(int), "still": still[keep]}).groupby("bin10")
        sizes = prof.size()
        res["still_share_by_10min"] = {int(b): round(float(v), 3) for b, v in prof["still"].mean().items()
                                       if sizes[b] > 1000}
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps({kk: v for kk, v in res.items() if kk != "still_share_by_10min"}))
    if "still_share_by_10min" in res:
        print("still share by 10-min bin:", res["still_share_by_10min"])


if __name__ == "__main__":
    main()
