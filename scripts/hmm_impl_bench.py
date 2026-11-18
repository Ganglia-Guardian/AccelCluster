"""Compare hmmlearn's "log" and "scaling" forward-backward for ``hmm_windows``: speed, likelihood and labels.

    python scripts/hmm_impl_bench.py --out <dataset dir> --k 24 64 --seeds 0 1 [--fixed-iters 5] [--jobs 8]

Every (K, seed) is fitted with both implementations from the same initialisation, each fit in its own process and
single-threaded, like a stability-sweep worker. Default: EM to convergence (tol 1e-3, at most --n-iter); reports fit
time, iterations, the final log-likelihood of both models scored with the log implementation, and the ARI between
their window labels. ``--fixed-iters N`` runs exactly N EM iterations (tol -inf) to time an iteration at large K.
A fit that fails or turns non-finite is recorded, not raised. Rows are appended to <out>/bench/hmm_impl.jsonl.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def fit_one(out: str, k: int, seed: int, impl: str, n_iter: int, tol: float) -> dict:
    from threadpoolctl import threadpool_limits

    from accelcluster.dataset import Dataset
    from accelcluster.methods import make_method

    row = {"out": out, "K": k, "seed": seed, "implementation": impl, "n_iter_cap": n_iter, "tol": tol}
    with threadpool_limits(1):
        ds = Dataset(Path(out))
        m = make_method({"method": "hmm_windows", "n_states": k, "kappa": 100.0, "n_iter": n_iter, "tol": tol,
                         "implementation": impl})
        t0 = time.perf_counter()
        try:
            m.fit(ds, seed=seed)
        except Exception as e:  # noqa: BLE001 - record any numerical failure of an implementation
            return {**row, "ok": False, "error": f"{type(e).__name__}: {e}"[:300],
                    "fit_seconds": round(time.perf_counter() - t0, 2)}
        fit_s = time.perf_counter() - t0
        h = m.hmm
        z = m.pca.transform(m.scaler.transform(m._features(ds)))
        order = np.argsort(ds.windows["part_id"].map({p.part_id: i for i, p in enumerate(ds.parts)}).to_numpy(),
                           kind="stable")
        h.implementation = "log"  # score both models the same way
        loglik_log = float(h.score(z[order], m._lengths(ds)))
        labels = m.window_labels(ds)
    finite = bool(np.isfinite(loglik_log) and np.isfinite(h.means_).all() and np.isfinite(h.transmat_).all())
    lab_path = Path(out) / "bench" / "hmm_impl" / f"K{k}_seed{seed}_{impl}_it{n_iter}.npy"
    lab_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(lab_path, labels)
    return {**row, "ok": finite, "fit_seconds": round(fit_s, 2), "n_iter": m.info["n_iter"],
            "seconds_per_iter": round(fit_s / max(m.info["n_iter"], 1), 3), "loglik_log_scored": loglik_log,
            "pca_dims": m.info["pca_dims"], "labels": str(lab_path)}


def main(argv: list[str] | None = None) -> None:
    from sklearn.metrics import adjusted_rand_score

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k", type=int, nargs="+", default=[24])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--n-iter", type=int, default=500)
    ap.add_argument("--fixed-iters", type=int, default=0, help="run exactly this many EM iterations (timing)")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args(argv)
    n_iter, tol = (a.fixed_iters, -np.inf) if a.fixed_iters else (a.n_iter, 1e-3)
    jobs = [(str(a.out), k, s, impl, n_iter, tol) for k in a.k for s in a.seeds for impl in ("log", "scaling")]
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        rows = list(ex.map(fit_one, *zip(*jobs, strict=True)))
    by = {(r["K"], r["seed"], r["implementation"]): r for r in rows}
    log_path = a.out / "bench" / "hmm_impl.jsonl"
    with open(log_path, "a") as f:
        for k in a.k:
            for s in a.seeds:
                lg, sc = by[(k, s, "log")], by[(k, s, "scaling")]
                pair = {"K": k, "seed": s, "fixed_iters": a.fixed_iters, "log": lg, "scaling": sc}
                if lg["ok"] and sc["ok"]:
                    pair["speedup"] = round(lg["seconds_per_iter"] / sc["seconds_per_iter"], 2)
                    pair["loglik_diff"] = sc["loglik_log_scored"] - lg["loglik_log_scored"]
                    pair["ari"] = float(adjusted_rand_score(np.load(lg["labels"]), np.load(sc["labels"])))
                f.write(json.dumps(pair, default=float) + "\n")
                print(f"K{k} seed{s}: log {lg.get('fit_seconds')} s / {lg.get('n_iter')} it, scaling "
                      f"{sc.get('fit_seconds')} s / {sc.get('n_iter')} it (ok {lg['ok']}/{sc['ok']}); "
                      f"speedup per iter {pair.get('speedup')}, loglik diff {pair.get('loglik_diff')}, "
                      f"ARI {pair.get('ari')}" + (f"; scaling error: {sc['error']}" if "error" in sc else ""))


if __name__ == "__main__":
    main()
