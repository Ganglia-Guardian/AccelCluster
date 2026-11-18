"""Mounting normalisation test (LABNOTES 4i; readouts and decision rule fixed there before any fit).

    python scripts/mounting_test.py --variant legacy=/work/ac-out/wt1/legacy --variant legacy-animal=... \
        --out /work/ac-out/wt1/mounting_test.json [--jobs 12]

Each variant directory holds one ac-windows output per animal. Readouts per variant:
- F: leave-one-animal-out (LOAO) arena classification from 30 s chunks of mean window histograms (log), no clustering.
- V: the same from 30 s chunk usage (CLR) of one hmm_windows vocabulary (K24, kappa 100, 2 inits, scaling) fitted on
  a random 25% of the 5-min blocks of all animals.
- A: animal-split reproducibility: vocabularies fitted on two disjoint halves of the animals (25% of each half's
  blocks; 3 random splits), ARI between their labels of all windows.
Classification: standardised features, multinomial logistic regression; per held-out animal, balanced accuracy over
the arenas it has; reported as mean ± SE over animals (and pooled balanced accuracy).
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ARENAS = ("3d_low", "3d_mid", "3d_high", "open", "restricted")
CHUNK_S, BLOCK_FRAC, K = 30.0, 0.25, 24


def _dirs(root: str) -> list[Path]:
    return sorted(p for p in Path(root).iterdir() if (p / "windows.parquet").exists())


def chunks(ds) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(chunk id per window, arena per chunk, mouse per chunk); chunks never span parts."""
    import pandas as pd

    from accelcluster.dataset import arena_of

    w = ds.windows
    t0 = w.groupby("part_id")["t_start"].transform("min").to_numpy()
    key = w["part_id"].astype(str).to_numpy() + "#" + np.floor((w["t_start"].to_numpy() - t0) / CHUNK_S).astype(str)
    cid, uniq = pd.factorize(key)
    first = pd.Series(np.arange(len(w))).groupby(cid).first().to_numpy()
    rec = w["recording"].to_numpy()[first]
    return cid, np.array([arena_of(r) for r in rec]), w["mouse"].to_numpy()[first]


def loao(x: np.ndarray, arena: np.ndarray, mouse: np.ndarray) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    ok = np.isin(arena, ARENAS)
    x, arena, mouse = x[ok], arena[ok], mouse[ok]
    pred = np.empty(len(arena), dtype=object)
    per = {}
    for m in np.unique(mouse):
        te = mouse == m
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0)).fit(x[~te], arena[~te])
        pred[te] = clf.predict(x[te])
        per[str(m)] = float(balanced_accuracy_score(arena[te], pred[te]))
    v = np.array(list(per.values()))
    return {"mean": float(v.mean()), "se": float(v.std(ddof=1) / np.sqrt(len(v))), "per_animal": per,
            "pooled": float(balanced_accuracy_score(arena, pred.astype(str))), "n_chunks": int(len(arena))}


def fit_job(variant: str, root: str, mice: list[str] | None, seed: int, path: str, k: int = K,
            frac: float = BLOCK_FRAC) -> dict:
    from threadpoolctl import threadpool_limits

    from accelcluster.dataset import CohortDataset
    from accelcluster.methods import make_method
    from accelcluster.resolution import SubsetDataset, block_ids

    with threadpool_limits(1):
        ds = CohortDataset(_dirs(root))
        blk, gid = block_ids(ds)
        w = ds.windows
        rng = np.random.default_rng(seed)
        eligible = np.unique(gid[w["mouse"].isin(mice).to_numpy()]) if mice else np.unique(gid)
        chosen = rng.choice(eligible, size=max(1, int(round(frac * len(eligible)))), replace=False)
        mask = np.isin(gid, chosen)
        seq = w["part_id"].astype(str).to_numpy() + "#" + blk.astype(str)
        m = make_method({"method": "hmm_windows", "n_states": k, "kappa": 100.0, "n_init": 2, "n_iter": 500})
        t0 = time.perf_counter()
        m.fit(SubsetDataset(ds, mask, seq), seed=seed)
        fit_s = time.perf_counter() - t0
        labels = m.window_labels(ds)
    np.save(path, labels)
    return {"variant": variant, "mice": mice, "seed": seed, "fit_seconds": round(fit_s, 1), "n_fit": int(mask.sum()),
            "labels": path, **{k: m.info[k] for k in ("n_iter", "loglik", "pca_dims")}}


def main(argv: list[str] | None = None) -> None:
    from sklearn.metrics import adjusted_rand_score

    from accelcluster.dataset import CohortDataset

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--variant", action="append", required=True, metavar="NAME=DIR")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--splits", type=int, default=3)
    ap.add_argument("--k", type=int, default=K, help="HMM states (pre-registered: 24)")
    ap.add_argument("--frac", type=float, default=BLOCK_FRAC, help="share of 5-min blocks fitted (prereg. 0.25)")
    a = ap.parse_args(argv)
    variants = dict(v.split("=", 1) for v in a.variant)
    lab_dir = a.out.parent / "mounting_test_labels"
    lab_dir.mkdir(parents=True, exist_ok=True)
    res: dict = {"rule": "LABNOTES 4i", "variants": {}}
    mice = sorted({d.name for d in _dirs(next(iter(variants.values())))})
    jobs = []
    for name, root in variants.items():
        jobs.append((name, root, None, 0, str(lab_dir / f"{name}_all.npy"), a.k, a.frac))
        for s in range(a.splits):
            perm = np.random.default_rng(100 + s).permutation(mice)
            for h, half in enumerate((perm[: len(mice) // 2], perm[len(mice) // 2:])):
                jobs.append((name, root, sorted(half.tolist()), s, str(lab_dir / f"{name}_split{s}_{'AB'[h]}.npy"),
                             a.k, a.frac))
    print(f"{len(jobs)} HMM fits, {a.jobs} workers", flush=True)
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        fits = list(ex.map(fit_job, *zip(*jobs, strict=True)))
    for name, root in variants.items():
        ds = CohortDataset(_dirs(root))
        cid, arena, mouse = chunks(ds)
        n = np.bincount(cid)
        h = np.vstack([np.load(d.out / "hist.npy") for d in ds.members])
        x_f = np.log(np.vstack([np.bincount(cid, weights=h[:, j]) for j in range(h.shape[1])]).T / n[:, None] + 1e-3)
        lab = np.load(lab_dir / f"{name}_all.npy")
        u = np.zeros((len(n), a.k))
        np.add.at(u, (cid, lab - 1), 1)
        x_v = np.log(u + 0.5) - np.log(u + 0.5).mean(1, keepdims=True)
        keep = n >= int(CHUNK_S / 0.3) // 2
        aris = []
        for s in range(a.splits):
            la, lb = (np.load(lab_dir / f"{name}_split{s}_{h_}.npy") for h_ in "AB")
            aris.append(float(adjusted_rand_score(la, lb)))
        res["variants"][name] = {
            "F": loao(x_f[keep], arena[keep], mouse[keep]), "V": loao(x_v[keep], arena[keep], mouse[keep]),
            "A": {"mean": float(np.mean(aris)), "se": float(np.std(aris, ddof=1) / np.sqrt(len(aris))),
                  "per_split": aris},
            "fits": [f for f in fits if f["variant"] == name]}
        r = res["variants"][name]
        print(f"{name:18s} F {r['F']['mean']:.3f} ± {r['F']['se']:.3f} (pooled {r['F']['pooled']:.3f})  "
              f"V {r['V']['mean']:.3f} ± {r['V']['se']:.3f} (pooled {r['V']['pooled']:.3f})  "
              f"A {r['A']['mean']:.3f} ± {r['A']['se']:.3f}", flush=True)
    res["decision"] = decide(res["variants"])
    print("decision (LABNOTES 4i rule):", json.dumps(res["decision"]), flush=True)
    a.out.write_text(json.dumps(res, indent=1, default=float))


def decide(v: dict, base: str = "legacy") -> dict:
    """Pre-registered rule (LABNOTES 4i): a variant beats ``base`` if it raises F and V by more than 1 SE each (SE of
    the per-animal paired difference) and doesn't lower A by more than 1 SE (SE of the base's split ARIs). Among
    passing variants the one with the higher V wins; else ``base``."""
    out: dict = {"base": base, "comparisons": {}}
    passing = []
    for name, r in v.items():
        if name == base:
            continue
        c: dict = {}
        for key in ("F", "V"):
            pa, pb = r[key]["per_animal"], v[base][key]["per_animal"]
            d = np.array([pa[m] - pb[m] for m in pa if m in pb])
            se = float(d.std(ddof=1) / np.sqrt(len(d)))
            c[key] = {"diff": float(d.mean()), "se": se, "pass": bool(d.mean() > se)}
        c["A"] = {"diff": r["A"]["mean"] - v[base]["A"]["mean"], "se": v[base]["A"]["se"],
                  "pass": bool(r["A"]["mean"] - v[base]["A"]["mean"] > -v[base]["A"]["se"])}
        c["pass"] = all(c[x]["pass"] for x in ("F", "V", "A"))
        out["comparisons"][name] = c
        if c["pass"]:
            passing.append(name)
    out["winner"] = max(passing, key=lambda n: v[n]["V"]["mean"]) if passing else base
    return out


if __name__ == "__main__":
    main()
