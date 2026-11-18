"""Cross-animal level stability: do the coarse levels reproduce when the vocabulary is fitted on different animals?

    python scripts/animal_split_levels.py --root /work/ac-out/wt1/legacy-animal --k 16 24 32 --splits 3 --jobs 12
    ac-level-stability --out /work/ac-out/wt1/legacy-animal --dir /work/ac-out/wt1/legacy-animal/resolution/animal-split

``ac-stability``'s split-half protocol (LABNOTES iteration 3), except the halves are two disjoint sets of animals
(seeded permutation per split), each fitted on a random 25% of its 5-min blocks. Both half-models label every window
of every animal. Files follow ac-stability's layout (``n_states{K}_seed{s}_{A,B}.pkl/.json``), so
``ac-level-stability`` (Markov-stability grouping of each half-model, ARI per group count, 1-SE rule) runs unchanged
on the cohort directory.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

BLOCK_FRAC = 0.25


def fit_half(root: str, k: int, split: int, half: str, path: str) -> dict:
    from threadpoolctl import threadpool_limits

    from accelcluster.dataset import open_dataset
    from accelcluster.methods import make_method
    from accelcluster.resolution import SubsetDataset, block_ids

    with threadpool_limits(1):
        ds = open_dataset(root)
        w = ds.windows
        mice = np.array(sorted(w["mouse"].unique()))
        perm = np.random.default_rng(200 + split).permutation(mice)
        members = perm[: len(mice) // 2] if half == "A" else perm[len(mice) // 2:]
        blk, gid = block_ids(ds)
        eligible = np.unique(gid[w["mouse"].isin(members).to_numpy()])
        rng = np.random.default_rng(1000 + 10 * split + (half == "B"))
        chosen = rng.choice(eligible, size=max(1, int(round(BLOCK_FRAC * len(eligible)))), replace=False)
        mask = np.isin(gid, chosen)
        seq = w["part_id"].astype(str).to_numpy() + "#" + blk.astype(str)
        m = make_method({"method": "hmm_windows", "n_states": k, "kappa": 100.0, "n_init": 2, "n_iter": 500})
        t0 = time.perf_counter()
        m.fit(SubsetDataset(ds, mask, seq), seed=split)
        info = {"fit_seconds": round(time.perf_counter() - t0, 1), "n_windows": int(mask.sum()),
                "mice": sorted(members.tolist()), "method_info": m.info}
    Path(path + ".pkl").write_bytes(pickle.dumps(m))
    Path(path + ".json").write_text(json.dumps(info, default=float))
    return info


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, required=True, help="directory of per-animal ac-windows outputs")
    ap.add_argument("--k", type=int, nargs="+", default=[16, 24, 32])
    ap.add_argument("--splits", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args(argv)
    d = a.root / "resolution" / "animal-split"
    d.mkdir(parents=True, exist_ok=True)
    jobs = [(str(a.root), k, s, h, str(d / f"n_states{k}_seed{s}_{h}"))
            for k in a.k for s in range(a.splits) for h in "AB" if not (d / f"n_states{k}_seed{s}_{h}.pkl").exists()]
    print(f"{len(jobs)} half-model fits in {d}", flush=True)
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for j, info in zip(jobs, ex.map(fit_half, *zip(*jobs, strict=True)), strict=True):
            print(f"done K{j[1]} split{j[2]} {j[3]}: fit {info['fit_seconds']} s on {info['n_windows']} windows",
                  flush=True)


if __name__ == "__main__":
    main()
