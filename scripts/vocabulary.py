"""Fine-where-stable vocabulary (SPEC "Resolution selection" D; LABNOTES iteration 5).

    uv run python scripts/vocabulary.py --out ~/ac-out/full --dir ~/ac-out/full/resolution/hmm-vocab/frac1_block300

Needs ac-stability half-models and their ac-level-stability caches (``*_levels.pkl``) in ``--dir``. Rule, fixed
before fitting: K_v = the K with the most states at Jaccard >= 0.6 (mean over seeds; ties to the smaller K); model =
half-model A of the seed with the most such states at K_v; states with J >= 0.6 are kept and every other state is
merged into the kept state with the highest normalised kinematic affinity W_ij / sqrt(W_ii W_jj),
W = Σ_t r_t r_tᵀ over emission-only responsibilities. Writes ``vocabulary.json`` and ``vocabulary_labels.npy``
(per window, 1..V, 0 = unlabelled) into ``--dir``.

Sensitivity checks only (not the pre-registered rule): ``--k-v`` fixes K_v (the seed is still chosen by the rule),
``--model`` fixes the model, and ``--write-to`` puts both outputs in another directory so the run's own vocabulary
stays untouched.

With several animals (a directory of per-animal outputs), each state's record also gets ``concentration`` (the top
animal's usage share over the sum of all animals' shares, usage normalised by each animal's window count; 1/n = even)
and ``top_animal``. A state used mostly by one animal is not shared behaviour (LITERATURE.md §6.4 item 7); reported
only, the rule above doesn't use it.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from accelcluster.dataset import open_dataset
from accelcluster.kinematics import window_kinematics

sys.path.insert(0, str(Path(__file__).parent))
from fine_clusters import jaccard_match  # noqa: E402

KEEP_J = 0.6


def normalised_affinity(r: np.ndarray) -> np.ndarray:
    """W_ij / sqrt(W_ii W_jj) with W = rᵀr over emission-only responsibilities r (windows × states).

    The ratio doesn't change when a column of r is rescaled, so each column is divided by its maximum first. Without
    that, a state whose responsibilities are all tiny underflows to W_ii = 0 and gets an infinite affinity to every
    state, and argmax merges everything into it (SPEC MitoPark amendment 2: an HMM state nothing transitions into has
    stationary probability 0, so its prior in r is ~1e-300)."""
    top = r.max(0)
    if (top == 0).any():
        raise ValueError(f"states {(np.flatnonzero(top == 0) + 1).tolist()} have zero responsibility for every "
                         "window: affinity undefined")
    q = r / top
    W = q.T @ q
    d = np.sqrt(np.diag(W))  # >= 1: every column of q reaches 1
    return W / np.outer(d, d)


def animal_concentration(labels: np.ndarray, mouse: np.ndarray) -> pd.DataFrame:
    """Per label (> 0): ``concentration`` = max over animals of the animal's usage share / sum of the shares, and
    ``top_animal``. Shares are normalised by each animal's labelled window count, so big animals don't dominate."""
    ok = labels > 0
    cnt = pd.crosstab(labels[ok], mouse[ok])
    usage = cnt / cnt.sum(axis=0)
    return pd.DataFrame({"concentration": usage.max(axis=1) / usage.sum(axis=1), "top_animal": usage.idxmax(axis=1)})


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--k-v", type=int, help="sensitivity check: use this K_v instead of the rule's")
    p.add_argument("--model", help="sensitivity check: use this model (e.g. n_states80_seed0) instead of the rule's")
    p.add_argument("--write-to", type=Path, help="where vocabulary.json / vocabulary_labels.npy go (default --dir)")
    a = p.parse_args()
    dst = a.write_to or a.dir
    dst.mkdir(parents=True, exist_ok=True)
    ds = open_dataset(a.out)
    jac, n_keep = {}, {}
    for f in sorted(a.dir.glob("*_A.pkl")):
        base = f.name.removesuffix("_A.pkl")
        lv = {h: pickle.loads((a.dir / f"{base}_{h}_levels.pkl").read_bytes())["labels"] for h in "AB"}
        ok = (lv["A"] > 0) & (lv["B"] > 0)
        jac[base] = jaccard_match(lv["A"][ok], lv["B"][ok])
        n_keep[base] = int((jac[base] >= KEEP_J).sum())
    by_k = pd.Series(n_keep).groupby(lambda b: int(b.split("_")[1].removeprefix("states"))).mean()
    k_v = int(by_k[by_k == by_k.max()].index.min())
    if a.model:
        k_v = int(a.model.split("_")[1].removeprefix("states"))
    elif a.k_v:
        k_v = a.k_v
    model = a.model or max((b for b in n_keep if b.startswith(f"n_states{k_v}_")), key=lambda b: (n_keep[b], b))
    m = pickle.loads((a.dir / f"{model}_A.pkl").read_bytes())
    lab = pickle.loads((a.dir / f"{model}_A_levels.pkl").read_bytes())["labels"]
    A = normalised_affinity(m.responsibilities(ds))
    K = A.shape[0]
    j = jac[model].reindex(range(1, K + 1)).fillna(0.0).to_numpy()  # states never used in A get J = 0
    kept = np.flatnonzero(j >= KEEP_J)
    target = np.where(j >= KEEP_J, np.arange(K), kept[np.argmax(A[:, kept], axis=1)])
    vocab_id = {s: i + 1 for i, s in enumerate(kept)}  # 1..V in state order
    lut = np.concatenate([[0], [vocab_id[t] for t in target]])
    vlab = lut[lab]
    np.save(dst / "vocabulary_labels.npy", vlab)
    kin = window_kinematics(ds).assign(v=vlab)
    prof = kin[kin.v > 0].groupby("v").agg(
        usage=("pitch", "size"), pitch=("pitch", "mean"), av2=("av2", "mean"), ah2=("ah2", "mean"),
        gyro_y_sd=("gyro_y_sd", "mean"))
    prof["usage"] = prof["usage"] / prof["usage"].sum()
    prof["vertical_share"] = prof["av2"] / (prof["av2"] + prof["ah2"])
    prof["dyn_rms_g"] = np.sqrt(prof["av2"] + prof["ah2"])
    prof["state"] = [int(kept[v - 1]) + 1 for v in prof.index]
    prof["jaccard"] = [float(j[kept[v - 1]]) for v in prof.index]
    prof["merged_states"] = [int((target == kept[v - 1]).sum()) for v in prof.index]
    prof = prof.drop(columns=["av2", "ah2"]).round(3)
    if "mouse" in ds.windows and ds.windows["mouse"].nunique() > 1:
        conc = animal_concentration(vlab, ds.windows["mouse"].to_numpy())
        prof["concentration"] = conc["concentration"].reindex(prof.index).round(3)
        prof["top_animal"] = conc["top_animal"].reindex(prof.index)
    vert = prof[prof.vertical_share > 1 / 3]
    res = {"stable_states_per_K": by_k.round(2).to_dict(),
           "stable_states_per_model": dict(sorted(n_keep.items())), "K_v": k_v, "model": model, "V": len(kept),
           "state_to_vocab": lut[1:].tolist(),  # model state k (1..K) -> vocabulary state; labels other data
           "n_vertical": len(vert),
           "n_concentrated": int((prof["concentration"] > 0.5).sum()) if "concentration" in prof else None,
           "vertical_usage": round(float(vert.usage.sum()), 4),
           "states": prof.reset_index().to_dict("records")}
    (dst / "vocabulary.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k != "states"}, indent=1, default=float))


if __name__ == "__main__":
    main()
