"""Method-agnostic evaluation on the 0.3 s frame grid (docs/BENCHMARKS.md).

Input: {part_id: labels per video frame} from any method. All metrics use the grid
``labels[::GRID_FRAMES]`` per part, unlabelled (0) steps excluded.

Sensitivity (positive control for detecting group/condition differences): each part is cut into
chunks of ``chunk_s`` seconds; each chunk becomes a usage vector (share of time per cluster).
- ``js_ratio``: mean Jensen-Shannon distance between chunks of *different arenas* ÷ between chunks of
  the *same part*. > 1 means the behaviour space separates arenas beyond within-session variation.
- ``session_bal_acc``: logistic regression on CLR-transformed usage, trained on the first half of every
  part and tested on the second half (and vice versa); balanced accuracy at naming the part, vs a
  chunk-permutation null. High = the behaviour space captures stable between-session differences beyond
  within-session noise.
  Arena-level classification is *not* reported: with one mouse every arena is one or two sessions, so a
  classifier can learn session identity and any arena labelling is learnable (measured: permutation
  null p95 = 0.89 on synthetic data). With several animals, use leave-animal-out CV on arena/genotype.

Boundaries (``boundary_alignment``): do label changes coincide with changes in whole-body movement seen on video?
``pct_state`` = 0.5 means transitions are no different from boundaries inside a state (``metrics.boundary_alignment``).
The centroid sees translation only, so head or posture changes in place are missed: a lower bound.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import jensenshannon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

from . import metrics
from .dataset import FPS, GRID_FRAMES, Dataset


def grid(ds: Dataset, frames: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {p.part_id: frames[p.part_id][::GRID_FRAMES] for p in ds.parts}


def _grid_speed(ds: Dataset, raw: bool = False) -> dict[str, np.ndarray]:
    """Video centroid speed (px/s) over each 0.3 s grid step; NaN if no tracking. Uses the cleaned track
    (``Part.centroid``, tracker jumps removed) unless ``raw``, which reproduces results before 2026-11-17."""
    out = {}
    for p in ds.parts:
        n = len(p.frame_t[::GRID_FRAMES])
        c = p.centroid_raw if raw else p.centroid
        if c is None:
            out[p.part_id] = np.full(n, np.nan)
            continue
        idx = np.arange(n) * GRID_FRAMES
        nxt = np.minimum(idx + GRID_FRAMES, len(c) - 1)
        out[p.part_id] = np.hypot(*(c[nxt] - c[idx]).T) / (GRID_FRAMES / FPS)
    return out


def _grid_velocity(ds: Dataset, sigma: float = 2.0) -> dict[str, np.ndarray]:
    """Mean video centroid velocity vector (px/s, [n, 2]) over each 0.3 s grid step, from the cleaned track smoothed
    with a Gaussian (σ in frames); NaN where the position is unknown."""
    from scipy.ndimage import gaussian_filter1d

    out = {}
    for p in ds.parts:
        n = len(p.frame_t[::GRID_FRAMES])
        c = p.centroid
        if c is None or len(c) < 2:
            out[p.part_id] = np.full((n, 2), np.nan)
            continue
        xs = gaussian_filter1d(c, sigma, axis=0, mode="nearest")  # NaN spreads over the kernel: unknown stays unknown
        a = np.minimum(np.arange(n) * GRID_FRAMES, len(xs) - 1)
        b = np.minimum(a + GRID_FRAMES - 1, len(xs) - 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[p.part_id] = np.where((b > a)[:, None], (xs[b] - xs[a]) / ((b - a)[:, None] / FPS), np.nan)
    return out


def boundary_alignment(ds: Dataset, g: dict[str, np.ndarray]) -> dict:
    """``metrics.boundary_alignment`` on the grid: signal = change of the video centroid velocity vector across each
    boundary, sessions = parts, strata = arenas. Includes the transitions per minute and the median run (grid steps)."""
    vel = _grid_velocity(ds)
    cols: dict[str, list] = {k: [] for k in ("dv", "prev", "nxt", "session", "stratum")}
    arenas = {a: i for i, a in enumerate(sorted({p.arena for p in ds.parts}))}
    for i, p in enumerate(ds.parts):
        lab, v = g[p.part_id], vel[p.part_id][:len(g[p.part_id])]
        if len(lab) < 2 or len(v) < len(lab):
            continue
        cols["dv"].append(np.hypot(*(v[1:] - v[:-1]).T))
        cols["prev"].append(lab[:-1])
        cols["nxt"].append(lab[1:])
        cols["session"].append(np.full(len(lab) - 1, i))
        cols["stratum"].append(np.full(len(lab) - 1, arenas[p.arena]))
    if not cols["dv"]:
        return {"pct_session": float("nan"), "pct_state": float("nan"), "n_boundaries": 0}
    c = {k: np.concatenate(x) for k, x in cols.items()}
    out = metrics.boundary_alignment(c["dv"], c["prev"], c["nxt"], c["session"], c["stratum"])
    both = (c["prev"] > 0) & (c["nxt"] > 0)
    minutes = both.sum() * GRID_FRAMES / FPS / 60
    out["transitions_per_min"] = float((c["prev"][both] != c["nxt"][both]).sum() / minutes)
    return out


def _usage(lab: np.ndarray, K: int) -> np.ndarray:
    return np.bincount(lab, minlength=K + 1)[1:].astype(float)


def _clr(u: np.ndarray, pseudo: float = 0.5) -> np.ndarray:
    lu = np.log(u + pseudo)
    return lu - lu.mean(axis=1, keepdims=True)


def sensitivity(ds: Dataset, g: dict[str, np.ndarray], K: int, chunk_s: float = 30.0, n_perm: int = 200,
                seed: int = 0) -> dict:
    steps = int(round(chunk_s * FPS / GRID_FRAMES))
    U, arena, part, half = [], [], [], []
    for p in ds.parts:
        lab = g[p.part_id]
        n_chunks = len(lab) // steps
        for c in range(n_chunks):
            seg = lab[c * steps : (c + 1) * steps]
            seg = seg[seg > 0]
            if len(seg) < steps // 2:  # mostly unlabelled (data loss)
                continue
            U.append(_usage(seg, K) / len(seg))
            arena.append(p.arena)
            part.append(p.part_id)
            half.append(int(c >= n_chunks / 2))
    U, arena, part, half = np.array(U), np.array(arena), np.array(part), np.array(half)
    out: dict = {"n_chunks": int(len(U)), "chunk_s": chunk_s, "n_arenas": int(len(set(arena)))}
    if len(U) < 4 or len(set(arena)) < 2:
        return out

    D = np.array([[jensenshannon(a, b) for b in U] for a in U])
    iu = np.triu_indices(len(U), k=1)
    same_part = (part[:, None] == part[None, :])[iu]
    diff_arena = (arena[:, None] != arena[None, :])[iu]
    d = np.nan_to_num(D[iu])
    out["js_within_part"] = float(d[same_part].mean())
    out["js_between_arena"] = float(d[diff_arena].mean())
    out["js_ratio"] = float(d[diff_arena].mean() / d[same_part].mean())

    X = _clr(U * steps)

    def cv_pred(y: np.ndarray) -> np.ndarray | None:
        preds = np.empty(len(y), dtype=object)
        for h in (0, 1):
            tr, te = half != h, half == h
            if len(set(y[tr])) < 2:
                return None
            clf = LogisticRegression(max_iter=2000, C=1.0).fit(X[tr], y[tr])
            preds[te] = clf.predict(X[te])
        return preds.astype(str)

    def cv_acc(y: np.ndarray) -> float:
        p = cv_pred(y)
        return float("nan") if p is None else float(balanced_accuracy_score(y, p))

    pred = cv_pred(part)
    out["session_bal_acc"] = float("nan") if pred is None else float(balanced_accuracy_score(part, pred))
    rng = np.random.default_rng(seed)
    if pred is not None:
        # 95% CI: bootstrap test chunks within each part (stratified), predictions held fixed. Chunks within a
        # part are autocorrelated, so this is a lower bound on the uncertainty; compare methods with the
        # paired version (``paired_bootstrap``) on the same chunks.
        out["session_correct"] = (pred == part).astype(int).tolist()
        out["session_part"] = part.tolist()
        brng = np.random.default_rng([seed, 1])  # separate stream: the permutation null stays as before
        idx_by_part = [np.flatnonzero(part == p) for p in np.unique(part)]
        boot = [balanced_accuracy_score(part[ii], pred[ii]) for ii in
                (np.concatenate([brng.choice(ix, len(ix)) for ix in idx_by_part]) for _ in range(1000))]
        out["session_bal_acc_ci95"] = [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]
    null = np.array([cv_acc(rng.permutation(part)) for _ in range(n_perm)])
    out["session_bal_acc_chance"] = 1.0 / len(set(part))
    if n_perm == 0:
        return out
    out["session_bal_acc_null_p95"] = float(np.nanquantile(null, 0.95))
    out["session_bal_acc_p"] = float((np.sum(null >= out["session_bal_acc"]) + 1) / (len(null) + 1))
    return out


def paired_bootstrap(sens_a: dict, sens_b: dict, n_boot: int = 2000, seed: int = 0) -> dict:
    """Difference in session balanced accuracy (b − a) with a 95% CI, resampling the *same* chunks for both.

    Balanced accuracy = mean over parts of the share of that part's chunks named correctly, so it is
    recomputed from the per-chunk ``session_correct`` vectors saved by ``sensitivity``.
    """
    part = np.array(sens_a["session_part"])
    if list(part) != list(sens_b["session_part"]):
        raise ValueError("methods were evaluated on different chunks")
    ca, cb = np.array(sens_a["session_correct"]), np.array(sens_b["session_correct"])
    idx = [np.flatnonzero(part == p) for p in np.unique(part)]

    def bal(c: np.ndarray, ii: list[np.ndarray]) -> float:
        return float(np.mean([c[i].mean() for i in ii]))

    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        ii = [rng.choice(i, len(i)) for i in idx]
        diffs.append(bal(cb, ii) - bal(ca, ii))
    diffs = np.array(diffs)
    return {"diff": bal(cb, idx) - bal(ca, idx), "ci95": [float(np.quantile(diffs, 0.025)),
            float(np.quantile(diffs, 0.975))], "p_b_not_better": float((np.sum(diffs <= 0) + 1) / (n_boot + 1))}


def evaluate(ds: Dataset, frames: dict[str, np.ndarray], *, chunk_s: float = 30.0, seed: int = 0) -> dict:
    g = grid(ds, frames)
    lab = np.concatenate([g[p.part_id] for p in ds.parts])
    strata = np.concatenate([[i] * len(g[p.part_id]) for i, p in enumerate(ds.parts)])
    speed = np.concatenate(list(_grid_speed(ds).values()))
    ok = lab > 0
    K = int(lab.max())
    return {
        "coverage": float(ok.mean()),
        "size": metrics.size_stats(lab[ok]),
        "temporal": metrics.temporal(lab[ok], strata[ok]),
        "centroid_speed": metrics.eta_squared(speed[ok], lab[ok]),
        "boundaries": boundary_alignment(ds, g),
        "sensitivity": sensitivity(ds, g, K, chunk_s=chunk_s, seed=seed),
    }


def agreement(ds: Dataset, a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> dict:
    """ARI/NMI between two methods' labels on the shared grid (steps labelled by both)."""
    ga, gb = grid(ds, a), grid(ds, b)
    la = np.concatenate([ga[p.part_id] for p in ds.parts])
    lb = np.concatenate([gb[p.part_id] for p in ds.parts])
    ok = (la > 0) & (lb > 0)
    return metrics.agreement(la[ok], lb[ok])
