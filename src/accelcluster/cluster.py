"""Affinity propagation: exact (MATLAB-equivalent) and sampled CLARA-style (DEV-003).

MATLAB (runDistanceSim degen=100 → apclusterSparse) passes only the strict lower triangle of the
similarity matrix, i.e. point i may only choose exemplar j < i (DEV-007). ``matlab_lower_triangle``
reproduces that for parity tests by setting the excluded pairs to a large negative similarity, which
is equivalent to their absence in the sparse algorithm (similarities here are in [-1, 0]).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from sklearn.cluster import affinity_propagation
from sklearn.metrics import adjusted_rand_score

from .distance import emd, similarity

ABSENT = -1e10


def ap_exact(
    S: np.ndarray,
    preference: float | None = None,
    *,
    matlab_lower_triangle: bool = False,
    damping: float = 0.9,
    max_iter: int = 1000,
    convergence_iter: int = 100,
    random_state: int = 0,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Returns (exemplar index per point, exemplar indices, iterations). Preference default = min off-diagonal."""
    S = np.array(S, dtype=np.float64, copy=True)
    n = len(S)
    off = ~np.eye(n, dtype=bool)
    if matlab_lower_triangle:
        off = np.tril(off, k=-1)
        S[np.triu(np.ones((n, n), dtype=bool), k=1)] = ABSENT
    if preference is None:
        preference = float(S[off].min())
    centers, labels, n_iter = affinity_propagation(
        S, preference=preference, damping=damping, max_iter=max_iter,
        convergence_iter=convergence_iter, random_state=random_state, return_n_iter=True,
    )
    return centers[labels], centers, int(n_iter)


def relabel(exemplar_of: np.ndarray) -> np.ndarray:
    """runClusterRelabeling: clusters numbered 1..K in order of exemplar index."""
    _, inv = np.unique(exemplar_of, return_inverse=True)
    return inv + 1


def assign(T: np.ndarray, T_ex: np.ndarray, chunk: int = 50_000) -> tuple[np.ndarray, np.ndarray]:
    """Nearest exemplar under emd for every row of T. Returns (index into T_ex, emd)."""
    lab = np.empty(len(T), dtype=np.int64)
    dist = np.empty(len(T))
    for i in range(0, len(T), chunk):
        d = emd(T[i : i + chunk], T_ex)
        lab[i : i + chunk] = d.argmin(axis=1)
        dist[i : i + chunk] = d[np.arange(len(d)), lab[i : i + chunk]]
    return lab, dist


def stratified_sample(strata: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Proportional allocation across strata (recording parts), without replacement."""
    ids, counts = np.unique(strata, return_counts=True)
    alloc = np.floor(counts / counts.sum() * n).astype(int)
    alloc[np.argsort(-(counts / counts.sum() * n - alloc))[: n - alloc.sum()]] += 1
    out = [rng.choice(np.flatnonzero(strata == s), size=min(a, c), replace=False)
           for s, a, c in zip(ids, alloc, counts, strict=True)]
    return np.sort(np.concatenate(out))


@dataclass
class ClaraResult:
    labels: np.ndarray  # 1..K per window
    exemplars: np.ndarray  # global window index of each cluster's exemplar (cluster k -> exemplars[k-1])
    cost: float  # sum of emd^2 to assigned exemplar (= -net similarity without preferences)
    draws: list[dict] = field(default_factory=list)
    stability_ari: list[float] = field(default_factory=list)


def clara_ap(
    T: np.ndarray, strata: np.ndarray, *, n_sample: int, n_draws: int = 5, seed: int = 0,
    preference: str = "sample_min", **ap_kw
) -> ClaraResult:
    """preference: "sample_min" = MATLAB rule applied to the sample (min similarity);
    "scaled" = sample min × n/N. AP maximises Σ_i s(i, e(i)) + p·K; on a fraction f = n/N of the
    data the similarity sum shrinks by f while the per-exemplar term does not, so p·f keeps the
    trade-off of the full-data objective (DEV-003)."""
    rng = np.random.default_rng(seed)
    best: tuple[float, np.ndarray, np.ndarray] | None = None
    assignments = []
    draws = []
    for d in range(n_draws):
        t0 = time.perf_counter()
        idx = stratified_sample(strata, n_sample, rng) if n_sample < len(T) else np.arange(len(T))
        S = similarity(T[idx], T[idx])
        p = float(S[~np.eye(len(idx), dtype=bool)].min())
        if preference == "scaled":
            p *= len(idx) / len(T)
        _, centers, n_iter = ap_exact(S, preference=p, random_state=seed + d, **ap_kw)
        ex = idx[centers]
        lab, dist = assign(T, T[ex])
        cost = float(np.sum(dist**2))
        assignments.append(lab)
        draws.append({"draw": d, "K": len(ex), "cost": cost, "ap_iter": n_iter, "preference": p,
                      "seconds": round(time.perf_counter() - t0, 2)})
        if best is None or cost < best[0]:
            best = (cost, lab, ex)
    assert best is not None
    cost, lab, ex = best
    order = np.argsort(ex)  # number clusters by exemplar position, as relabel() does
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    aris = [float(adjusted_rand_score(assignments[i], assignments[j]))
            for i in range(n_draws) for j in range(i + 1, n_draws)]
    return ClaraResult(rank[lab] + 1, ex[order], cost, draws, aris)
