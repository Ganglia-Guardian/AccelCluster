"""Clustering quality metrics used by ac-eval / benchmarks (see docs/BENCHMARKS.md).

All metrics are computed under the pipeline's own distance (emd on window histograms) and are
compared against permutation nulls where "good" has no absolute scale.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

from .cluster import stratified_sample
from .distance import emd


def size_stats(labels: np.ndarray, tiny_frac: float = 0.001) -> dict:
    _, counts = np.unique(labels, return_counts=True)
    p = counts / counts.sum()
    return {
        "K": int(len(counts)),
        "K_effective": float(np.exp(-(p * np.log(p)).sum())),  # exp(Shannon entropy) of cluster usage
        "largest_share": float(p.max()),
        "tiny_clusters": int((p < tiny_frac).sum()),  # clusters holding < 0.1% of windows
        "singletons": int((counts == 1).sum()),
    }


def cohesion(T: np.ndarray, labels: np.ndarray, exemplars: np.ndarray) -> dict:
    """Within-cluster emd to exemplar vs exemplar-to-nearest-other-exemplar emd."""
    d_own = np.abs(T - T[exemplars[labels - 1]]).sum(axis=1)
    if len(exemplars) > 1:
        dx = emd(T[exemplars], T[exemplars])
        np.fill_diagonal(dx, np.inf)
        sep = dx.min(axis=1)
    else:
        sep = np.array([np.nan])
    per_cluster = np.array([d_own[labels == k].mean() for k in range(1, len(exemplars) + 1)])
    return {
        "within_emd_mean": float(d_own.mean()),
        "within_emd_median": float(np.median(d_own)),
        "within_emd_sq_sum": float((d_own**2).sum()),  # AP objective (minus preferences)
        "exemplar_sep_median": float(np.median(sep)),
        "cohesion_ratio": float(np.median(per_cluster / sep)) if len(exemplars) > 1 else float("nan"),
    }


def silhouette(T: np.ndarray, labels: np.ndarray, strata: np.ndarray, n: int = 5000, seed: int = 0) -> float:
    idx = stratified_sample(strata, min(n, len(T)), np.random.default_rng(seed))
    if len(np.unique(labels[idx])) < 2:
        return float("nan")
    return float(silhouette_score(emd(T[idx], T[idx]), labels[idx], metric="precomputed"))


def _runs(labels: np.ndarray, strata: np.ndarray) -> np.ndarray:
    change = np.ones(len(labels), dtype=bool)
    change[1:] = (labels[1:] != labels[:-1]) | (strata[1:] != strata[:-1])
    starts = np.flatnonzero(change)
    return np.diff(np.append(starts, len(labels)))


def _entropy_rate(labels: np.ndarray, strata: np.ndarray) -> float:
    """First-order conditional entropy H(X_t+1 | X_t) in bits, transitions within parts only."""
    same = strata[1:] == strata[:-1]
    a, b = labels[:-1][same], labels[1:][same]
    K = int(labels.max()) + 1
    joint = np.zeros((K, K))
    np.add.at(joint, (a, b), 1)
    p = joint / joint.sum()
    pa = p.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.nansum(p * np.log2(np.where(p > 0, p / pa, 1)))
    return float(h)


def temporal(labels: np.ndarray, strata: np.ndarray, n_perm: int = 20, seed: int = 0) -> dict:
    """Bout persistence vs a within-part label-shuffle null (same usage, no temporal order)."""
    rng = np.random.default_rng(seed)
    run = _runs(labels, strata).mean()
    h = _entropy_rate(labels, strata)
    null_run, null_h = [], []
    for _ in range(n_perm):
        sh = labels.copy()
        for s in np.unique(strata):
            m = strata == s
            sh[m] = rng.permutation(sh[m])
        null_run.append(_runs(sh, strata).mean())
        null_h.append(_entropy_rate(sh, strata))
    return {
        "mean_bout_windows": float(run),
        "mean_bout_null": float(np.mean(null_run)),
        "bout_ratio": float(run / np.mean(null_run)),  # > 1: clusters persist in time more than chance
        "entropy_rate_bits": h,
        "entropy_rate_null_bits": float(np.mean(null_h)),
    }


def eta_squared(values: np.ndarray, labels: np.ndarray, n_perm: int = 200, seed: int = 0) -> dict:
    """Variance of an independent per-window signal (e.g. video centroid speed) explained by cluster."""
    ok = np.isfinite(values)
    v, lab = values[ok], labels[ok]

    def eta(lb):
        grand = v.mean()
        _, inv, cnt = np.unique(lb, return_inverse=True, return_counts=True)
        means = np.bincount(inv, weights=v) / cnt
        return float((cnt * (means - grand) ** 2).sum() / ((v - grand) ** 2).sum())

    obs = eta(lab)
    rng = np.random.default_rng(seed)
    null = np.array([eta(rng.permutation(lab)) for _ in range(n_perm)])
    return {"eta2": obs, "eta2_null_mean": float(null.mean()), "eta2_null_p99": float(np.quantile(null, 0.99)),
            "n": int(ok.sum())}


def agreement(a: np.ndarray, b: np.ndarray) -> dict:
    return {"ari": float(adjusted_rand_score(a, b)), "nmi": float(normalized_mutual_info_score(a, b))}


def midrank_pct(ref_values: np.ndarray, ref_keys: np.ndarray, query: np.ndarray, query_keys: np.ndarray,
                min_n: int = 20) -> np.ndarray:
    """Mid-rank percentile of each query value among the reference values with the same key (0.5 = typical).
    NaN where that key has fewer than ``min_n`` reference values."""
    out = np.full(len(query), np.nan)
    order = np.lexsort((ref_values, ref_keys))
    rk, rv = ref_keys[order], ref_values[order]
    ukeys, start, count = np.unique(rk, return_index=True, return_counts=True)
    if not len(ukeys):
        return out
    pos = np.searchsorted(ukeys, query_keys)
    found = (pos < len(ukeys)) & (ukeys[np.clip(pos, 0, len(ukeys) - 1)] == query_keys)
    for j in np.unique(pos[found]):
        if count[j] < min_n:
            continue
        ref = rv[start[j]:start[j] + count[j]]
        m = found & (pos == j)
        q = query[m]
        out[m] = (np.searchsorted(ref, q, "left") + np.searchsorted(ref, q, "right")) / (2 * len(ref))
    return out


def boundary_alignment(dv: np.ndarray, prev: np.ndarray, nxt: np.ndarray, session: np.ndarray,
                       stratum: np.ndarray) -> dict:
    """Do label changes fall where an independent signal changes? (keypoint-MoSeq's changepoint check, Weinreb 2024.)

    One row per boundary between adjacent grid steps: ``dv`` = change of the independent signal across it (e.g. video
    centroid velocity), ``prev``/``nxt`` = labels on either side (> 0). A transition is ``prev != nxt``. Each
    transition's ``dv`` is ranked among the non-transition boundaries of the same ``session`` (``pct_session``), and of
    the same ``stratum`` (e.g. arena) and the same label on either side (``pct_state``, mean of the two sides, so
    states that are simply faster or more variable don't count). 0.5 = transitions are no different from boundaries
    inside a state; 1 = every transition beats every within-state boundary."""
    ok = np.isfinite(dv) & (prev > 0) & (nxt > 0)
    dv, prev, nxt, session, stratum = dv[ok], prev[ok], nxt[ok], session[ok], stratum[ok]
    chg = prev != nxt
    if not chg.any() or chg.all():
        return {"pct_session": float("nan"), "pct_state": float("nan"), "pct_state_coverage": 0.0,
                "transition_share": float(chg.mean()) if len(chg) else float("nan"), "n_boundaries": int(len(dv))}
    p_sess = midrank_pct(dv[~chg], session[~chg], dv[chg], session[chg])
    _, st = np.unique(stratum, return_inverse=True)
    big = int(max(prev.max(), nxt.max())) + 1
    key = st.astype(np.int64) * big
    ref_k = (key + prev)[~chg]
    p_state = 0.5 * (midrank_pct(dv[~chg], ref_k, dv[chg], (key + prev)[chg])
                     + midrank_pct(dv[~chg], ref_k, dv[chg], (key + nxt)[chg]))
    return {"pct_session": float(np.nanmean(p_sess)), "pct_state": float(np.nanmean(p_state))
            if np.isfinite(p_state).any() else float("nan"),
            "pct_state_coverage": float(np.isfinite(p_state).mean()), "transition_share": float(chg.mean()),
            "n_boundaries": int(len(dv))}
