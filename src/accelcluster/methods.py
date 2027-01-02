"""Behaviour segmentation methods behind one interface.

    m = make_method(config)         # config["method"] selects the class
    m.fit(dataset, seed)            # learn a shared vocabulary from (a sample of) all parts
    frames = m.label(dataset)       # {part_id: int labels per video frame, 0 = unlabelled}
    w = m.window_labels(dataset)    # int label per window (1..K), aligned with dataset.windows

``label`` must work on a dataset the method was not fitted on (held-out animals/sessions),
so every method keeps an explicit model (exemplars, HMM parameters, classifier, ...).
Add a method: subclass ``Method``, implement ``fit`` and ``window_labels`` (or ``label`` for methods with their
own time grid), register it in ``METHODS``.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from .cluster import ap_exact, assign, clara_ap
from .dataset import Dataset
from .distance import similarity


class Method:
    name: ClassVar[str]

    def __init__(self, **cfg):
        self.cfg = cfg
        self.info: dict = {}

    def fit(self, ds: Dataset, seed: int = 0) -> None:
        raise NotImplementedError

    def window_labels(self, ds: Dataset) -> np.ndarray:
        """Int label 1..K per window, rows aligned with ``ds.windows``."""
        raise NotImplementedError

    def label(self, ds: Dataset) -> dict[str, np.ndarray]:
        return ds.windows_to_frames(self.window_labels(ds))


class _ExemplarMethod(Method):
    """Window histograms + emd; labels = nearest exemplar (1..K, ordered by exemplar position)."""

    exemplar_cdf: np.ndarray

    def window_labels(self, ds: Dataset) -> np.ndarray:
        lab, _ = assign(ds.window_cdf, self.exemplar_cdf)
        return lab + 1


class APExact(_ExemplarMethod):
    """Affinity propagation on the full window similarity matrix (O(N^2) memory: small data only).

    cfg: pref_scale (preference = min off-diagonal similarity × pref_scale; 1 = MATLAB rule),
         matlab_lower_triangle (bool, DEV-007).
    """

    name = "ap_exact"

    def fit(self, ds: Dataset, seed: int = 0) -> None:
        T = ds.window_cdf
        S = similarity(T, T)
        pref = float(S[~np.eye(len(S), dtype=bool)].min()) * self.cfg.get("pref_scale", 1.0)
        _, centers, n_iter = ap_exact(S, preference=pref, random_state=seed,
                                      matlab_lower_triangle=self.cfg.get("matlab_lower_triangle", False))
        centers = np.sort(centers)
        self.exemplar_cdf = T[centers]
        self.info = {"K": len(centers), "ap_iter": n_iter, "preference": pref}


class APClara(_ExemplarMethod):
    """Sampled AP + nearest-exemplar assignment (DEV-003). cfg: n_sample, draws, preference."""

    name = "ap_clara"

    def fit(self, ds: Dataset, seed: int = 0) -> None:
        r = clara_ap(ds.window_cdf, ds.windows["part_id"].to_numpy(), n_sample=self.cfg.get("n_sample", 2000),
                     n_draws=self.cfg.get("draws", 5), seed=seed, preference=self.cfg.get("preference", "scaled"))
        self.exemplar_cdf = ds.window_cdf[r.exemplars]
        self.info = {"K": len(r.exemplars), "draws": r.draws, "stability_ari": r.stability_ari}


class APKnn(_ExemplarMethod):
    """Sparse affinity propagation on the k-nearest-neighbour emd graph of all windows (DEV-003's next candidate;
    Frey & Dueck 2007 sparse formulation). Every window stays an exemplar candidate; memory O(N·k).

    cfg: k (neighbours, default 100), pref_scale (preference = estimated min similarity over all pairs × pref_scale;
    1 = MATLAB rule), levels (1, or 2 = exact AP on the level-1 exemplars, MATLAB preference on them × pref2_scale,
    to reach coarse K), pref2_scale, refine (bool, default True: sklearn's exemplar refinement), n_jobs.
    Labels = nearest final exemplar (emd), so held-out data are labelled like the fitted data.
    """

    name = "ap_knn"

    def fit(self, ds: Dataset, seed: int = 0) -> None:
        import time

        from .cluster import ap_sparse, global_min_similarity, knn_graph, refine_exemplars

        T = ds.window_cdf
        k = int(self.cfg.get("k", 100))
        t0 = time.perf_counter()
        nbr, d = knn_graph(T, k, n_jobs=int(self.cfg.get("n_jobs", 4)))
        t_graph = time.perf_counter() - t0
        pref = global_min_similarity(T, seed=seed) * float(self.cfg.get("pref_scale", 1.0))
        ex, n_iter, conv = ap_sparse(nbr, -(d ** 2), pref, random_state=seed)
        k1 = len(ex)
        if self.cfg.get("refine", True):
            ex = refine_exemplars(T, ex, seed=seed)
        info = {"K1": k1, "graph_seconds": round(t_graph, 1), "ap_iter": n_iter, "converged": conv,
                "preference": pref, "k": nbr.shape[1]}
        if int(self.cfg.get("levels", 1)) == 2 and len(ex) > 2:
            S2 = similarity(T[ex], T[ex])
            p2 = float(S2[~np.eye(len(ex), dtype=bool)].min()) * float(self.cfg.get("pref2_scale", 1.0))
            _, centers, it2 = ap_exact(S2, preference=p2, random_state=seed)
            ex = np.sort(ex[centers])
            info.update({"K2": len(ex), "ap2_iter": it2, "preference2": p2})
        self.exemplar_cdf = T[np.sort(ex)]
        self.info = {"K": len(ex), **info}


class HMMWindows(Method):
    """Sticky Gaussian HMM on the window features (candidate 2 in SPEC).

    Features: window CDF vectors without each feature's last (constant) bin, standardised, PCA-whitened
    to ``pca_var`` of variance. Sequences = parts (consecutive windows). Stickiness: Dirichlet prior on
    the transition matrix, ``1 + kappa`` on the diagonal (MAP EM), which favours staying in a state.
    cfg: n_states (granularity knob), kappa, pca_var, n_iter, n_init, tol (EM convergence, default 1e-3),
    implementation ("scaling", the default since 2026-11-17: hmmlearn's faster forward-backward made underflow-safe,
    ``hmm_scaling.NormalizedScalingGaussianHMM``, 2.4-3.4x faster with the same result to rounding; or "log", the
    implementation used for every run before that date; BENCHMARKS.md "log vs scaling").
    """

    name = "hmm_windows"

    def _features(self, ds: Dataset) -> np.ndarray:
        counts = ds.bin_counts
        keep = np.ones(sum(counts), dtype=bool)
        keep[np.cumsum(counts) - 1] = False  # cumulative last bin is constant
        return ds.window_cdf[:, keep]

    def _lengths(self, ds: Dataset) -> list[int]:
        pid = ds.windows["part_id"].to_numpy()
        n = [int((pid == p.part_id).sum()) for p in ds.parts]
        return [k for k in n if k]  # a part can lose every window (data loss, board off)

    def fit(self, ds: Dataset, seed: int = 0) -> None:
        from hmmlearn.hmm import GaussianHMM
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler

        X = self._features(ds)
        self.scaler = StandardScaler().fit(X)
        self.pca = PCA(n_components=self.cfg.get("pca_var", 0.99), whiten=True, random_state=seed).fit(
            self.scaler.transform(X))
        Z = self.pca.transform(self.scaler.transform(X))
        k = self.cfg.get("n_states", 20)
        kappa = self.cfg.get("kappa", 100.0)
        order = np.argsort(ds.windows["part_id"].map({p.part_id: i for i, p in enumerate(ds.parts)}).to_numpy(),
                           kind="stable")
        lengths = self._lengths(ds)
        from .hmm_scaling import StopOnNaNMonitor

        impl = self.cfg.get("implementation", "scaling")
        if impl == "scaling":
            from .hmm_scaling import NormalizedScalingGaussianHMM as hmm_cls
        elif impl == "log":
            hmm_cls = GaussianHMM
        else:
            raise ValueError(f"implementation must be 'log' or 'scaling', got {impl!r}")
        def attempt(cls, kw):
            h = cls(**kw)
            h.monitor_ = StopOnNaNMonitor(h.tol, h.n_iter, h.verbose)
            try:
                h.fit(Z[order], lengths)
                score = float(h.score(Z[order], lengths))
            except ValueError as e:
                if "(got nan)" not in str(e):
                    raise
                score = float("nan")
            return h, score

        # EM finds local optima: n_init restarts from different k-means inits, keep the best log-likelihood.
        # A restart can empty a state (no window left in it: its mean is 0/0 and the whole model turns NaN). Such a
        # restart is discarded and replaced by the next restart seed, so the fit is still the best of n_init valid
        # restarts; a fit where no restart failed uses exactly the seeds it used before this rule (2026-11-18).
        n_init = self.cfg.get("n_init", 1)
        runs, failed = [], []
        fallbacks = 0
        r = 0
        while len(runs) < n_init and r < 3 * n_init:
            kw = {"n_components": k, "covariance_type": "diag", "n_iter": self.cfg.get("n_iter", 200),
                  "random_state": seed * 1000 + r, "transmat_prior": 1.0 + kappa * np.eye(k),
                  "tol": self.cfg.get("tol", 1e-3)}
            r += 1
            try:
                h, score = attempt(hmm_cls, kw)
            except ValueError as e:
                # Scaling can still underflow when a window is plausible only under a state the current transition
                # matrix makes unreachable (transition probability exactly 0). Redo this restart in log space from the
                # same initialisation: exact, only slower.
                if impl != "scaling" or "underflow" not in str(e):
                    raise
                h, score = attempt(lambda **a: GaussianHMM(implementation="log", **a), kw)
                fallbacks += 1
            if not (np.isfinite(score) and all(np.isfinite(getattr(h, a)).all()
                                               for a in ("startprob_", "transmat_", "means_", "covars_"))):
                failed.append(kw["random_state"])
                continue
            mon = h.monitor_  # note: hmmlearn's monitor_.converged is also True when n_iter is exhausted
            runs.append((score, h, int(mon.iter)))
        if not runs:
            raise RuntimeError(f"hmm_windows K{k} seed {seed}: every restart emptied a state ({r} tried)")
        best = max(runs, key=lambda x: x[0])
        self.hmm = best[1]
        self.info = {"K": k, "pca_dims": int(self.pca.n_components_), "n_init": len(runs), "n_iter": best[2],
                     "implementation": impl, "log_fallbacks": fallbacks,
                     "hit_max_iter": best[2] >= self.hmm.n_iter, "loglik": best[0],
                     "restart_logliks": [round(x[0], 1) for x in runs],
                     "restarts_hit_max_iter": sum(x[2] >= self.hmm.n_iter for x in runs),
                     "failed_restarts": len(failed), "failed_restart_seeds": failed}

    def window_labels(self, ds: Dataset) -> np.ndarray:
        Z = self.pca.transform(self.scaler.transform(self._features(ds)))
        order = np.argsort(ds.windows["part_id"].map({p.part_id: i for i, p in enumerate(ds.parts)}).to_numpy(),
                           kind="stable")
        states = np.empty(len(Z), dtype=np.int64)
        states[order] = self.hmm.predict(Z[order], self._lengths(ds))
        return states + 1

    def _emission_terms(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(means, variances, log prior + Gaussian normaliser) per state; π = stationary distribution."""
        h = self.hmm
        mu, var = h.means_, np.diagonal(h.covars_, axis1=1, axis2=2)
        evals, evecs = np.linalg.eig(h.transmat_.T)
        pi = np.abs(np.real(evecs[:, np.argmax(np.real(evals))]))
        log_prior = np.log(pi / pi.sum() + 1e-300) - 0.5 * np.log(2 * np.pi * var).sum(1)
        return mu, var, log_prior

    def responsibilities(self, ds: Dataset, chunk: int = 20_000) -> np.ndarray:
        """Emission-only state posteriors per window (no transitions): p(state | window) ∝ π_k N(z | μ_k, Σ_k),
        with π the stationary distribution of the transition matrix. Rows aligned with ``ds.windows``."""
        Z = self.pca.transform(self.scaler.transform(self._features(ds)))
        mu, var, log_prior = self._emission_terms()
        out = np.empty((len(Z), len(mu)))
        for i in range(0, len(Z), chunk):
            z = Z[i:i + chunk]
            ll = log_prior - 0.5 * (((z[:, None, :] - mu[None]) ** 2) / var[None]).sum(-1)
            ll -= ll.max(1, keepdims=True)
            r = np.exp(ll)
            out[i:i + chunk] = r / r.sum(1, keepdims=True)
        return out

    def emission_scores(self, X: np.ndarray, chunk: int = 50_000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per row of window features X (``_features``): emission-only argmax state (1..K, no transition model), the
        log-likelihood log Σ_k π_k N(z | μ_k, Σ_k) in the whitened PCA space, and the mean squared residual of the
        standardised features outside the PCA space. The log-likelihood drives the likelihood QC flag (``qc.py``)."""
        mu, var, log_prior = self._emission_terms()
        arg = np.empty(len(X), dtype=np.int64)
        ll = np.empty(len(X))
        res = np.empty(len(X))
        for i in range(0, len(X), chunk):
            xs = self.scaler.transform(X[i:i + chunk])
            z = self.pca.transform(xs)
            res[i:i + chunk] = ((xs - self.pca.inverse_transform(z)) ** 2).mean(1)
            lk = log_prior - 0.5 * (((z[:, None, :] - mu[None]) ** 2) / var[None]).sum(-1)
            top = lk.max(1)
            arg[i:i + chunk] = lk.argmax(1) + 1
            ll[i:i + chunk] = top + np.log(np.exp(lk - top[:, None]).sum(1))
        return arg, ll, res


class HMMFeatures(HMMWindows):
    """The same HMM on the features of ``features.parquet`` instead of window histograms.

    Each feature is clipped to the ``clip_q`` and ``1 - clip_q`` quantiles of the fitted windows (default 0.001), so a
    few extreme windows can't get a state of their own; histograms are bounded and didn't need it.
    """

    name = "hmm_features"

    def fit(self, ds: Dataset, seed: int = 0) -> None:
        q = self.cfg.get("clip_q", 0.001)
        self.bounds = np.quantile(ds.window_features, [q, 1 - q], axis=0)
        super().fit(ds, seed)

    def _features(self, ds: Dataset) -> np.ndarray:
        return np.clip(ds.window_features, *self.bounds)


METHODS: dict[str, type[Method]] = {m.name: m for m in (APExact, APClara, APKnn, HMMWindows, HMMFeatures)}


def make_method(cfg: dict) -> Method:
    cfg = dict(cfg)
    name = cfg.pop("method")
    if name not in METHODS:
        raise KeyError(f"unknown method {name!r}; available: {sorted(METHODS)}")
    for k in ("tag", "seed"):
        cfg.pop(k, None)
    return METHODS[name](**cfg)
