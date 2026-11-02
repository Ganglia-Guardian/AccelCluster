"""Behaviour segmentation methods behind one interface.

    m = make_method(config)         # config["method"] selects the class
    m.fit(dataset, seed)            # learn a shared vocabulary from (a sample of) all parts
    frames = m.label(dataset)       # {part_id: int labels per video frame, 0 = unlabelled}

``label`` must work on a dataset the method was not fitted on (held-out animals/sessions),
so every method keeps an explicit model (exemplars, HMM parameters, classifier, ...).
Add a method: subclass ``Method``, register it in ``METHODS``.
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

    def label(self, ds: Dataset) -> dict[str, np.ndarray]:
        raise NotImplementedError


class _ExemplarMethod(Method):
    """Window histograms + emd; labels = nearest exemplar (1..K, ordered by exemplar position)."""

    exemplar_cdf: np.ndarray

    def label(self, ds: Dataset) -> dict[str, np.ndarray]:
        lab, _ = assign(ds.window_cdf, self.exemplar_cdf)
        return ds.windows_to_frames(lab + 1)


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


METHODS: dict[str, type[Method]] = {m.name: m for m in (APExact, APClara)}


def make_method(cfg: dict) -> Method:
    cfg = dict(cfg)
    name = cfg.pop("method")
    if name not in METHODS:
        raise KeyError(f"unknown method {name!r}; available: {sorted(METHODS)}")
    for k in ("tag", "seed"):
        cfg.pop(k, None)
    return METHODS[name](**cfg)
