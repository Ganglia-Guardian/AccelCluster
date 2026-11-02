"""Window distance: MATLAB ``emd.c`` as a weighted L1 distance on cumulative histograms.

emd.c, per feature f with n_f bins: sum_i |cumsum(r - s)_i| / (n_f - 1); then mean over features.
Because |cumsum(r) - cumsum(s)| = |cumsum(r - s)|, transforming each histogram block to its
cumulative sum scaled by 1 / ((n_f - 1) * n_features) makes emd(r, s) == ||T(r) - T(s)||_1.
Similarity used for clustering (runDistanceSim option 2): s = -emd^2.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.spatial.distance import cdist


def cdf_transform(hist: np.ndarray, bin_counts: Sequence[int]) -> np.ndarray:
    out = np.empty_like(hist, dtype=np.float64)
    nf = len(bin_counts)
    j = 0
    for n in bin_counts:
        out[:, j : j + n] = np.cumsum(hist[:, j : j + n], axis=1) / ((n - 1) * nf)
        j += n
    return out


def emd(t_a: np.ndarray, t_b: np.ndarray) -> np.ndarray:
    """Pairwise emd between transformed rows. (n_a, n_b)."""
    return cdist(t_a, t_b, metric="cityblock")


def similarity(t_a: np.ndarray, t_b: np.ndarray) -> np.ndarray:
    return -(emd(t_a, t_b) ** 2)
