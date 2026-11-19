import numpy as np
from sklearn.metrics import adjusted_rand_score

from accelcluster.cluster import ap_exact, ap_sparse, assign, global_min_similarity, knn_graph
from accelcluster.distance import emd, similarity


def _blobs(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centres = np.array([[0.0] * 6, [1.0] * 6, [0.0, 1.0] * 3])
    return np.vstack([c + 0.05 * rng.standard_normal((30, 6)) for c in centres])


def test_knn_graph_matches_brute_force_and_skips_self():
    T = _blobs()
    T[5] = T[4]  # an exact duplicate: row 4 may come before row 5 itself
    idx, dist = knn_graph(T, 7, n_jobs=1)
    D = emd(T, T)
    np.fill_diagonal(D, np.inf)
    assert not (idx == np.arange(len(T))[:, None]).any()
    np.testing.assert_allclose(np.sort(dist, 1), np.sort(D, 1)[:, :7], atol=1e-12)
    assert 4 in idx[5] and 5 in idx[4]


def test_sparse_ap_on_complete_graph_equals_dense_ap():
    T = _blobs()
    n = len(T)
    S = similarity(T, T)
    pref = float(S[~np.eye(n, dtype=bool)].min())
    exemplar_of, _, _ = ap_exact(S, preference=pref)
    idx, dist = knn_graph(T, n - 1, n_jobs=1)
    ex, _, converged = ap_sparse(idx, -(dist ** 2), pref)
    lab, _ = assign(T, T[ex])
    assert converged
    assert adjusted_rand_score(exemplar_of, lab) == 1.0
    assert len(ex) == 3


def test_global_min_similarity_is_exact_on_small_data():
    T = _blobs()
    S = similarity(T, T)
    assert global_min_similarity(T) == float(S[~np.eye(len(T), dtype=bool)].min())
