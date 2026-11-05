from types import SimpleNamespace

import numpy as np
import pandas as pd

from accelcluster.resolution import (
    k_star,
    louvain,
    markov_scan,
    one_se,
    partitions_by_size,
    robust_levels,
    split_halves,
    stability_matrix,
    transition_graphs,
    variation_of_information,
)


def _blocks(sizes, p_in=1.0, p_out=0.02, seed=0):
    """Weighted graph with planted groups of the given sizes."""
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(len(sizes)), sizes)
    W = np.where(g[:, None] == g[None], p_in, p_out) * rng.uniform(0.5, 1.5, (len(g), len(g)))
    return (W + W.T) / 2, g


def test_louvain_recovers_planted_groups():
    W, g = _blocks([5, 6, 7])
    part = louvain(stability_matrix(W, 1.0), np.random.default_rng(0))
    assert variation_of_information(part, g) < 1e-9


def test_variation_of_information():
    a = np.array([0, 0, 1, 1])
    assert variation_of_information(a, np.array([1, 1, 0, 0])) < 1e-9
    assert variation_of_information(a, np.array([0, 1, 0, 1])) > 0.9


def test_robust_levels_find_hierarchy():
    # 4 fine groups pairing into 2 coarse groups: both levels should be robust
    W, fine = _blocks([5, 5, 5, 5], p_in=1.0, p_out=0.0, seed=1)
    coarse = fine // 2
    W = W + np.where(coarse[:, None] == coarse[None], 0.05, 0.002)
    chunks = W[None] * np.random.default_rng(2).gamma(4.0, 0.25, (40, *W.shape))  # noisy per-chunk graphs
    chunks = (chunks + chunks.transpose(0, 2, 1)) / 2
    scan = markov_scan(chunks, np.logspace(-1, 3, 41), n_restarts=10, n_boot=20)
    levels = robust_levels(scan, len(W))
    found = {lv["n_groups"]: np.array(lv["groups"]) for lv in levels}
    assert 4 in found and variation_of_information(found[4], fine) < 1e-9
    assert 2 in found and variation_of_information(found[2], coarse) < 1e-9


def test_k_star_one_se_rule():
    rows = [{"config": {"n_states": k}, "ari": a} for k, aris in
            {8: [0.80, 0.82, 0.81], 16: [0.85, 0.80, 0.83], 24: [0.83, 0.81, 0.82], 32: [0.60, 0.62, 0.61]}.items()
            for a in aris]
    r = k_star(rows, "n_states")
    assert r["best"] == 16
    assert r["k_star"] == 24  # 24 is within one SE of 16; 32 is not


def test_split_halves_are_disjoint_interleaved_and_nested():
    t = np.arange(0, 3600, 0.3)
    w = pd.DataFrame({"part_id": np.repeat(["p0", "p1"], len(t)), "t_start": np.concatenate([t, t + 1e4])})
    ds = SimpleNamespace(windows=w)
    a, b, seq = split_halves(ds, phase=0)
    assert not (a & b).any() and (a | b).all()
    assert abs(a.mean() - 0.5) < 0.05
    a2, b2, _ = split_halves(ds, phase=1)
    assert (a2 == b).all()
    small, large = split_halves(ds, 0, fraction=0.25), split_halves(ds, 0, fraction=0.5)
    assert not ((small[0] | small[1]) & ~(large[0] | large[1])).any()


def test_transition_graphs_ignore_self_unlabelled_and_chunk_edges():
    lab = np.array([1, 1, 2, 0, 2, 3, 3, 1])
    W = transition_graphs(lab, np.zeros(8, dtype=int), 3)[0]
    assert W[0, 1] == 1 and W[1, 2] == 1 and W[2, 0] == 1
    assert np.trace(W) == 0 and (W == W.T).all()
    split = transition_graphs(lab, np.array([0, 0, 0, 0, 0, 1, 1, 1]), 3)  # 2->3 crosses the chunk edge
    assert split.sum(0)[1, 2] == 0 and split[1][2, 0] == 1


def test_one_se_min_count_excludes_rare_levels():
    r = one_se([2, 2, 2, 3, 3, 3, 9], [0.88, 0.92, 0.9, 0.88, 0.9, 0.89, 1.0], min_count=3)
    assert r["best"] == 2 and r["k_star"] == 3  # 9 is seen once: not eligible


def test_partitions_by_size_keeps_longest_plateau():
    p1, p2, p3 = np.array([0, 0, 1, 1]), np.array([0, 1, 1, 0]), np.array([0, 0, 0, 0])
    scan = [{"n_groups": 2, "partition": p} for p in (p1, p2, p2, p2, p1)] + [{"n_groups": 1, "partition": p3}]
    out = partitions_by_size(scan)
    assert (out[2] == p2).all() and set(out) == {1, 2}


def test_max_group_share_flags_degenerate_levels():
    from accelcluster.resolution import _max_group_share

    assert _max_group_share(np.array([0] * 99 + [1]), 2) == 0.99
    assert _max_group_share(np.array([0, 1, 2, 2]), 4) == 0.5
