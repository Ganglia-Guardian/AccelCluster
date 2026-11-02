from types import SimpleNamespace

import numpy as np

from accelcluster.evaluate import paired_bootstrap, sensitivity
from accelcluster.review import find_bouts


def _stub(arenas: list[str]):
    return SimpleNamespace(parts=[SimpleNamespace(part_id=f"p{i}", arena=a) for i, a in enumerate(arenas)])


def _labels(rng, probs, n=2000):
    return rng.choice(np.arange(1, len(probs) + 1), size=n, p=probs)


def test_sensitivity_detects_real_session_differences():
    rng = np.random.default_rng(0)
    arenas = ["a", "a", "b", "b", "c", "c"]
    probs = [[0.7, 0.1, 0.1, 0.1], [0.5, 0.3, 0.1, 0.1], [0.1, 0.7, 0.1, 0.1],
             [0.1, 0.5, 0.3, 0.1], [0.1, 0.1, 0.4, 0.4], [0.1, 0.1, 0.2, 0.6]]
    g = {f"p{i}": _labels(rng, probs[i]) for i in range(len(arenas))}
    out = sensitivity(_stub(arenas), g, K=4, chunk_s=30, n_perm=50)
    assert out["js_ratio"] > 2
    assert out["session_bal_acc"] > 0.8
    assert out["session_bal_acc_p"] < 0.05


def test_sensitivity_null_when_arenas_identical():
    rng = np.random.default_rng(1)
    arenas = ["a", "a", "b", "b", "c", "c"]
    g = {f"p{i}": _labels(rng, [0.25] * 4) for i in range(len(arenas))}
    out = sensitivity(_stub(arenas), g, K=4, chunk_s=30, n_perm=50)
    assert out["js_ratio"] < 1.2
    assert out["session_bal_acc_p"] > 0.05


def test_find_bouts_skips_unlabelled():
    b = find_bouts({"p": np.array([0, 1, 1, 2, 0, 0, 2, 2, 2])})
    assert [(x.cluster, x.frame_start, x.frame_end) for x in b] == [(1, 1, 3), (2, 3, 4), (2, 6, 9)]


def test_sensitivity_ci_brackets_estimate_and_paired_bootstrap():
    rng = np.random.default_rng(0)
    arenas = ["a", "a", "b", "b", "c", "c"]
    probs = [[0.7, 0.1, 0.1, 0.1], [0.5, 0.3, 0.1, 0.1], [0.1, 0.7, 0.1, 0.1],
             [0.1, 0.5, 0.3, 0.1], [0.1, 0.1, 0.4, 0.4], [0.1, 0.1, 0.2, 0.6]]
    g = {f"p{i}": _labels(rng, probs[i]) for i in range(len(arenas))}
    s = sensitivity(_stub(arenas), g, K=4, n_perm=0)
    lo, hi = s["session_bal_acc_ci95"]
    assert lo <= s["session_bal_acc"] <= hi
    same = paired_bootstrap(s, s)
    assert same["diff"] == 0 and same["ci95"] == [0.0, 0.0]
    worse = dict(s, session_correct=[0] * len(s["session_correct"]))
    d = paired_bootstrap(s, worse)
    assert d["diff"] < 0 and d["ci95"][1] < 0
