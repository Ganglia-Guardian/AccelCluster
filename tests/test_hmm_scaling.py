import numpy as np
import pytest

hmm = pytest.importorskip("hmmlearn.hmm")
from accelcluster.hmm_scaling import NormalizedScalingGaussianHMM  # noqa: E402


def _data(seed: int = 0) -> tuple[np.ndarray, list[int]]:
    """Two-state sequences in 20 dims plus outlier frames that are very unlikely under every state."""
    rng = np.random.default_rng(seed)
    states = np.repeat(rng.integers(0, 2, 60), 25)
    X = rng.normal(0, 1, (len(states), 20)) + np.where(states[:, None] == 1, 3.0, -3.0)
    X[::97] += 60.0  # log-likelihood far below -745 for both states -> exp() underflows
    return X, [len(X) // 2, len(X) - len(X) // 2]


def _fitted(cls, X, lengths, **kw):
    m = cls(n_components=2, covariance_type="diag", n_iter=1, random_state=0, init_params="", params="", **kw)
    m.startprob_ = np.array([0.5, 0.5])
    m.transmat_ = np.array([[0.95, 0.05], [0.05, 0.95]])
    m.means_ = np.array([[-3.0] * 20, [3.0] * 20])
    m.covars_ = np.ones((2, 20))
    return m


def test_plain_scaling_underflows_where_normalized_scaling_does_not():
    X, lengths = _data()
    plain = _fitted(hmm.GaussianHMM, X, lengths, implementation="scaling")
    with pytest.raises(ValueError, match="underflow"):
        plain.score(X, lengths)
    stable = _fitted(NormalizedScalingGaussianHMM, X, lengths)
    assert np.isfinite(stable.score(X, lengths))


def test_normalized_scaling_matches_log_implementation():
    X, lengths = _data(1)
    log = _fitted(hmm.GaussianHMM, X, lengths, implementation="log")
    stable = _fitted(NormalizedScalingGaussianHMM, X, lengths)
    ll_log, post_log = log.score_samples(X, lengths)
    ll_sc, post_sc = stable.score_samples(X, lengths)
    assert ll_sc == pytest.approx(ll_log, rel=1e-10)
    assert np.abs(post_sc - post_log).max() < 1e-8


def test_em_from_the_same_start_follows_the_log_implementation():
    X, lengths = _data(2)
    kw = {"n_components": 2, "covariance_type": "diag", "n_iter": 15, "tol": -np.inf, "random_state": 3}
    log = hmm.GaussianHMM(implementation="log", **kw).fit(X, lengths)
    stable = NormalizedScalingGaussianHMM(**kw).fit(X, lengths)
    np.testing.assert_allclose(stable.means_, log.means_, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(stable.transmat_, log.transmat_, rtol=1e-8, atol=1e-10)
    assert list(stable.monitor_.history) == pytest.approx(list(log.monitor_.history), rel=1e-10)


def test_hmm_windows_falls_back_to_log_space_when_scaling_underflows(monkeypatch):
    from accelcluster import hmm_scaling
    from accelcluster.methods import make_method

    calls = {"n": 0}

    class Underflowing(hmm.GaussianHMM):
        def __init__(self, **kw):
            super().__init__(implementation="scaling", **kw)

        def fit(self, X, lengths=None):
            calls["n"] += 1
            raise ValueError("forward pass failed with underflow; consider using implementation='log' instead")

    monkeypatch.setattr(hmm_scaling, "NormalizedScalingGaussianHMM", Underflowing)
    m = make_method({"method": "hmm_windows", "n_states": 2, "n_init": 2, "n_iter": 5})
    m.fit(_tiny_dataset(), seed=0)
    assert calls["n"] == 2 and m.info["log_fallbacks"] == 2 and m.hmm.implementation == "log"


def _tiny_dataset():
    from types import SimpleNamespace

    import pandas as pd

    rng = np.random.default_rng(0)
    cdf = np.cumsum(rng.dirichlet(np.ones(4), 400), axis=1)
    windows = pd.DataFrame({"part_id": ["p"] * 400})
    return SimpleNamespace(window_cdf=cdf, bin_counts=[4], windows=windows, parts=[SimpleNamespace(part_id="p")])


def test_monitor_stops_em_once_the_log_likelihood_is_nan():
    from accelcluster.hmm_scaling import StopOnNaNMonitor

    mon = StopOnNaNMonitor(1e-3, 100, False)
    mon.report(-10.0)
    mon.report(-5.0)
    assert not mon.converged
    mon.report(float("nan"))
    assert mon.converged and mon.iter == 3


def test_hmm_windows_replaces_a_restart_that_empties_a_state(monkeypatch):
    import pickle

    from accelcluster import hmm_scaling
    from accelcluster.methods import make_method

    real = hmm_scaling.NormalizedScalingGaussianHMM

    class Emptying(real):
        def fit(self, X, lengths=None):
            super().fit(X, lengths)
            if self.random_state == 0:  # what an emptied state leaves behind
                self.startprob_ = np.full(self.n_components, np.nan)
            return self

    monkeypatch.setattr(hmm_scaling, "NormalizedScalingGaussianHMM", Emptying)
    m = make_method({"method": "hmm_windows", "n_states": 2, "n_init": 2, "n_iter": 5})
    m.fit(_tiny_dataset(), seed=0)
    assert m.info["failed_restarts"] == 1 and m.info["failed_restart_seeds"] == [0]
    assert m.info["n_init"] == 2 and all(np.isfinite(m.info["restart_logliks"]))
    assert isinstance(m.hmm.monitor_, hmm_scaling.StopOnNaNMonitor)
    pickle.dumps(m.hmm.monitor_)  # fits are saved as pickles: the monitor must be a module-level class


def test_hmm_windows_seeds_are_unchanged_when_no_restart_fails():
    from accelcluster.methods import make_method

    m = make_method({"method": "hmm_windows", "n_states": 2, "n_init": 2, "n_iter": 5})
    m.fit(_tiny_dataset(), seed=1)
    assert m.info["failed_restarts"] == 0 and m.hmm.random_state in (1000, 1001)
