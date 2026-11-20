import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from accelcluster import qc
from accelcluster.methods import make_method
from accelcluster.metrics import boundary_alignment, midrank_pct

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from vocabulary import animal_concentration  # noqa: E402


def _ds(cdf, recording, t_start, part="p"):
    w = pd.DataFrame({"part_id": part, "recording": recording, "t_start": t_start})
    return SimpleNamespace(window_cdf=cdf, bin_counts=[cdf.shape[1]], windows=w, parts=[SimpleNamespace(part_id=part)])


def _cdf(rng, n, alpha):
    return np.cumsum(rng.dirichlet(alpha, n), axis=1)


def _fitted(rng):
    fit = _ds(_cdf(rng, 2000, np.full(5, 5.0)), "fit", np.arange(2000) * 0.3, part="f")
    m = make_method({"method": "hmm_windows", "n_states": 3, "n_iter": 20})
    m.fit(fit, seed=0)
    return m, fit


def test_emission_scores_match_responsibilities_and_hmmlearn():
    m, fit = _fitted(np.random.default_rng(0))
    arg, ll, res = m.emission_scores(m._features(fit))
    np.testing.assert_array_equal(arg, m.responsibilities(fit).argmax(1) + 1)
    z = m.pca.transform(m.scaler.transform(m._features(fit)))
    _, _, log_prior = m._emission_terms()
    log_pi = log_prior + 0.5 * np.log(2 * np.pi * np.diagonal(m.hmm.covars_, axis1=1, axis2=2)).sum(1)
    np.testing.assert_allclose(ll, logsumexp(m.hmm._compute_log_likelihood(z) + log_pi, axis=1), rtol=1e-6)
    assert (res >= -1e-12).all()


def test_likelihood_qc_flags_the_atypical_minutes_only(monkeypatch):
    rng = np.random.default_rng(1)
    m, fit = _fitted(rng)
    n = 1000  # 5 min per session
    ok = _cdf(rng, n, np.full(5, 5.0))
    bad = ok.copy()
    bad[400:] = _cdf(rng, n - 400, np.array([50.0, 0.5, 0.5, 0.5, 0.5]))  # "board off" from minute 2
    t = np.arange(n) * 0.3
    ds = _ds(np.vstack([ok, bad]), np.repeat(["good", "bad"], n), np.r_[t, t])
    monkeypatch.setattr(qc, "session_time", lambda d: d.windows["t_start"].to_numpy())
    r = qc.likelihood_qc(m, ds, fit)
    s = r["sessions"].set_index("recording")
    assert s.loc["bad", "flag"] and not s.loc["good", "flag"]
    assert s.loc["good", "low_share"] < 0.05 and s.loc["bad", "low_share"] > 0.5
    assert s.loc["bad", "first_flagged_minute"] == 2 and s.loc["bad", "flagged_minute_run"] == 3
    assert not r["windows"]["in_fit"].any()


def test_longest_run_needs_consecutive_minutes():
    assert qc._longest_run(np.array([0, 1, 2, 4, 5]), np.array([1, 1, 0, 1, 1], bool)) == 2
    assert qc._longest_run(np.array([0, 2, 3, 4]), np.array([1, 1, 1, 1], bool)) == 3


def test_midrank_pct():
    ref = np.arange(1.0, 101.0)
    keys = np.zeros(100, dtype=int)
    p = midrank_pct(ref, keys, np.array([0.0, 50.5, 1000.0, 5.0]), np.array([0, 0, 0, 1]))
    np.testing.assert_allclose(p[:3], [0.0, 0.5, 1.0])
    assert np.isnan(p[3])  # no reference values for key 1


def test_boundary_alignment_is_half_for_unrelated_labels_and_high_for_aligned():
    rng = np.random.default_rng(2)
    n = 20_000
    lab = np.repeat(rng.integers(1, 4, n // 10), 10)
    prev, nxt = lab[:-1], lab[1:]
    chg = prev != nxt
    sess = np.zeros(n - 1, dtype=int)
    stratum = np.zeros(n - 1, dtype=int)
    null = boundary_alignment(rng.exponential(1, n - 1), prev, nxt, sess, stratum)
    assert abs(null["pct_session"] - 0.5) < 0.03 and abs(null["pct_state"] - 0.5) < 0.03
    dv = rng.exponential(1, n - 1) + 3 * chg
    hit = boundary_alignment(dv, prev, nxt, sess, stratum)
    assert hit["pct_session"] > 0.85 and hit["pct_state"] > 0.85
    assert abs(hit["transition_share"] - chg.mean()) < 1e-12


def test_animal_concentration_normalises_by_animal_size():
    lab = np.array([1] * 90 + [2] * 10 + [1] * 5 + [2] * 5)
    mouse = np.array(["a"] * 100 + ["b"] * 10)
    c = animal_concentration(lab, mouse)
    assert c.loc[1, "top_animal"] == "a" and c.loc[2, "top_animal"] == "b"
    np.testing.assert_allclose(c.loc[2, "concentration"], 0.5 / 0.6)
