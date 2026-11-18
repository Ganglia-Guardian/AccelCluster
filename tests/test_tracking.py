import numpy as np

from accelcluster.tracking import clean_track, jump_threshold


def _walk(n: int = 20_000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    steps = rng.standard_t(3, (n, 2)) * 1.5  # heavy-ish tailed movement, steps mostly < 30 px
    return 500.0 + np.cumsum(np.clip(steps, -15, 15), axis=0)


def test_threshold_sits_between_movement_and_jumps():
    xy = _walk()
    jumps = np.arange(100, len(xy) - 10, 400)
    xy[jumps] += 600.0  # one-frame swaps to a blob 600 px away
    t = jump_threshold(xy)
    d = np.hypot(*np.diff(_walk(), axis=0).T)
    assert np.quantile(d, 0.9999) <= t < 600


def test_clean_track_removes_excursions_and_keeps_movement():
    clean = _walk(seed=1)
    xy = clean.copy()
    xy[500:503] += 800.0  # 3-frame excursion
    xy[5000] = [np.nan, np.nan]
    out, info = clean_track(xy)
    assert info["rejected"] == 3 and info["unknown"] == 0
    keep = np.r_[503:5000, 5001:len(xy)]
    assert np.abs(out[keep] - clean[keep]).max() == 0  # movement after the excursion untouched
    assert np.hypot(*(out[501] - clean[501])) < 50  # excursion replaced by interpolation
    assert np.hypot(*(out[5000] - clean[5000])) < 30  # lost frame filled from its neighbours


def test_long_loss_stays_unknown_and_track_relocks():
    xy = _walk(seed=2)
    xy[1000:1100] += 700.0  # 100 frames on the wrong blob: longer than max_gap
    out, info = clean_track(xy, max_gap=15)
    assert info["unknown"] > 0
    assert np.isfinite(out[1200:]).all()


def test_two_blob_flicker_bump_is_not_movement():
    rng = np.random.default_rng(3)
    xy = _walk(seed=3)
    flick = rng.choice(len(xy) - 1, 400, replace=False)
    xy[flick] += [40.0, 0.0]  # tracker flips to a blob 40 px away (separate bump in the step histogram)
    assert jump_threshold(xy) < 40
