import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from paper1_sets import N_STRETCH, fit_stretches, lateral_axis, recorded_time  # noqa: E402


def session(gap_s: float) -> pd.DataFrame:
    """Two 30-min files with a gap between them."""
    t = np.arange(6000) * 0.3
    w = pd.DataFrame({"recording": "r", "part_id": ["a"] * 6000 + ["b"] * 6000, "tis": np.r_[t, t + 1800 + gap_s]})
    w["rec_s"] = recorded_time(w)
    return w


def test_recorded_time_skips_gaps_and_is_per_session():
    w = session(600.0)
    assert np.allclose(w["rec_s"], np.arange(12000) * 0.3)
    two = pd.concat([w, w.assign(recording="s")], ignore_index=True)
    assert np.allclose(recorded_time(two), np.tile(np.arange(12000) * 0.3, 2))


def test_fit_stretches_stay_inside_parts_and_do_not_overlap():
    w = session(600.0)
    st = fit_stretches(w, np.random.default_rng(0))
    assert len(st) == N_STRETCH
    for s, e in st:
        sel = w[(w["tis"] >= s) & (w["tis"] < e)]
        assert sel["part_id"].nunique() == 1 and len(sel) >= 900
    assert all(a[1] <= b[0] + 1e-6 for a, b in zip(st, st[1:], strict=False))
    assert fit_stretches(w[w["tis"] < 1200], np.random.default_rng(0)) == []


def test_lateral_axis_ignores_resting_windows():
    k = pd.DataFrame({"pitch": [0.9] * 5 + [0.7] * 20, "g_y": [0.1] * 5 + [0.7] * 20, "g_z": [0.4] * 5 + [0.0] * 20,
                      "gyro_y_sd": [30.0] * 5 + [1.0] * 20})
    assert lateral_axis(k) == "y"
    assert lateral_axis(k.iloc[5:]) == ""
