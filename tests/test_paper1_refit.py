"""Paper 1 refit on sensor-independent features (SPEC amendment 5)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from paper1_imu_features import imu_features  # noqa: E402
from paper1_refit import decide, posture_pairs, relative  # noqa: E402

from accelcluster.methods import make_method  # noqa: E402


def test_features_ignore_a_tilted_sensor():
    rng = np.random.default_rng(0)
    raw = np.cumsum(rng.normal(size=(4000, 6)), 0) * 20
    raw[:, 0] -= 16384
    raw[:, 2] += 4000
    start = np.arange(200, 3600, 60)
    r = Rotation.from_rotvec([0, np.radians(14), 0]).as_matrix()
    a, b = (imu_features(x, start) for x in (raw, np.column_stack([raw[:, :3] @ r.T, raw[:, 3:] @ r.T])))
    rec = np.zeros(len(start))
    on = np.ones(len(start), bool)
    a, b = relative(a, on, rec), relative(b, on, rec)
    assert (abs(a - b).max() < 0.02 * a.std() + 1e-3).all()


def test_relative_uses_moving_windows_only():
    x = pd.DataFrame({"f": [0.0, 0, 0, 5, 7, 100, 102]})
    got = relative(x, np.array([0, 0, 0, 1, 1, 1, 1], bool), np.array(["a"] * 5 + ["b"] * 2))
    assert got["f"].tolist() == [-6, -6, -6, -1, 1, -1, 1]


def test_posture_pairs_match_tilt_within_a_recording():
    d = pd.DataFrame({"recording": ["a"] * 5 + ["b"], "cls": ["up", "level", "level", "level", "up", "level"],
                      "active": True, "net": [60, 2, 2, 50, 60, 2.0], "tilt": [10.0, 9, 30, 10, 31, 10]})
    p = posture_pairs(d)
    assert sorted(p.index[p["y"] == 0]) == [1, 2]
    assert len(p) == 4


def test_decision_needs_all_three():
    good, bad = {"mean": 0.1, "p": 0.01}, {"mean": 0.1, "p": 0.06}
    old = {"mean": 0.78, "se": 0.03, "n_star": 14}
    assert all(decide(old, {"mean": 0.76, "n_star": 7}, good, good).values())
    assert not decide(old, {"mean": 0.74, "n_star": 14}, good, good)["stable"]
    assert not decide(old, {"mean": 0.8, "n_star": 3}, good, good)["detail"]
    assert not decide(old, {"mean": 0.8, "n_star": 14}, bad, good)["tilt"]
    assert not decide(old, {"mean": 0.8, "n_star": 14}, good, {"mean": -0.1, "p": 0.01})["climb"]


class Toy:
    def __init__(self, x):
        self.window_features = x
        self.windows = pd.DataFrame({"part_id": ["p"] * len(x)})
        self.parts = [type("P", (), {"part_id": "p"})()]


def test_hmm_features_clips_outliers_and_recovers_states():
    rng = np.random.default_rng(1)
    truth = np.repeat([0, 1, 0, 1], 300)
    x = (rng.normal(size=(1200, 5)) + 6 * truth[:, None]).astype(np.float32)
    x[5] = 1e4
    m = make_method({"method": "hmm_features", "n_states": 2, "kappa": 100, "clip_q": 0.002})
    m.fit(Toy(x))
    assert m.bounds[1].max() < 20
    lab = m.window_labels(Toy(x))
    ok = np.arange(1200) != 5
    assert max(((lab - 1) == truth)[ok].mean(), ((2 - lab) == truth)[ok].mean()) > 0.99
