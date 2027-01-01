import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from paper1_detector import counts, family, near, runs  # noqa: E402
from paper1_imu_features import imu_features  # noqa: E402


def test_runs_and_near_stop_at_part_ends():
    on = np.array([1, 1, 0, 1, 1, 0], bool)
    part = np.array(["a", "a", "a", "a", "b", "b"])
    assert runs(on, part).tolist() == [1, 1, 0, 2, 3, 0]
    assert near(np.array([0, 0, 0, 1, 0, 0], bool), part, 1).tolist() == [False, False, True, True, False, False]


def test_counts_recall_precision_and_flat_rate():
    n = 1000
    d = pd.DataFrame({"part_id": np.repeat(["f", "t"], n), "arena": np.repeat(["open", "3d_mid"], n), "score": 0.0,
                      "rec_s": np.tile(np.arange(n) * 0.3, 2), "dz": np.r_[np.full(n, np.nan), np.zeros(n)],
                      "cls": "level", "known": np.repeat([False, True], n), "direction": "up"})
    d.loc[[n + 100, n + 300], "cls"] = "up"
    d.loc[[n + 100, n + 300], "dz"] = 100.0
    d.loc[[10, n + 101, n + 600], "score"] = 1.0  # flat false alarm, a hit one window late, a 3D false alarm
    r = counts(d, 0.5)
    assert r["recall"] == 0.5 and r["precision"] == 0.5
    assert np.isclose(r["open"], 12) and np.isclose(r["3d_mid"], 24) and r["restricted"] == 0


def test_family_separates_terrain_from_area():
    rng = np.random.default_rng(0)
    base = pd.DataFrame(rng.uniform(0, 1, (8, 5)), columns=["restricted", "open", "3d_low", "3d_mid", "3d_high"],
                        index=[f"m{i}" for i in range(8)])
    gap = pd.Series(20, index=base.index)
    r = family(base + np.array([1, 1, 10, 30, 60]), gap, {"m0", "m1"})
    assert all(r[k]["mice_positive"] == 8 for k in ("terrain", "beyond_area", "graded"))
    assert r["new_animals"]["terrain"]["n"] == 6
    area = family(base + np.array([1, 31, 31, 31, 31]), gap, set())  # only the size of the arena matters
    assert area["beyond_area"]["mean"] < 0


def test_imu_features_see_steps_and_tilt():
    n = 4000
    t = np.arange(n) / 200
    acc = np.zeros((n, 3))
    acc[:, 0] = -1.0 + np.where(t > 10, 0.3 * np.sin(2 * np.pi * 7 * t), 0.0)  # gravity along -x; later steps at 7 Hz
    raw = np.column_stack([acc * 32768 / 4, np.zeros((n, 3)), np.zeros((n, 3))])
    f = imu_features(raw, np.arange(0, n, 60)[:-1])
    still, step = f.iloc[10], f.iloc[50]
    assert step["av_5_10Hz"] - still["av_5_10Hz"] > 3 and step["av_5_10Hz"] > step["av_20_40Hz"] + 2
    assert abs(200 / step["step_lag"] - 7) < 1 and step["step_regular"] > 0.9
    assert abs(still["tilt"]) < 1 and abs(still["tilt_change"]) < 1
