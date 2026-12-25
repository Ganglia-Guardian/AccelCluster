import json

import numpy as np
import pandas as pd
import pytest

from accelcluster import harp, stages
from accelcluster.features import ProcessingOptions
from accelcluster.sensor_off import ACC_LSB_G, GYR_LSB_DPS, off_events, per_second, windows_off

FS = 200


def _motion(segments, seed=0):
    """segments: (seconds, gyro SD per axis in deg/s, acc SD in g, gravity direction)."""
    rng = np.random.default_rng(seed)
    acc = np.vstack([np.asarray(g) + rng.normal(0, a, (int(s * FS), 3)) for s, _, a, g in segments])
    gyr = np.vstack([rng.normal(0, w, (int(s * FS), 3)) for s, w, _, _ in segments])
    n = len(acc)
    v = np.zeros((n, 10))
    v[:, :3], v[:, 3:6], v[:, 9] = acc * ACC_LSB_G, gyr * GYR_LSB_DPS, np.arange(n) % 128
    return 1000.0 + np.arange(n) / FS, np.round(v).astype(np.int64)


WORN, LEVEL = (-0.9, 0.1, 0.4), (0.0, 0.05, 1.0)
MOVE, REST, BENCH = (50.0, 0.2), (1.0, 0.004), (0.06, 0.002)


def _events(*segments):
    return off_events(per_second(*_motion(segments)))


def test_board_lying_on_a_surface_is_found():
    (e,) = _events((300, *MOVE, WORN), (200, *BENCH, LEVEL), (300, *MOVE, WORN))
    assert e["start_s"] == pytest.approx(270, abs=7) and e["end_s"] == pytest.approx(530, abs=7)  # 30 s padding
    assert "noise" in e["kind"]


def test_sleeping_mouse_is_kept_even_with_the_board_level():
    assert _events((200, *MOVE, WORN), (400, *REST, LEVEL), (200, *MOVE, WORN)) == []


def test_silent_board_in_a_worn_posture_needs_five_minutes():
    assert _events((200, *MOVE, WORN), (140, *BENCH, WORN), (200, *MOVE, WORN)) == []
    assert _events((200, *MOVE, WORN), (400, *BENCH, WORN), (200, *MOVE, WORN))[0]["kind"] == "silent"


def test_a_nudge_does_not_split_an_event_and_the_tail_is_included():
    ev = _events((200, *MOVE, WORN), (100, *BENCH, LEVEL), (20, *MOVE, LEVEL), (100, *BENCH, LEVEL), (40, *MOVE, WORN))
    assert len(ev) == 1 and ev[0]["end_s"] == 460


def test_radio_loss_is_not_board_off():
    t, v = _motion([(200, *MOVE, WORN), (200, *MOVE, WORN)])
    keep = (t < 1100) | (t > 1250)
    b = per_second(t[keep], v[keep])
    assert len(b) == 400 and (b["n"] == 0).sum() >= 149 and off_events(b) == []


def test_windows_off_overlap():
    ts = np.arange(10.0)
    off = windows_off(ts + 100, ts + 100.9, 100.0, [{"start_s": 3, "end_s": 5}])
    assert np.flatnonzero(off).tolist() == [3, 4]


def test_run_windows_drops_the_board_off_period(tmp_path):
    t, v = _motion([(120, *MOVE, WORN), (120, *BENCH, LEVEL)])
    d = tmp_path / "decoded" / "p"
    d.mkdir(parents=True)
    m = pd.DataFrame(v, columns=list(harp.MOTION_COLUMNS))
    m.insert(0, "t", t)
    m.to_parquet(d / "motion.parquet")
    pd.DataFrame({"t": np.arange(t[0], t[-1], 1 / 30)}).to_parquet(d / "cam_pulses.parquet")
    (tmp_path / "decode.manifest.json").write_text(json.dumps(
        {"parts": [{"part_id": "p", "recording": "m_open_arena", "centroid": None}]}))
    full = stages.run_windows(tmp_path, ProcessingOptions(), drop_sensor_off=False)
    h_full = np.load(tmp_path / "hist.npy")
    kept = stages.run_windows(tmp_path, ProcessingOptions())
    assert len(full) == 800 and kept["t_start"].max() < t[0] + 95
    np.testing.assert_array_equal(np.load(tmp_path / "hist.npy"), h_full[:len(kept)])  # features unchanged
    man = json.loads((tmp_path / "windows.manifest.json").read_text())
    assert man["n_sensor_off"] == 800 - len(kept) and kept["window"].tolist() == list(range(len(kept)))
