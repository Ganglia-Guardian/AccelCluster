import numpy as np
import pandas as pd
import pytest

from accelcluster.vertical import body_pitch, level_rotation, vertical_readouts


def _kin(rows):
    return pd.DataFrame(rows, columns=["pitch", "g_y", "g_z", "av2", "ah2"]).astype(float)


def _tilted(deg):  # long axis `deg` above horizontal, wireless board (dorsal = -x, anterior = -z)
    a = np.radians(np.atleast_1d(deg))
    return _kin(np.column_stack([np.cos(a), 0 * a, -np.sin(a), 0 * a, 0 * a]))


def test_body_pitch_uses_the_wireless_mounting():
    assert body_pitch(_tilted([0, 90, -90, 45])) == pytest.approx([0, 90, -90, 45], abs=1e-6)


@pytest.mark.parametrize("offset", [-30, 0, 40])
def test_levelling_removes_the_board_angle(offset):
    r = level_rotation(_tilted([offset - 5, offset, offset + 5]))
    assert r @ r.T == pytest.approx(np.eye(3), abs=1e-12)
    assert np.linalg.det(r) == pytest.approx(1)
    assert body_pitch(_tilted(np.array([-50, 0, 50]) + offset), r) == pytest.approx([-50, 0, 50], abs=1e-6)


def test_levelling_removes_a_sideways_board_angle():
    r = level_rotation(_kin([(np.cos(0.3), np.sin(0.3), 0, 0, 0)]))
    k = _kin([(np.cos(0.3), np.sin(0.3), 0, 0, 0), (0, 0, -1, 0, 0)])
    assert body_pitch(k, r) == pytest.approx([0, 90], abs=1e-5)


def test_level_needs_reference_windows():
    with pytest.raises(ValueError, match="no reference"):
        level_rotation(_kin([]))


def test_readouts():
    k = _kin([(1, 0, 0, 0.09, 0.01),  # level, moving vertically
              (1, 0, 0, 0.01, 0.09),  # level, moving horizontally
              (0, 0, -1, 0.09, 0.01),  # pitched up and moving vertically: counted once in vertical_time
              (0, 0, 1, 1e-5, 0)])  # still, pitched down
    r = vertical_readouts(k, None)
    assert (r["vertical_time"], r["pitched_time"]) == (0.75, 0.5)
    assert (r["pitched_up_time"], r["pitched_down_time"]) == (0.25, 0.25)
    assert (r["vertical_move_time"], r["moving_time"]) == (0.5, 0.75)
    assert r["vertical_given_moving"] == pytest.approx(2 / 3)
    assert r["vertical_energy"] == pytest.approx(0.19 / 0.30, abs=1e-3)


def test_empty_is_nan():
    assert all(np.isnan(x) for x in vertical_readouts(_kin([]), None).values())
