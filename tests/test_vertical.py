import numpy as np
import pandas as pd
import pytest

from accelcluster.vertical import nose_elevation, vertical_readouts


def _kin(rows):
    return pd.DataFrame(rows, columns=["pitch", "g_y", "g_z", "av2", "ah2"]).astype(float)


def test_nose_elevation_uses_the_wireless_mounting():
    k = _kin([(1, 0, 0, 0, 0), (0, 0, -1, 0, 0), (0, 0, 1, 0, 0), (0.5**0.5, 0, -(0.5**0.5), 0, 0)])
    assert nose_elevation(k) == pytest.approx([0, 90, -90, 45], abs=1e-6)


def test_readouts():
    k = _kin([(1, 0, 0, 0.09, 0.01),  # moving, vertical
              (1, 0, 0, 0.01, 0.09),  # moving, horizontal
              (0, 0, -1, 1e-5, 0),  # still, nose up
              (0, 0, 1, 1e-5, 0)])  # still, nose down
    r = vertical_readouts(k)
    assert (r["vertical_time"], r["vertical_given_moving"], r["moving_time"]) == (0.25, 0.5, 0.5)
    assert (r["nose_up_time"], r["nose_down_time"]) == (0.25, 0.25)
    assert r["vertical_energy"] == pytest.approx(0.5, abs=1e-3)


def test_empty_is_nan():
    assert all(np.isnan(x) for x in vertical_readouts(_kin([])).values())
