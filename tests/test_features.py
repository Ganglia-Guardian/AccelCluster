from pathlib import Path

import numpy as np
import scipy.io
from scipy import signal

from accelcluster.distance import cdf_transform, emd
from accelcluster.features import BIN_COUNTS, HARD_EDGES, ProcessingOptions, clean_motion, window_histograms

REPO = Path(__file__).resolve().parents[1]


def test_hard_edges_match_matlab_file():
    m = scipy.io.loadmat(REPO / "Matlab code/Utilities/Offline/Clustering Utilities/hardHistNew.mat")
    for mine, ref in zip(HARD_EDGES, m["hardHistNew"].ravel(), strict=True):
        np.testing.assert_array_equal(mine, ref.ravel()[1:-1])


def test_emd_matches_emd_c_formula():
    rng = np.random.default_rng(0)
    H = rng.random((5, sum(BIN_COUNTS)))
    j = 0
    for n in BIN_COUNTS:  # normalise each feature block like real window histograms
        H[:, j : j + n] /= H[:, j : j + n].sum(axis=1, keepdims=True)
        j += n

    def emd_c(r, s):  # literal transcription of Matlab code/Utilities/Online/emd.c
        out, j = 0.0, 0
        for n in BIN_COUNTS:
            d = 0.0
            for i in range(n):
                d = r[j + i] + d - s[j + i]
                out += abs(d) / (n - 1)
            j += n
        return out / len(BIN_COUNTS)

    T = cdf_transform(H, BIN_COUNTS)
    D = emd(T, T)
    for a in range(5):
        for b in range(5):
            assert abs(D[a, b] - emd_c(H[a], H[b])) < 1e-12


def test_window_histograms_sum_to_one_per_feature():
    rng = np.random.default_rng(1)
    feat = np.column_stack([rng.normal(0, 0.5, 600), rng.normal(0, 1, 600), rng.normal(0, 80, 600),
                            np.log(rng.random(600))])
    H = window_histograms(feat, np.arange(10) * 60)
    j = 0
    for n in BIN_COUNTS:
        np.testing.assert_allclose(H[:, j : j + n].sum(axis=1), 1.0)
        j += n


def test_clean_motion_inserts_gaps_and_drops_lossy_windows():
    n = 240
    counter = np.arange(n) % 128
    t = np.arange(n) / 200.0
    v = np.zeros((n, 10))
    v[:, 9] = counter
    v[:, 0] = np.arange(n)
    keep = np.ones(n, bool)
    keep[10:13] = False  # 3 lost samples in window 0 (5%, kept, interpolated)
    keep[70:80] = False  # 10 lost samples in window 1 (16.7%, dropped)
    cm = clean_motion(t[keep], v[keep])
    assert cm.n_inserted == 13
    assert len(cm.dropped_window_t) == 1
    np.testing.assert_array_equal(cm.raw[:60, 0], np.arange(60))  # linear interpolation restores the ramp


def test_filtfilt_option_is_a_real_highpass():
    from accelcluster.features import _highpass

    fs = 200.0
    t = np.arange(int(fs * 60)) / fs
    for f, lo, hi in [(0.05, 0.0, 0.05), (10.0, 0.95, 1.05)]:
        x = np.sin(2 * np.pi * f * t)
        y = _highpass(x, "filtfilt")
        g = np.std(y[len(y) // 2 :]) / np.std(x[len(x) // 2 :])
        assert lo <= g <= hi
    b, a = signal.butter(1, 0.5 / 100, "high")
    assert ProcessingOptions().highpass == "filtfilt" and len(b) == len(a) == 2
