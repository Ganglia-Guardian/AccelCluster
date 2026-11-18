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


def _rotation(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))  # proper rotation


def test_world_features_invariant_to_device_orientation():
    from accelcluster.features import world_features

    rng = np.random.default_rng(1)
    n = 4000
    t = np.arange(n) / 200
    acc = np.column_stack([0.3 * np.sin(2 * np.pi * 3 * t), 0.2 * np.cos(2 * np.pi * 5 * t), 0.1 * rng.normal(size=n)])
    acc[:, 2] += 1.0  # gravity on z
    gyr = np.column_stack([50 * np.sin(2 * np.pi * 2 * t), 30 * rng.normal(size=n), 80 * np.cos(2 * np.pi * 1 * t)])
    opt = ProcessingOptions(medfilt="none")  # the per-axis median is not rotation-equivariant
    to_raw = lambda a, g: np.column_stack([a / (4 / 32768), g / (1000 / 32768), np.zeros((n, 3))])  # noqa: E731
    f0 = world_features(to_raw(acc, gyr), opt)
    R = _rotation(rng)
    f1 = world_features(to_raw(acc @ R.T, gyr @ R.T), opt)
    sl = slice(100, -100)  # median-filter edges
    for j in (3, 4, 5):  # a_vert, a_horiz, w_yaw don't depend on the mounting
        np.testing.assert_allclose(f1[sl, j], f0[sl, j], atol=2e-3 * np.abs(f0[sl, j]).max())
    tilt0 = np.hypot(f0[sl, 6], f0[sl, 7])
    tilt1 = np.hypot(f1[sl, 6], f1[sl, 7])  # tilt-rate magnitude too; only its pitch/roll split needs the axis
    np.testing.assert_allclose(tilt1, tilt0, atol=2e-3 * tilt0.max())


def test_quantile_edges_give_equal_mass_bins():
    from accelcluster.features import quantile_edges

    x = np.random.default_rng(0).normal(size=(100_000, 2)).astype(np.float32)
    edges = quantile_edges(x, 8)
    for j, e in enumerate(edges):
        counts = np.bincount(np.searchsorted(e, x[:, j], side="right"), minlength=8)
        assert len(e) == 7 and np.all(np.abs(counts / len(x) - 1 / 8) < 0.005)


def test_connection_map_and_axis_maps():
    from accelcluster.axes import ARENA_AXIS_MAPS, AXIS_MAPS, axis_map, connection_of

    m = {r"wired_": "wired", r"3d_arena": "wireless"}
    assert connection_of("021125_20_wired_open_arena", m, "wireless") == "wired"
    assert connection_of("021125_20_3D_arenaL_061025", m, "wired") == "wireless"
    assert connection_of("other", m, "wireless") == "wireless"
    for am in [*AXIS_MAPS.values(), *ARENA_AXIS_MAPS.values()]:  # distinct device axes, right-handed body frame
        assert sorted([am.ap[0], am.dv[0], am.lateral[0]]) == [0, 1, 2]
        a, d, left = (sign * np.eye(3)[i] for i, sign in (am.ap, am.dv, am.lateral))
        assert np.allclose(np.cross(a, left), d)
    assert axis_map("wired", "3d").lateral[0] == 0 and axis_map("wired", "of_sb") is AXIS_MAPS["wired"]


def test_rhythm_features_pick_the_band_of_a_vertical_oscillation():
    from accelcluster.features import FS, RHYTHM_NAMES, ProcessingOptions, rhythm_features

    n = int(20 * FS)
    tt = np.arange(n) / FS
    acc = np.zeros((n, 3))
    acc[:, 0] = -1.0 + 0.3 * np.sin(2 * np.pi * 7.0 * tt)  # gravity on -x, 7 Hz vertical oscillation
    raw = np.zeros((n, 9))
    raw[:, 0:3] = np.round(acc * 32768.0 / 4.0)
    f = rhythm_features(raw, ProcessingOptions(medfilt="none"))
    assert f.shape == (n, len(RHYTHM_NAMES))
    mid = f[n // 4: 3 * n // 4, 8:].mean(0)
    assert int(np.argmax(mid)) == 1  # 5-10 Hz band


def test_overlaps_drops_windows_inside_the_other_span_only():
    import pandas as pd

    from accelcluster.stages import _overlaps

    meta = pd.DataFrame({"part_id": ["a"] * 5 + ["b"], "t_start": [0.0, 1, 2, 3, 4, 0], "t_end": [0.5, 1.5, 2.5, 3.5,
                                                                                                  4.5, 0.5]})
    other = pd.DataFrame({"part_id": ["a", "a"], "t_start": [1.2, 2.0], "t_end": [2.2, 2.9]})
    assert _overlaps(meta, other).tolist() == [False, True, True, False, False, False]


def test_rotation_undoes_a_rotated_mounting():
    from accelcluster.features import ProcessingOptions, features, world_features

    rng = np.random.default_rng(5)
    n = 4000
    raw = np.zeros((n, 9))
    raw[:, 0:3] = rng.normal(0, 800, (n, 3)) + [-7000.0, 300.0, -2500.0]  # acc counts, gravity mostly on -x
    raw[:, 3:6] = rng.normal(0, 3000, (n, 3))
    ang = np.radians(25.0)  # a 25° pitch about y, like a different mounting angle
    r = np.array([[np.cos(ang), 0, np.sin(ang)], [0, 1, 0], [-np.sin(ang), 0, np.cos(ang)]])
    tilted = raw.copy()
    tilted[:, 0:3] = raw[:, 0:3] @ r.T
    tilted[:, 3:6] = raw[:, 3:6] @ r.T
    opt = ProcessingOptions(medfilt="none")  # the per-axis median is not rotation-equivariant
    np.testing.assert_allclose(features(tilted, opt, rotation=r.T), features(raw, opt), atol=1e-9)
    np.testing.assert_allclose(world_features(tilted, opt, rotation=r.T), world_features(raw, opt), atol=1e-5)
    assert not np.allclose(features(tilted, opt), features(raw, opt))


def test_manual_highpass_with_the_sign_fixed_matches_butter_filter_and_the_matlab_gains():
    import pytest
    from scipy import signal

    from accelcluster.features import _highpass

    fs, fc = 200.0, 0.5
    b, a = signal.butter(1, fc / (fs / 2), "high")
    rng = np.random.default_rng(1)
    x = np.cumsum(rng.normal(0, 1e-3, 20_000)) + rng.normal(0, 0.05, 20_000) - 0.9
    ref = np.r_[0.0, signal.lfilter(b, a, x[1:], zi=[b[1] * x[0]])[0]]  # the manual code starts from y(1) = 0
    np.testing.assert_allclose(_highpass(x, "manual"), ref, atol=1e-12)
    t = np.arange(0, 300, 1 / fs)
    gains = {}
    for f in (0.5, 99.0):
        s = np.sin(2 * np.pi * f * t)
        keep = t > 60
        gains[f] = {m: np.sqrt(np.mean(_highpass(s, m)[keep] ** 2) / np.mean(s[keep] ** 2)) for m in
                    ("manual", "legacy_manual")}
    # MATLAB R2019a on the patched / current processData.m: 0.7071 / 0.0079 at 0.5 Hz, 1.0000 / 56.937 at 99 Hz
    assert gains[0.5]["manual"] == pytest.approx(0.7071, abs=1e-3)
    assert gains[0.5]["legacy_manual"] == pytest.approx(0.0079, abs=1e-3)
    assert gains[99.0]["manual"] == pytest.approx(1.0, abs=1e-3)
    assert gains[99.0]["legacy_manual"] == pytest.approx(56.937, rel=1e-3)


def test_arena_names_from_both_mitopark_cohorts_and_the_wildtype_data():
    from accelcluster.dataset import arena_of

    cases = {
        "021125_20_3D_arenaL_061025": "3d_low", "021125_20_3d_arenam_062025": "3d_mid",
        "021125_20_3d_arenah_080825": "3d_high", "021125_20_open_arena_053025": "open",
        "021125_20_restricted_arena_051925": "restricted", "Climbing_011625_8_open_arena_052225": "open",
        "042025_1mp_3d_arenah_062725w8": "3d_high", "030926_f6mp_3d_arena_h_052926wk16": "3d_high",
        "030926_f6mp_large_open_field_052726wk16": "large_open_field", "042025_2mp_high_tier_101625w24": "3d_high",
        "042025_1mp_high_arena_101625w24_post_saline": "3d_high", "042025_1mp_3d_arena_high_tier_x": "3d_high",
        "021626_2_mitop_large_high_tier_w20": "3d_high", "042025_1mp_open_arena_101725w24_pre_ldopa": "open",
        "011625_2_restriced_arena_040725": "restricted", "3d_arena_high_030926wk8": "3d_high",
    }
    assert {k: arena_of(k) for k in cases} == cases
