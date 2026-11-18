"""Motion cleaning, signal processing, features and window histograms.

Ports (in order): stitched.py ``add_na_rows`` + ``clean_trunc_motion_data`` → MATLAB
``processData`` → ``findFeatures*`` → ``runBuildMatrix`` (option 2, constant windows).
Deviations from MATLAB are selected by ``ProcessingOptions`` and documented in docs/DEVIATIONS.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import signal

FS = 200.0
WIN = 60  # samples per window (VPAPPAxes.m winVectors)
COUNTER_MOD = 128
MAX_LOSS_PCT = 10.0  # clean_trunc_motion_data percentage_cutoff

# hardHistNew.mat inner edges (outer -inf/inf implied). Feature 4 edges are in log space.
HARD_EDGES: tuple[np.ndarray, ...] = (  # exact values from hardHistNew.mat (MATLAB linspace rounding)
    np.array([-1.0, -0.7777777777777778, -0.5555555555555556, -0.33333333333333337, -0.11111111111111116,
              0.11111111111111116, 0.33333333333333326, 0.5555555555555556, 0.7777777777777777, 1.0]),
    np.array([-1.5, -1.2222222222222223, -0.9444444444444444, -0.6666666666666666, -0.38888888888888884,
              -0.11111111111111116, 0.16666666666666674, 0.4444444444444444, 0.7222222222222223, 1.0]),
    np.array([-100.0, -50.0, 0.0, 50.0, 100.0]),
    np.array([-3.0]),
)  # equality with the .mat is asserted in tests/test_features.py
LOG_FEATURE = (False, False, False, True)


@dataclass(frozen=True)
class ProcessingOptions:
    acc_range_g: float = 4.0
    gyr_range_dps: float = 1000.0
    highpass: Literal["filtfilt", "legacy_manual", "manual"] = "filtfilt"  # DEV-006
    medfilt: Literal["zeropad", "legacy_shrink", "none"] = "zeropad"  # DEV-006; "none" for F4
    arena: Literal["3d", "of_sb"] = "3d"
    connection: Literal["wireless", "wired"] = "wireless"
    feature_set: Literal["legacy", "world", "rhythm"] = "legacy"  # LABNOTES iteration 4 (F2; rhythm = F3)
    lateral_axis: int | None = None  # device axis nearest body lateral; None = axes.axis_map(connection, arena)
    world_bins: int = 8  # quantile bins per world feature


@dataclass
class CleanMotion:
    t: np.ndarray  # (n,) seconds, kept samples only
    raw: np.ndarray  # (n, 9) acc xyz, gyr xyz, mag xyz (interpolated, rounded)
    window_start: np.ndarray  # (n_windows,) index into t of each kept window's first sample
    dropped_window_t: np.ndarray  # (n_dropped,) start times of windows dropped for loss
    n_inserted: int  # samples inserted for counter gaps


def clean_motion(t: np.ndarray, values: np.ndarray, win: int = WIN, max_loss_pct: float = MAX_LOSS_PCT) -> CleanMotion:
    """Insert NaN samples at counter gaps, drop windows with > max_loss_pct missing, interpolate.

    ``values``: (n, 10) int columns acc3, gyr3, mag3, counter (decoded register 34).
    """
    counter = values[:, 9].astype(np.int64)
    gaps = (counter[1:] - counter[:-1]) % COUNTER_MOD
    missing = np.where(gaps > 1, gaps - 1, 0)
    n_out = len(t) + int(missing.sum())
    pos = np.arange(len(t)) + np.concatenate([[0], np.cumsum(missing)])
    full_t = np.empty(n_out)
    full_v = np.full((n_out, 9), np.nan)
    real = np.zeros(n_out, dtype=bool)
    full_t[pos] = t
    full_v[pos] = values[:, :9]
    real[pos] = True
    for i in np.flatnonzero(missing):
        k = missing[i] + 1
        step = (t[i + 1] - t[i]) / k
        full_t[pos[i] + 1 : pos[i + 1]] = t[i] + step * np.arange(1, k)

    n_win = n_out // win
    loss_pct = 100.0 * (1.0 - real[: n_win * win].reshape(n_win, win).sum(axis=1) / win)
    keep_win = loss_pct <= max_loss_pct
    keep = np.repeat(keep_win, win)
    kt = full_t[: n_win * win][keep]
    kv = full_v[: n_win * win][keep]
    # pandas interpolate(method='linear') on row index, forward only; then round
    idx = np.arange(len(kv))
    for c in range(9):
        col = kv[:, c]
        ok = ~np.isnan(col)
        if ok.any() and not ok.all():
            first = np.flatnonzero(ok)[0]
            fill = ~ok & (idx > first)
            col[fill] = np.interp(idx[fill], idx[ok], col[ok])
    kv = np.round(kv)
    starts = np.arange(int(keep_win.sum())) * win
    dropped_t = full_t[: n_win * win].reshape(n_win, win)[~keep_win, 0]
    return CleanMotion(kt, kv, starts, dropped_t, int(missing.sum()))


def _medfilt(x: np.ndarray, mode: str, k: int = 7) -> np.ndarray:
    """Per-axis median. Note: nonlinear per axis, so not rotation-equivariant (its effect depends on mounting)."""
    if mode == "none":
        return x.astype(np.float64)
    if mode == "zeropad":  # MATLAB medfilt1 default ('zeropad'), identical to scipy.signal.medfilt
        return signal.medfilt(x, k)
    half = k // 2  # processData.m myMedFilt1: window shrinks at the edges
    pad = np.pad(x, half, constant_values=np.nan)
    win = np.lib.stride_tricks.sliding_window_view(pad, k)
    return np.nanmedian(win, axis=1)


def _highpass(x: np.ndarray, mode: str, fc: float = 0.5, fs: float = FS) -> np.ndarray:
    if mode == "filtfilt":  # original processData.m (2025-09): butter(1, fc/(fs/2), 'high') + filtfilt
        b, a = signal.butter(1, fc / (fs / 2), "high")
        return signal.filtfilt(b, a, x, padtype="odd", padlen=3 * (max(len(a), len(b)) - 1))
    # processData.m since 2026-03-28: butter_highpass_manual, forward-only. "legacy_manual" keeps its sign error on the
    # feedback term (pole at -0.984); "manual" is the same filter with the sign fixed (branch fix/highpass-sign), which
    # equals butter(1, fc/(fs/2), 'high') + filter(b, a, x) after the first sample.
    if mode not in ("legacy_manual", "manual"):
        raise ValueError(f"unknown highpass mode {mode!r}")
    k = np.tan(np.pi * fc / fs)
    norm = 1.0 / (1.0 + k)
    b0, b1 = norm, -norm
    a1 = (1.0 - k) * norm if mode == "legacy_manual" else -(1.0 - k) * norm
    y = np.zeros_like(x, dtype=np.float64)  # MATLAB loop starts at n=2 with y(1)=0
    y[1:] = signal.lfilter([b0, b1], [1.0, a1], x[1:], zi=[b1 * x[0]])[0]
    return y


def _scaled(raw: np.ndarray, opt: ProcessingOptions, rotation: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """Acceleration (g) and angular velocity (dps) in device axes, optionally rotated by the 3x3 ``rotation``
    (``acc @ R.T``; a per-animal mounting correction, LABNOTES 4i). Applied before every filter and feature."""
    acc = raw[:, 0:3] * (opt.acc_range_g / 32768.0)
    gyr = raw[:, 3:6] * (opt.gyr_range_dps / 32768.0)
    if rotation is not None:
        r = np.asarray(rotation, dtype=float)
        acc, gyr = acc @ r.T, gyr @ r.T
    return acc, gyr


def features(raw: np.ndarray, opt: ProcessingOptions, rotation: np.ndarray | None = None) -> np.ndarray:
    """processData + findFeatures*. Returns (n, 4) feature matrix (feature 4 is log)."""
    acc, gyr = _scaled(raw, opt, rotation)
    x = _medfilt(acc[:, 0], opt.medfilt)
    y = _medfilt(-acc[:, 1], opt.medfilt)
    z = _medfilt(acc[:, 2], opt.medfilt)
    gx, gy, gz = (_medfilt(gyr[:, i], opt.medfilt) for i in range(3))
    xb, yb, zb = (_highpass(v, opt.highpass) for v in (x, y, z))
    x_ga, y_ga = x - xb, y - yb
    with np.errstate(divide="ignore"):
        log_tot_ba = np.log(np.sqrt(xb**2 + yb**2 + zb**2))
    if opt.arena == "3d" and opt.connection == "wireless":
        cols = (-x_ga, -z, -gz, log_tot_ba)  # findFeaturesWireless3DArena
    elif opt.arena == "3d" and opt.connection == "wired":
        cols = (y_ga, z, gz, log_tot_ba)  # findFeaturesWired3DArena
    elif opt.connection == "wireless":
        cols = (-x_ga, -z, -gz, log_tot_ba)  # findFeaturesWirelessTJT
    else:
        cols = (x_ga, y, gy, log_tot_ba)  # findFeaturesWiredTJT
    return np.column_stack(cols)


WORLD_NAMES = ("g_x", "g_y", "g_z", "a_vert", "a_horiz", "w_yaw", "w_pitch", "w_roll")


def world_features(raw: np.ndarray, opt: ProcessingOptions, rotation: np.ndarray | None = None) -> np.ndarray:
    """Gravity-aligned features (LABNOTES iteration 4, F2). Returns (n, 8) float32 in WORLD_NAMES order.

    Device frame as recorded (acc and gyro in the same right-handed frame; MATLAB's acc-y flip is not applied).
    Same median filter and gravity split as the legacy chain. ĝ = GA/‖GA‖ (unit gravity direction in device axes):
    g_x, g_y, g_z = orientation (no angle wrap); a_vert = BA·ĝ; a_horiz = ‖BA − a_vert ĝ‖; w_yaw = ω·ĝ (rotation
    about world vertical). The rest of ω is split about the horizontal lateral axis l (``lateral_axis``, default
    from ``axes.axis_map(connection, arena)``, projected off ĝ): w_pitch = ω·l, w_roll = ω·(ĝ × l). All but the
    pitch/roll split are independent of how the device sits on the animal, except through the per-axis median
    filter, which is nonlinear (use ``medfilt="none"`` for exact invariance).
    """
    acc, gyr = _scaled(raw, opt, rotation)
    med = np.column_stack([_medfilt(acc[:, i], opt.medfilt) for i in range(3)])
    w = np.column_stack([_medfilt(gyr[:, i], opt.medfilt) for i in range(3)])
    ba = np.column_stack([_highpass(med[:, i], opt.highpass) for i in range(3)])
    ga = med - ba
    g = ga / np.maximum(np.linalg.norm(ga, axis=1, keepdims=True), 1e-9)
    a_v = (ba * g).sum(1)
    a_h = np.linalg.norm(ba - a_v[:, None] * g, axis=1)
    w_yaw = (w * g).sum(1)
    from .axes import axis_map

    li = opt.lateral_axis if opt.lateral_axis is not None else axis_map(opt.connection, opt.arena).lateral[0]
    e = np.zeros(3)
    e[li] = 1.0
    lat = e - g[:, [li]] * g
    lat /= np.maximum(np.linalg.norm(lat, axis=1, keepdims=True), 1e-9)
    w_pitch = (w * lat).sum(1)
    w_roll = (w * np.cross(g, lat)).sum(1)
    return np.column_stack([g, a_v, a_h, w_yaw, w_pitch, w_roll]).astype(np.float32)


RHYTHM_BANDS = ((2.0, 5.0), (5.0, 10.0), (10.0, 20.0), (20.0, 40.0))  # Hz
RHYTHM_CONTEXT_S = 1.0
RHYTHM_NAMES = WORLD_NAMES + tuple(f"a_vert_{lo:g}_{hi:g}Hz" for lo, hi in RHYTHM_BANDS)


def rhythm_features(raw: np.ndarray, opt: ProcessingOptions, rotation: np.ndarray | None = None) -> np.ndarray:
    """World features plus band power of vertical acceleration (LABNOTES iteration 4e, F3). (n, 12) float32.

    Per band: a_vert band-passed (4th-order Butterworth, zero phase), then log10 RMS over a centred
    RHYTHM_CONTEXT_S window. A 0.3 s window can't hold a 2–5 Hz cycle, so the context is longer than a window.
    Orientation-invariant like a_vert.
    """
    from scipy.ndimage import uniform_filter1d

    w = world_features(raw, opt, rotation)
    a_v = w[:, 3].astype(np.float64)
    n = int(RHYTHM_CONTEXT_S * FS)
    bands = []
    for lo, hi in RHYTHM_BANDS:
        sos = signal.butter(4, [lo, hi], btype="bandpass", fs=FS, output="sos")
        p = uniform_filter1d(signal.sosfiltfilt(sos, a_v) ** 2, size=n, mode="nearest")
        bands.append(np.log10(np.sqrt(np.maximum(p, 0.0)) + 1e-6))
    return np.column_stack([w, *bands]).astype(np.float32)


def quantile_edges(feat: np.ndarray, n_bins: int, max_samples: int = 2_000_000, seed: int = 0) -> list[np.ndarray]:
    """Inner bin edges per feature at the 1/n … (n−1)/n quantiles of the pooled samples (equal-mass bins)."""
    rng = np.random.default_rng(seed)
    x = feat[rng.choice(len(feat), size=min(max_samples, len(feat)), replace=False)]
    qs = np.arange(1, n_bins) / n_bins
    return [np.unique(np.nanquantile(x[:, j], qs)) for j in range(feat.shape[1])]


def window_histograms(feat: np.ndarray, window_start: np.ndarray, win: int = WIN,
                      edges_list: tuple[np.ndarray, ...] | list[np.ndarray] = HARD_EDGES,
                      log_feature: tuple[bool, ...] = LOG_FEATURE) -> np.ndarray:
    """runBuildMatrix option 2: (n_windows, Σ bins) normalised histograms; default = MATLAB hardcoded thresholds."""
    idx = window_start[:, None] + np.arange(win)
    blocks = []
    for j, edges in enumerate(edges_list):
        v = feat[idx, j]
        if log_feature[j]:
            v = np.exp(v)
            edges = np.exp(edges)
        nb = len(edges) + 1
        b = np.searchsorted(edges, v, side="right")  # histc: edges(k) <= v < edges(k+1)
        b = np.where(np.isnan(v), nb, b)  # histc ignores NaN
        counts = np.zeros((len(window_start), nb + 1))
        np.add.at(counts, (np.repeat(np.arange(len(window_start)), win), b.ravel()), 1)
        blocks.append(counts[:, :nb] / win)
    return np.hstack(blocks)


BIN_COUNTS = tuple(len(e) + 1 for e in HARD_EDGES)  # (11, 11, 6, 2)
