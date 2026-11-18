"""Clean the video centroid track: remove tracker jumps before computing speed (LABNOTES 4f).

The tracker sometimes swaps to another blob for a few frames and back: single-frame steps of 200-1,700 px in arenas
~1,000 px across, up to 1.8% of frames (3D arena L), next to real movement whose steps decay smoothly and end at
20-35 px/frame. Raw speed is then dominated by these jumps (IMU movement vs raw speed: Pearson r ~ 0).

Unsupervised, per recording:
1. Threshold T = the end of the smooth decay of the step-length histogram (10 log-spaced bins per decade, from the
   mode up): the first bin that is empty, or that rises well beyond counting noise (> 2x the previous bin + 10; a
   separate bump, e.g. a two-blob flicker at 35-50 px, is not movement).
2. Speed gate: a frame is valid when it lies within T x (frames since the last valid frame) of the last valid
   position. The allowed radius grows with the gap, so the track re-locks after a loss.
3. Invalid frames are linearly interpolated across gaps of at most ``max_gap`` frames; longer gaps stay NaN.
"""

from __future__ import annotations

import numpy as np

BINS_PER_DECADE = 10


def jump_threshold(xy: np.ndarray, floor: float = 5.0) -> float:
    """Step length (px/frame) above which a step is a tracker jump rather than movement."""
    d = np.hypot(*np.diff(xy, axis=0).T)
    d = d[np.isfinite(d) & (d > 0)]
    if len(d) < 100:
        return float("inf")
    lo, hi = np.floor(np.log10(d.min()) * BINS_PER_DECADE), np.ceil(np.log10(d.max()) * BINS_PER_DECADE)
    edges = 10 ** (np.arange(lo, hi + 1) / BINS_PER_DECADE)
    counts, edges = np.histogram(d, edges)
    k = int(np.argmax(counts))
    # walk down the decay; stop at an empty bin or at a rise well beyond counting noise (a separate bump)
    while k + 1 < len(counts) and 0 < counts[k + 1] <= 2 * counts[k] + 10:
        k += 1
    return float(max(edges[k + 1], floor))


def clean_track(xy: np.ndarray, max_gap: int = 15, threshold: float | None = None) -> tuple[np.ndarray, dict]:
    """(cleaned positions with NaN where unknown, info). ``xy``: (n_frames, 2) px, NaN where untracked."""
    xy = np.asarray(xy, dtype=float)
    t = jump_threshold(xy) if threshold is None else threshold
    n = len(xy)
    valid = np.zeros(n, dtype=bool)
    last, last_i = None, -1
    for i in range(n):  # sequential gate; a loop over frames is fine (~0.3 s per 400k frames in numpy-free Python)
        p = xy[i]
        if not np.isfinite(p).all():
            continue
        if last is None or np.hypot(*(p - last)) <= t * (i - last_i):
            valid[i] = True
            last, last_i = p, i
    out = np.full_like(xy, np.nan)
    out[valid] = xy[valid]
    idx = np.flatnonzero(valid)
    filled = 0
    if len(idx) > 1:
        gaps = np.diff(idx) - 1
        for g_start, g in zip(idx[:-1][gaps > 0], gaps[gaps > 0], strict=True):
            if g <= max_gap:
                a, b = g_start, g_start + g + 1
                w = np.arange(1, g + 1)[:, None] / (g + 1)
                out[a + 1:b] = xy[a] + w * (xy[b] - xy[a])
                filled += int(g)
    tracked = int(np.isfinite(xy).all(1).sum())
    return out, {"threshold_px": round(t, 1), "frames": n, "tracked": tracked, "rejected": tracked - int(valid.sum()),
                 "interpolated": filled, "unknown": int((~np.isfinite(out).all(1)).sum())}
