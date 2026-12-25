"""Detect when the IMU board is not on the animal (fell off, taken off, or another board logged).

A detached board is motionless, but so is a sleeping mouse. What separates them is breathing: it moves a head-mounted
gyroscope by about 0.6-3 deg/s within every second, while a board lying on a surface shows electronic noise
(~0.11 deg/s for most boards, up to ~0.55 for a noisy one). "Still and level" is not enough: mice also sleep with
the head turned so that the board is level, for up to ~2 min (LABNOTES "Sensor-off detector", 1,440 h of recordings).

Per second of a part: ``gyro_sd`` = norm of the three gyroscope SDs (deg/s), ``acc_sd`` = same for the accelerometer
(g), ``g_z`` = board z component of the gravity direction. All three get an 11 s running median, so a nudge of a few
seconds doesn't split an event. The board is off during a run of

- *noise*: gyro_sd < 0.3 with the board roughly level (|g_z| > 0.85) for >= 30 s;
- *level*: gyro_sd < 0.6 with |g_z| > 0.9 for >= 60 s; or
- *silent*: gyro_sd < 0.3 in any orientation for >= 300 s. Mice in a normal head posture reach 137 s, so a board
  resting on its edge is only called after 5 min.

Events grow over adjoining seconds that are still and level (gyro_sd < 1), merge when <= 60 s apart, reach the
part's start or end when <= 60 s from it, and get 30 s on each side for the handling (the board coming off, being
picked up or put back). Brief removals without a still period are not detected.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

ACC_LSB_G = 8192.0  # ±4 g, 16 bit
GYR_LSB_DPS = 32.768  # ±1000 °/s, 16 bit


@dataclass(frozen=True)
class SensorOffOptions:
    noise_gyro_dps: float = 0.3
    noise_gz: float = 0.85
    noise_min_s: int = 30
    level_gz: float = 0.9
    level_gyro_dps: float = 0.6
    level_min_s: int = 60
    silent_min_s: int = 300
    acc_sd_g: float = 0.02
    grow_gyro_dps: float = 1.0
    merge_s: int = 60
    pad_s: int = 30
    smooth_s: int = 11
    min_samples: int = 50  # per second; fewer (radio loss) = unknown, never evidence that the board is off

    def to_json(self) -> dict:
        return asdict(self)


def per_second(t: np.ndarray, values: np.ndarray) -> pd.DataFrame:
    """``values``: decoded motion columns (acc xyz, gyr xyz, ...). One row per second since ``t[0]`` (gaps = NaN)."""
    sec = np.floor(t - t[0]).astype(np.int64)
    d = pd.DataFrame(np.column_stack([values[:, :3] / ACC_LSB_G, values[:, 3:6] / GYR_LSB_DPS]),
                     columns=["ax", "ay", "az", "gx", "gy", "gz"])
    g = d.groupby(sec)
    m, sd = g[["ax", "ay", "az"]].mean(), g.std()
    out = pd.DataFrame({
        "gyro_sd": np.sqrt((sd[["gx", "gy", "gz"]] ** 2).sum(axis=1, skipna=False)),
        "acc_sd": np.sqrt((sd[["ax", "ay", "az"]] ** 2).sum(axis=1, skipna=False)),
        "g_z": m["az"] / np.sqrt((m ** 2).sum(axis=1)), "n": g.size()})
    out = out.reindex(np.arange(sec[-1] + 1))
    out["n"] = out["n"].fillna(0).astype(int)
    return out.rename_axis("sec").reset_index()


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    e = np.flatnonzero(np.diff(np.r_[0, mask.astype(np.int8), 0]))
    return list(zip(e[0::2].tolist(), e[1::2].tolist(), strict=True))


def off_events(b: pd.DataFrame, opt: SensorOffOptions | None = None) -> list[dict]:
    """Events ``{start_s, end_s, core_s, kind}`` in seconds since the part's first sample, from ``per_second``.
    ``core_s`` = seconds in the runs that triggered it; ``kind`` = the tiers that did, joined by +."""
    o = opt or SensorOffOptions()
    n = len(b)
    x = b[["gyro_sd", "acc_sd", "g_z"]].where(b["n"] >= o.min_samples)
    s = x.rolling(o.smooth_s, center=True, min_periods=o.smooth_s // 2 + 1).median()
    gy, gz = s["gyro_sd"].to_numpy(), s["g_z"].abs().to_numpy()
    still, level = (s["acc_sd"] < o.acc_sd_g).to_numpy(), gz > o.level_gz
    quiet = still & (gy < o.noise_gyro_dps)
    tiers = {"noise": (quiet & (gz > o.noise_gz), o.noise_min_s),
             "level": (still & level & (gy < o.level_gyro_dps), o.level_min_s),
             "silent": (quiet, o.silent_min_s)}
    seeds = [(i, j, k) for k, (m, mn) in tiers.items() for i, j in _runs(m) if j - i >= mn]
    if not seeds:
        return []
    grow = still & level & (gy < o.grow_gyro_dps)
    seed_mask = np.zeros(n, dtype=bool)
    for i, j, _ in seeds:
        seed_mask[i:j] = True
    spans: list[list[int]] = []
    for i, j in _runs(grow | seed_mask):
        if not seed_mask[i:j].any():
            continue
        i, j = (0 if i <= o.merge_s else i), (n if n - j <= o.merge_s else j)
        if spans and i - spans[-1][1] <= o.merge_s:
            spans[-1][1] = max(spans[-1][1], j)
        else:
            spans.append([i, j])
    out = []
    for i, j in spans:
        kinds = {k for a, c, k in seeds if a < j and c > i}
        out.append({"start_s": max(i - o.pad_s, 0), "end_s": min(j + o.pad_s, n), "core_s": int(seed_mask[i:j].sum()),
                    "kind": "+".join(sorted(kinds))})
    return out


def windows_off(t_start: np.ndarray, t_end: np.ndarray, t0: float, events: list[dict]) -> np.ndarray:
    """Windows [t_start, t_end] that overlap an event (event seconds count from ``t0``, the part's first sample)."""
    off = np.zeros(len(t_start), dtype=bool)
    for e in events:
        off |= (t_end >= t0 + e["start_s"]) & (t_start < t0 + e["end_s"])
    return off
