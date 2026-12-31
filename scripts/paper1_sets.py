"""Paper 1 (five arenas, wildtype) analysis sets: session table with the inclusion rules, and the fitting set of the
shared dictionary (SPEC "Paper 1 protocol"). Computes no behavioural readout.

    python scripts/paper1_sets.py --root /work/ac-out/paper1

Reads ``<root>/r1|r2/<mouse>/`` and ``<root>/session_qc_r1|r2.csv`` (scripts/session_qc.py). Writes ``sessions.csv``
(every session, whether it is included and why not) and ``fit/<mouse>/`` (round 1 only: the fitting windows of mice with
all five arenas). Rounds have no weeks, so session_qc's ``week_unresolved`` flag is ignored. Its ``board_axes`` flag
comes from 10-min samples that can fall on a curled-up resting mouse, so the board is checked here on the first hour's
moving windows instead (SPEC Paper 1 amendment 1).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from mitopark_sets import MIN_COVERAGE, session_windows, write_subset  # noqa: E402

FLAT, TERRAIN = ("restricted", "open"), ("3d_low", "3d_mid", "3d_high")
ARENAS = (*FLAT, *TERRAIN)
WINDOW_S = 3600.0  # primary time window: the first recorded hour of the session (gaps between files don't count)
MAX_ELAPSED_S = 5400.0  # ... which must be complete within 90 min of the session's start
MOVING_DPS = 5.0  # gyro-y SD of a moving window, for the board check
STRETCH_S = 300.0  # fitting stretches on a 5-min grid; two 150 s blocks each for the split halves
N_STRETCH = 6
SEED = 20261231


def recorded_time(w: pd.DataFrame, step: float = 0.3) -> np.ndarray:
    """Seconds of usable recording before each window within its session (windows in time order, gaps skipped)."""
    return w.groupby("recording")["tis"].rank(method="first").to_numpy() * step - step


def lateral_axis(k: pd.DataFrame) -> str:
    """Device axis that gravity points along least while the mouse moves: y when the board sits correctly."""
    m = k[k["gyro_y_sd"] > MOVING_DPS]
    return "xyz"[int(np.argmin([(m[c] ** 2).mean() for c in ("pitch", "g_y", "g_z")]))] if len(m) else ""


def fit_stretches(ws: pd.DataFrame, rng: np.random.Generator) -> list[tuple[float, float]]:
    """``N_STRETCH`` random 5-min stretches (start, end in ``tis``) of the first recorded hour, each inside one part and
    >= 90% covered. The grid starts at every part's first window, so split-half blocks line up with it."""
    ok = []
    for _, g in ws[ws["rec_s"] < WINDOW_S].groupby("part_id"):
        t = g["tis"].to_numpy()
        for s in np.arange(t.min(), t.max(), STRETCH_S):
            if ((t >= s) & (t < s + STRETCH_S)).sum() * 0.3 >= MIN_COVERAGE * STRETCH_S:
                ok.append((float(s), float(s + STRETCH_S)))
    pick = rng.choice(len(ok), N_STRETCH, replace=False) if len(ok) >= N_STRETCH else []
    return [ok[i] for i in sorted(pick)]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--no-fit", action="store_true", help="only the session table")
    a = ap.parse_args(argv)
    rows, windows = [], {}
    for rnd in ("r1", "r2"):
        qc = pd.read_csv(a.root / f"session_qc_{rnd}.csv", keep_default_na=False)
        for mdir in sorted(p for p in (a.root / rnd).iterdir() if (p / "windows.parquet").exists()):
            w = session_windows(mdir)
            w["rec_s"] = recorded_time(w)
            kin = pd.read_parquet(mdir / "kinematics.parquet", columns=["pitch", "g_y", "g_z", "gyro_y_sd"])
            windows[rnd, mdir.name] = (mdir, w)
            for r in qc[qc["mouse"] == mdir.name].itertuples():
                ws = w[w["recording"] == r.recording]
                flags = [f for f in str(r.qc_flags).split(";") if f not in ("", "week_unresolved", "board_axes")]
                hour = ws[ws["rec_s"] < WINDOW_S]
                cov = len(hour) * 0.3 / WINDOW_S
                elapsed = float(hour["tis"].max()) if len(hour) else np.nan
                axis = lateral_axis(kin.loc[hour.index])
                why = [f"qc: {f}" for f in flags]
                if r.arena not in ARENAS:
                    why.append(f"arena {r.arena}")
                if cov < MIN_COVERAGE:
                    why.append(f"only {cov * 60:.0f} min recorded")
                elif elapsed > MAX_ELAPSED_S:
                    why.append(f"first recorded hour took {elapsed / 60:.0f} min")
                if axis != "y":
                    why.append(f"board lateral axis {axis or 'unknown'}")
                rows.append({"round": rnd, "mouse": mdir.name, "arena": r.arena, "recording": r.recording,
                             "start": ws["session_start"].min() if len(ws) else pd.NaT, "hours": r.hours,
                             "dropped_pct": r.dropped_pct, "sensor_off_min": r.sensor_off_min,
                             "recorded_min": round(cov * 60, 1), "elapsed_min": round(elapsed / 60, 1),
                             "reason": "; ".join(why)})
    s = pd.DataFrame(rows).sort_values(["round", "mouse", "start"]).reset_index(drop=True)
    ok = s["reason"] == ""
    first = s[ok].groupby(["round", "mouse", "arena"])["start"].transform("min").reindex(s.index)
    s.loc[ok & (s["start"] > first), "reason"] = "later repeat of this arena"
    s["included"] = s["reason"] == ""
    n = s[s["included"]].groupby(["round", "mouse"])["arena"].nunique()
    s["complete"] = [n.get((r.round, r.mouse), 0) == len(ARENAS) for r in s.itertuples()]
    s.to_csv(a.root / "sessions.csv", index=False)
    print(s.groupby("round").agg(sessions=("included", "size"), included=("included", "sum")).to_string())
    print("mice with all five arenas:", s[s["complete"]].groupby("round")["mouse"].nunique().to_dict())
    cols = ["round", "mouse", "arena", "hours", "recorded_min", "elapsed_min", "reason"]
    print(s.loc[~s["included"], cols].to_string())
    if a.no_fit:
        return
    rng, total = np.random.default_rng(SEED), 0
    for mouse in sorted(s.loc[s["complete"] & (s["round"] == "r1"), "mouse"].unique()):
        mdir, w = windows["r1", mouse]
        mask = np.zeros(len(w), bool)
        for r in s[(s["round"] == "r1") & (s["mouse"] == mouse) & s["included"]].itertuples():
            here = (w["recording"] == r.recording).to_numpy()
            st = fit_stretches(w[here], rng)
            if not st:
                raise ValueError(f"{mouse} {r.arena}: fewer than {N_STRETCH} usable stretches")
            tis = w["tis"].to_numpy()
            for t0, t1 in st:
                mask |= here & (tis >= t0) & (tis < t1)
        total += write_subset(mdir, a.root / "fit" / mouse, mask)
    print(f"fit: {total} windows")


if __name__ == "__main__":
    main()
