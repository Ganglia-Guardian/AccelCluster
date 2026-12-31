"""Paper 1 (five arenas, wildtype) analysis sets: session table with the inclusion rules, and the fitting set of the
shared dictionary (SPEC "Paper 1 protocol"). Computes no behavioural readout.

    python scripts/paper1_sets.py --root /work/ac-out/paper1

Reads ``<root>/r1|r2/<mouse>/`` and ``<root>/session_qc_r1|r2.csv`` (scripts/session_qc.py). Writes ``sessions.csv``
(every session, whether it is included and why not) and ``fit/<mouse>/`` (round 1 only: the fitting windows of mice with
all five arenas). Rounds have no weeks, so session_qc's ``week_unresolved`` flag is ignored.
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
WINDOW_S = 3600.0  # primary time window: the first hour of the session
STRETCH_S = 300.0  # fitting stretches on a 5-min grid; two 150 s blocks each for the split halves
N_STRETCH = 6
SEED = 20261231


def coverage(tis: np.ndarray, end: float, step: float = 0.3) -> float:
    return float(((tis >= 0) & (tis < end)).sum() * step / end)


def fit_stretches(ws: pd.DataFrame, rng: np.random.Generator) -> list[float]:
    """``N_STRETCH`` random grid stretches of the first hour, each inside one part and >= 90% covered."""
    ok = []
    for s in np.arange(0.0, WINDOW_S, STRETCH_S):
        sel = ws[(ws["tis"] >= s) & (ws["tis"] < s + STRETCH_S)]
        if sel["part_id"].nunique() == 1 and len(sel) * 0.3 >= MIN_COVERAGE * STRETCH_S:
            ok.append(float(s))
    return sorted(rng.choice(ok, N_STRETCH, replace=False).tolist()) if len(ok) >= N_STRETCH else []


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
            windows[rnd, mdir.name] = (mdir, w)
            for r in qc[qc["mouse"] == mdir.name].itertuples():
                ws = w[w["recording"] == r.recording]
                flags = [f for f in str(r.qc_flags).split(";") if f and f != "week_unresolved"]
                cov = coverage(ws["tis"].to_numpy(), WINDOW_S)
                why = [f"qc: {f}" for f in flags]
                if r.arena not in ARENAS:
                    why.append(f"arena {r.arena}")
                if cov < MIN_COVERAGE:
                    why.append(f"first hour covered {cov:.0%}")
                rows.append({"round": rnd, "mouse": mdir.name, "arena": r.arena, "recording": r.recording,
                             "start": ws["session_start"].min() if len(ws) else pd.NaT, "hours": r.hours,
                             "dropped_pct": r.dropped_pct, "sensor_off_min": r.sensor_off_min,
                             "coverage_0_30": round(coverage(ws["tis"].to_numpy(), 1800.0), 3),
                             "coverage_0_60": round(cov, 3), "coverage_0_180": round(
                                 coverage(ws["tis"].to_numpy(), 10800.0), 3), "reason": "; ".join(why)})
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
    print(s.loc[~s["included"], ["round", "mouse", "arena", "hours", "coverage_0_60", "reason"]].to_string())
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
            for t in st:
                mask |= here & (tis >= t) & (tis < t + STRETCH_S)
        total += write_subset(mdir, a.root / "fit" / mouse, mask)
    print(f"fit: {total} windows")


if __name__ == "__main__":
    main()
