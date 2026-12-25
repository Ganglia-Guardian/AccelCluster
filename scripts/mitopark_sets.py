"""MitoPark analysis sets (SPEC "MitoPark longitudinal protocol"): the session table with the inclusion rules, and the
vocabulary fitting sets of designs A (cohort 1 only) and B (both cohorts). Genotype-blind: it never reads genotype.

    python scripts/mitopark_sets.py --cohort mp1=/work/ac-out/mp1/legacy --cohort mp2=/work/ac-out/mp2/legacy \
        --qc mp1=/work/reports/mitopark-qc-2026-11-18/sessions_mp1.csv \
        --qc mp2=/work/reports/mitopark-qc-2026-11-18/sessions_mp2.csv --out /work/ac-out/mitopark

Writes ``<out>/sessions.csv``: every session (= recording) with week, arena, drug tags, QC flags
(scripts/session_qc.py), primary-window coverage, whether it is included and why not, and the start of its fitting
stretch. And ``<out>/fit-A/<mouse>/``, ``<out>/fit-B/<mouse>/``: per-animal output dirs holding only the fitting windows
(``decoded`` links to the source dir), read by ac-stability / ac-level-stability like any cohort dir.

Time in session = time since the start of the session's first part (part start from its Harp file name, plus the
window's time within the part), so sessions split over several logs are timed correctly.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from accelcluster.dataset import Dataset, session_time

PRIMARY_S = 1800.0  # minutes 0-30
MIN_COVERAGE = 0.9  # of the primary window's possible windows
STRETCH_S = 300.0  # fitting stretch per session (two 150 s blocks for the split halves)
GRID_S = 150.0
SEED = 20261118
DESIGNS = {"A": ["mp1"], "B": ["mp1", "mp2"]}


def _kv(items: list[str]) -> dict[str, Path]:
    return {k: Path(v) for k, v in (s.split("=", 1) for s in items)}


def session_windows(mdir: Path) -> pd.DataFrame:
    """Windows of one animal with ``tis`` (seconds since the start of their session) and the session's step."""
    dec = json.loads((mdir / "decode.manifest.json").read_text())
    start = {p["part_id"]: pd.Timestamp(p["start"]) for p in dec["parts"]}
    first: dict[str, pd.Timestamp] = {}
    for p in dec["parts"]:
        first[p["recording"]] = min(first.get(p["recording"], start[p["part_id"]]), start[p["part_id"]])
    ds = Dataset(mdir)
    w = ds.windows[["window", "part_id", "recording", "t_start"]].copy()
    w["part_start"] = w["part_id"].map(start)
    w["session_start"] = w["recording"].map(first)
    w["tis"] = session_time(ds)
    return w


def choose_stretch(ws: pd.DataFrame, step: float, rng: np.random.Generator) -> float | None:
    """A random 5-min stretch of minutes 0-30 on the 150 s grid, inside one part and >= 90% covered."""
    ok = []
    for s in np.arange(0.0, PRIMARY_S - STRETCH_S + 1e-9, GRID_S):
        sel = ws[(ws["tis"] >= s) & (ws["tis"] < s + STRETCH_S)]
        if sel["part_id"].nunique() == 1 and len(sel) * step >= MIN_COVERAGE * STRETCH_S:
            ok.append(float(s))
    return float(rng.choice(ok)) if ok else None


def write_subset(src: Path, dst: Path, mask: np.ndarray) -> int:
    """A per-animal output dir with only the windows in ``mask`` (rows of the source windows table)."""
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    w = pd.read_parquet(src / "windows.parquet")
    w.loc[mask].reset_index(drop=True).to_parquet(dst / "windows.parquet", index=False)
    np.save(dst / "hist.npy", np.load(src / "hist.npy")[mask])
    keep = set(w.loc[mask, "part_id"])
    dec = json.loads((src / "decode.manifest.json").read_text())
    dec["parts"] = [p for p in dec["parts"] if p["part_id"] in keep]
    dec["subset_of"] = str(src)
    (dst / "decode.manifest.json").write_text(json.dumps(dec, indent=1))
    wm = json.loads((src / "windows.manifest.json").read_text())
    wm["n_windows"] = int(mask.sum())
    wm["subset_of"] = str(src)
    (dst / "windows.manifest.json").write_text(json.dumps(wm, indent=1))
    os.symlink(os.path.relpath(src / "decoded", dst), dst / "decoded", target_is_directory=True)
    return int(mask.sum())


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cohort", action="append", required=True, help="name=dir of per-animal outputs")
    ap.add_argument("--qc", action="append", required=True, help="name=session_qc.py table of that cohort")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--exclude", type=Path, default=None,
                    help="csv with mouse, recording, reason: sessions to drop after the fitting stretches are drawn, "
                         "so every other session keeps the stretch it had without the exclusion (sensitivity runs)")
    a = ap.parse_args(argv)
    cohorts, qcs = _kv(a.cohort), _kv(a.qc)
    rng = np.random.default_rng(SEED)
    sessions, windows = [], {}
    for name, root in cohorts.items():
        qc = pd.read_csv(qcs[name], dtype={"tags": str, "qc_flags": str}, keep_default_na=False)
        for mdir in sorted(p for p in root.iterdir() if (p / "windows.parquet").exists()):
            w = session_windows(mdir)
            windows[mdir.name] = (mdir, w)
            for r in qc[qc["mouse"] == mdir.name].itertuples():
                ws = w[w["recording"] == r.recording]
                d = np.diff(ws["t_start"].to_numpy())
                step = float(np.median(d[d > 0])) if (d > 0).any() else 0.3
                cov = ((ws["tis"] >= 0) & (ws["tis"] < PRIMARY_S)).sum() * step / PRIMARY_S
                sessions.append({"cohort": name, "mouse": mdir.name, "recording": r.recording,
                                 "start": ws["session_start"].min() if len(ws) else pd.NaT,
                                 "week": r.week, "arena": r.arena, "tags": r.tags, "qc_flags": r.qc_flags,
                                 "dropped_pct": r.dropped_pct,
                                 "sensor_off_min": getattr(r, "sensor_off_min", 0.0),
                                 "hours": r.hours, "coverage_0_30": round(cov, 3),
                                 "step": step})
    s = pd.DataFrame(sessions).sort_values(["mouse", "start"]).reset_index(drop=True)
    reason = []
    for r in s.itertuples():
        why = []
        if r.tags:
            why.append(f"drug session ({r.tags})")
        if r.qc_flags:
            why.append(f"qc: {r.qc_flags}")
        if r.coverage_0_30 < MIN_COVERAGE:
            off = f" (board off the animal {r.sensor_off_min:g} min)" if r.sensor_off_min > 0 else ""
            why.append(f"minutes 0-30 covered {r.coverage_0_30:.0%}{off}")
        reason.append("; ".join(why))
    s["reason"] = reason
    ok = s["reason"] == ""
    first = s[ok].groupby(["mouse", "week", "arena"])["start"].transform("min")
    later = ok & (s["start"] > first.reindex(s.index))
    s.loc[later, "reason"] = "later repeat of this week and arena"
    s["included"] = s["reason"] == ""
    s["fit_start_s"] = np.nan
    for i in s.index[s["included"]]:
        mdir, w = windows[s.at[i, "mouse"]]
        st = choose_stretch(w[w["recording"] == s.at[i, "recording"]], s.at[i, "step"], rng)
        s.at[i, "fit_start_s"] = np.nan if st is None else st
    if a.exclude is not None:
        ex = pd.read_csv(a.exclude)
        for r in ex.itertuples():
            hit = (s["mouse"] == r.mouse) & (s["recording"] == r.recording)
            if hit.sum() != 1:
                raise ValueError(f"--exclude: {r.mouse} / {r.recording} matches {int(hit.sum())} sessions, not 1")
            s.loc[hit, ["reason", "included", "fit_start_s"]] = [f"excluded: {r.reason}", False, np.nan]
    a.out.mkdir(parents=True, exist_ok=True)
    s.drop(columns="step").to_csv(a.out / "sessions.csv", index=False)
    print(f"{len(s)} sessions, {int(s['included'].sum())} included; no fitting stretch: "
          f"{int((s['included'] & s['fit_start_s'].isna()).sum())}")
    print(s[~s["included"]].groupby("cohort")["reason"].value_counts().to_string())
    for design, members in DESIGNS.items():
        n = 0
        for mouse, (mdir, w) in windows.items():
            si = s[(s["mouse"] == mouse) & s["included"] & s["fit_start_s"].notna() & s["cohort"].isin(members)]
            if si.empty:
                continue
            st = w["recording"].map(dict(zip(si["recording"], si["fit_start_s"], strict=True)))
            mask = (st.notna() & (w["tis"] >= st) & (w["tis"] < st + STRETCH_S)).to_numpy()
            n += write_subset(mdir, a.out / f"fit-{design}" / mouse, mask)
        print(f"fit-{design}: {n} windows")


if __name__ == "__main__":
    main()
