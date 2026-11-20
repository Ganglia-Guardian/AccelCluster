"""Likelihood QC flag: windows a reference HMM finds implausible (DISSeCT-style novelty, LITERATURE.md §6.4 item 4).

    ac-qc-likelihood --model <model.pkl> --fit <fit dir>... --out <data dir>... --dst <qc dir>

``--out``/``--fit`` take one or more output dirs, or dirs of per-animal output dirs (e.g. one per cohort).

Per window: log Σ_k π_k N(z | μ_k, Σ_k) under the reference model (``HMMWindows.emission_scores``). A window is *low*
when it scores below the ``q`` quantile (default 1%) of the model's own fit windows. Per session and per minute: the
share of low windows. Use the share, not the mean log-likelihood: a flat, still board (IMU off the animal) scores
*higher* than typical behaviour on average while most of its windows are still atypical (2026-11-19 checks).

Use a reference model fitted on many animals (pooled) and not on the sessions under test; windows that were in the fit
are left out of the session summary. A flag is a pointer for video review, never an exclusion rule: atypical windows
can be a sensor problem (board off, IMU not on the animal) or real, unusual behaviour (e.g. late-stage motor signs).
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import CohortDataset, Dataset, open_dataset

# Flag rule (2026-11-19, MitoPark minutes 0-30, pooled imuoff-B model): included non-drug sessions with known or
# suspected problems scored 0.14-1.0, every other included session <= 0.07. A single minute >= 0.5 happens in normal
# sessions (12 of 581), so the minute rule needs a run of them (catches a board coming off late in a long session).
FLAG_SHARE = 0.10  # session share of low windows
FLAG_MINUTE = 0.5  # a minute is flagged when at least half its windows are low ...
FLAG_RUN = 3  # ... and the session is flagged when at least this many consecutive minutes are
MIN_MINUTE_WINDOWS = 100  # of 200 in a full minute


def session_time(ds: Dataset) -> np.ndarray:
    """Seconds since the start of each window's session (recording), from the parts' start times in the decode
    manifest plus the time within the part. Rows aligned with ``ds.windows``."""
    members = ds.members if isinstance(ds, CohortDataset) else [ds]
    out = []
    for d in members:
        dec = json.loads((d.out / "decode.manifest.json").read_text())
        start = {p["part_id"]: pd.Timestamp(p["start"]) for p in dec["parts"]}
        w = pd.read_parquet(d.out / "windows.parquet", columns=["part_id", "recording", "t_start"])
        ps = w["part_id"].map(start)
        s0 = ps.groupby(w["recording"]).transform("min")
        t0 = w.groupby("part_id")["t_start"].transform("min")
        out.append(((ps - s0).dt.total_seconds() + (w["t_start"] - t0)).to_numpy())
    return np.concatenate(out)


def _keys(w: pd.DataFrame) -> pd.MultiIndex:
    mouse = w["mouse"] if "mouse" in w else pd.Series("", index=w.index)
    base = w["part_id"].astype(str).str.split("/").str[-1]  # CohortDataset may prefix part ids with the animal
    return pd.MultiIndex.from_arrays([mouse.to_numpy(), base.to_numpy(), w["t_start"].round(4).to_numpy()])


def _longest_run(minutes: np.ndarray, hit: np.ndarray) -> int:
    """Longest run of consecutive minute numbers with ``hit`` (minutes sorted)."""
    best = run = 0
    prev = None
    for m, h in zip(minutes, hit, strict=True):
        run = (run + 1 if prev is not None and m == prev + 1 else 1) if h else 0
        best, prev = max(best, run), m
    return best


def window_scores(model, ds: Dataset) -> pd.DataFrame:
    """Per window of ``ds``: mouse (if a cohort), recording, part_id, t_start, tis, ll, resid."""
    _, ll, res = model.emission_scores(model._features(ds))
    w = ds.windows
    df = pd.DataFrame({"recording": w["recording"].to_numpy(), "part_id": w["part_id"].to_numpy(),
                       "t_start": w["t_start"].to_numpy(), "tis": session_time(ds),
                       "ll": ll.astype(np.float32), "resid": res.astype(np.float32)})
    if "mouse" in w:
        df.insert(0, "mouse", w["mouse"].to_numpy())
    return df


def likelihood_qc(model, ds: Dataset, fit_ds: Dataset, q: float = 0.01, max_s: float | None = 1800.0) -> dict:
    """Score ``ds`` against ``model``; threshold = ``q`` quantile of the scores of ``fit_ds`` (the model's fit
    windows). Returns {"threshold", "windows", "per_minute", "sessions"}; sessions use windows with tis < ``max_s``
    (None = all) that are not in ``fit_ds``. ``flag`` marks sessions to review on video."""
    thr = float(np.quantile(model.emission_scores(model._features(fit_ds))[1], q))
    win = window_scores(model, ds)
    win["low"] = win["ll"] < thr
    win["in_fit"] = _keys(win).isin(_keys(fit_ds.windows))
    win["minute"] = (win["tis"] // 60).astype(int)
    by = ["mouse", "recording"] if "mouse" in win else ["recording"]
    per_min = win.groupby([*by, "minute"]).agg(n=("ll", "size"), low_share=("low", "mean"),
                                                ll_mean=("ll", "mean")).reset_index()
    prim = win[~win["in_fit"] & ((win["tis"] < max_s) if max_s is not None else True)]
    ses = prim.groupby(by).agg(n=("ll", "size"), low_share=("low", "mean"), ll_mean=("ll", "mean"),
                               resid_mean=("resid", "mean")).reset_index()
    pm = per_min[(per_min["n"] >= MIN_MINUTE_WINDOWS) & ((per_min["minute"] * 60 < max_s) if max_s else True)]
    worst = pm.groupby(by)["low_share"].max().rename("worst_minute_share")
    first = pm[pm["low_share"] >= FLAG_MINUTE].groupby(by)["minute"].min().rename("first_flagged_minute")
    runs = pm.sort_values([*by, "minute"]).groupby(by)[["minute", "low_share"]].apply(
        lambda g: _longest_run(g["minute"].to_numpy(), (g["low_share"] >= FLAG_MINUTE).to_numpy()))
    ses = (ses.merge(worst.reset_index(), on=by, how="left").merge(first.reset_index(), on=by, how="left")
           .merge(runs.rename("flagged_minute_run").reset_index(), on=by, how="left"))
    ses["flagged_minute_run"] = ses["flagged_minute_run"].fillna(0).astype(int)
    ses["flag"] = (ses["low_share"] >= FLAG_SHARE) | (ses["flagged_minute_run"] >= FLAG_RUN)
    ses = ses.sort_values("low_share", ascending=False).reset_index(drop=True)
    return {"threshold": thr, "windows": win, "per_minute": per_min, "sessions": ses}


def _open(paths: list[Path]) -> Dataset:
    """One dataset over several output dirs, or dirs of per-animal output dirs (one per cohort)."""
    if len(paths) == 1:
        return open_dataset(paths[0])
    members = []
    for p in paths:
        members += [p] if (p / "windows.parquet").exists() else sorted(
            d for d in p.iterdir() if (d / "windows.parquet").exists())
    return CohortDataset(members)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Likelihood QC flag: sessions whose windows a reference HMM finds atypical")
    p.add_argument("--model", type=Path, required=True, help="pickled HMMWindows (a pooled reference model)")
    p.add_argument("--fit", type=Path, nargs="+", required=True, help="the model's fit windows")
    p.add_argument("--out", type=Path, nargs="+", required=True, help="data to score")
    p.add_argument("--dst", type=Path, required=True, help="where sessions.csv, per_minute.csv, qc.json go")
    p.add_argument("--q", type=float, default=0.01, help="threshold quantile of the fit windows' scores")
    p.add_argument("--max-minutes", type=float, default=30.0, help="session summary window (0 = whole session)")
    a = p.parse_args(argv)
    model = pickle.loads(a.model.read_bytes())
    r = likelihood_qc(model, _open(a.out), _open(a.fit), q=a.q,
                      max_s=a.max_minutes * 60 if a.max_minutes > 0 else None)
    a.dst.mkdir(parents=True, exist_ok=True)
    r["sessions"].to_csv(a.dst / "sessions.csv", index=False)
    r["per_minute"].to_csv(a.dst / "per_minute.csv", index=False)
    info = {"model": str(a.model), "fit": [str(x) for x in a.fit], "out": [str(x) for x in a.out],
            "q": a.q, "threshold": r["threshold"],
            "flag_share": FLAG_SHARE, "flag_minute": FLAG_MINUTE, "flag_run": FLAG_RUN, "max_minutes": a.max_minutes,
            "sessions": len(r["sessions"]), "flagged": int(r["sessions"]["flag"].sum())}
    (a.dst / "qc.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))
    print("flagged for video review (pointer only, not an exclusion rule):")
    print(r["sessions"][r["sessions"]["flag"]].round(3).to_string(index=False))
