"""Model-free vertical readouts per MitoPark session, and their genotype-blind validation.

    python scripts/vertical_measure.py --cohort mp1=/work/ac-out/mp1/legacy-boardon --cohort mp2=... \
        --sessions /work/ac-out/mitopark-boardon/sessions.csv --labels A-s2=/work/ac-out/mitopark/analysis-A ... \
        --out /work/ac-out/mitopark-boardon/vertical

Writes ``readouts.csv`` (animal x session x time set) and ``validation.json``. Mouse ids contain the genotype, so
nothing per animal is printed and no direction of change is reported. Criteria, fixed before the first run
(2026-12-25), on 3D-arena high-tier sessions, minutes 0-30:
1. reliability: Spearman-Brown split-half (interleaved 1-min blocks) >= 0.8 across sessions, both raw and after
   removing each animal's mean;
2. threshold robustness: session rank correlation with the default >= 0.8 for share 0.4-0.6 and move 0.05-0.2 g, and
   per-animal slopes r >= 0.8;
3. agreement with the models' vertical share: median session rank correlation over the models >= the models' own median
   agreement with each other (within a design);
4. reported, no threshold: rank correlation with moving time (is it only an activity measure?).
Pitch readouts were added after the first run (the models' vertical states are mostly tilted postures,
``vertical_model_check.py``), levelling and ``vertical_time`` = pitched up, down or moving vertically after the second.
Same criteria; pitch thresholds 35-55 degrees.

Levelling: one rotation per animal from its flat-arena sessions (minutes 0-30, all weeks), windows that move and whose
tracked speed is above that animal's median for moving windows (walking). Alternatives, compared with the default by the
same rank correlations: ``none``; ``early`` (reference from the first half of the weeks); ``week`` (the flat session
nearest in time, which also removes slow drifts of posture or board).
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from mitopark_sets import session_windows

from accelcluster.vertical import MOVE_G, PITCH_DEG, SHARE, level_rotation, vertical_readouts, window_flags

SETS = {"0-30": (0.0, 1800.0), "30-60": (1800.0, 3600.0)}
MIN_COVER, STEP_S = 0.5, 0.3
SHARES, MOVES = (0.4, 0.45, SHARE, 0.55, 0.6), (MOVE_G, 0.1, 0.2)
ARENA = "3d_high"
PITCHES = (35.0, 40.0, PITCH_DEG, 50.0, 55.0)
PITCH_READOUTS = ("vertical_time", "pitched_time", "pitched_up_time", "pitched_down_time")
READOUTS = (*PITCH_READOUTS, "vertical_move_time", "vertical_given_moving", "vertical_energy")
MIN_WALK = 200  # windows (1 min) of walking for a level reference


def levels(w: pd.DataFrame, sessions: list[dict]) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Level rotations of one animal: (all weeks, first half of the weeks, {3D recording: nearest flat session's})."""
    week = {s["recording"]: float(s["week"]) for s in sessions}
    flat = {s["recording"] for s in sessions if s["arena"] != ARENA}
    x = w[w["recording"].isin(flat) & (w["tis"] < 1800) & window_flags(w)[0]]
    x = x[x["centroid_speed"] > x["centroid_speed"].median()]
    n = x["recording"].value_counts()
    ok = sorted((week[r], r) for r in n.index[n >= MIN_WALK])
    by_rec = {r: level_rotation(x[x["recording"] == r]) for _, r in ok}
    early = {r for wk, r in ok if wk <= np.median([k for k, _ in ok])}
    near = {r: by_rec[min(ok, key=lambda k: abs(k[0] - week[r]))[1]] for r in week}
    return level_rotation(x), level_rotation(x[x["recording"].isin(early)]), near


def animal(mdir: str, sessions: list[dict], labels: dict[str, str]) -> tuple[list[dict], list[dict]]:
    root = Path(mdir)
    key = ["part_id", "window"]
    w = session_windows(root).merge(pd.read_parquet(root / "kinematics.parquet"), on=key, validate="1:1")
    w = w.merge(pd.read_parquet(root / "windows.parquet", columns=[*key, "centroid_speed"]), on=key, validate="1:1")
    level, early, near = levels(w, sessions)
    for name, d in labels.items():  # labels were made on the windows before board-off removal: join on time
        lab = pd.read_parquet(Path(d) / "labels" / f"{root.name}.parquet", columns=["part_id", "t_start", "vertical"])
        w = w.merge(lab.rename(columns={"vertical": f"model:{name}"}), on=["part_id", "t_start"], how="left",
                    validate="1:1")
    rows, val = [], []
    for s in sessions:
        ws = w[w["recording"] == s["recording"]]
        n_bins = int(np.ceil(ws["tis"].max() / 1800.0)) if len(ws) else 0
        sets = {**SETS, **{f"bin{k}": (k * 1800.0, (k + 1) * 1800.0) for k in range(n_bins)}}
        for name, (t0, t1) in sets.items():
            x = ws[(ws["tis"] >= t0) & (ws["tis"] < t1)]
            if len(x) * STEP_S >= MIN_COVER * (t1 - t0):
                rows.append({**s, "set": name, "windows": len(x), **vertical_readouts(x, level)})
        x = ws[(ws["tis"] >= 0) & (ws["tis"] < 1800)]
        if s["arena"] != ARENA or x.empty:
            continue
        v = {"mouse": s["mouse"], "week": s["week"]}
        odd = (x["tis"] // 60).to_numpy().astype(int) % 2 == 1
        for h, sel in (("a", ~odd), ("b", odd)):
            v |= {f"{k}|{h}": z for k, z in vertical_readouts(x[sel], level).items()}
        v |= {k: z for k, z in vertical_readouts(x, level).items()}
        for sh in SHARES:
            for mv in MOVES:
                moving, vert = window_flags(x, sh, mv)
                v[f"vertical_move_time@{sh:g},{mv:.2f}"] = vert.mean()
                v[f"vertical_given_moving@{sh:g},{mv:.2f}"] = vert.sum() / max(moving.sum(), 1)
        for deg in PITCHES:
            r = vertical_readouts(x, level, pitch_deg=deg)
            v |= {f"{k}@{deg:g}": r[k] for k in PITCH_READOUTS}
        for alt, lev in (("none", None), ("early", early), ("week", near[s["recording"]])):
            v |= {f"{k}~{alt}": z for k, z in vertical_readouts(x, lev).items() if k in PITCH_READOUTS}
        v |= {c: x[c].astype(float).mean() for c in x if c.startswith("model:")}
        val.append(v)
    return rows, val


def slopes(d: pd.DataFrame, col: str) -> pd.Series:
    return pd.Series({m: np.polyfit(g["week"].astype(float), g[col], 1)[0] for m, g in d.groupby("mouse")
                      if g["week"].nunique() >= 5})


def split_half(d: pd.DataFrame, k: str, within: bool) -> float:
    a, b = d[f"{k}|a"], d[f"{k}|b"]
    if within:
        a, b = a - a.groupby(d["mouse"]).transform("mean"), b - b.groupby(d["mouse"]).transform("mean")
    r = a.corr(b)
    return float(2 * r / (1 + r))


def validate(d: pd.DataFrame) -> dict:
    models = [c for c in d if str(c).startswith("model:")]
    slo = {c: slopes(d, c) for c in d.columns if c not in ("mouse", "week")}
    res: dict = {"sessions": len(d), "animals": int(d["mouse"].nunique()), "readouts": {}, "models": {}}

    def rho(a: str, b: str) -> float:
        return float(d[a].corr(d[b], method="spearman"))

    for des in "AB":
        ms = [m for m in models if m.startswith(f"model:{des}")]
        pr = list(combinations(ms, 2))
        res["models"][des] = {"n": len(ms), "session_rho": [round(rho(a, b), 2) for a, b in pr],
                              "session_rho_median": round(float(np.median([rho(a, b) for a, b in pr])), 3),
                              "slope_r_median": round(float(np.median([slo[a].corr(slo[b]) for a, b in pr])), 3)}
    for k in READOUTS:
        r = {"median": float(d[k].median()), "iqr": [float(d[k].quantile(q)) for q in (0.25, 0.75)],
             "split_half": split_half(d, k, False), "split_half_within_animal": split_half(d, k, True),
             "rho_moving_time": rho(k, "moving_time")}
        for des in "AB":
            ms = [m for m in models if m.startswith(f"model:{des}")]
            r[f"rho_models_{des}"] = [round(rho(k, m), 2) for m in ms]
            r[f"rho_models_{des}_median"] = float(np.median([rho(k, m) for m in ms]))
            r[f"slope_r_models_{des}_median"] = float(np.median([slo[k].corr(slo[m]) for m in ms]))
        var = [c for c in d if str(c).startswith(k + "@")]
        if var:
            r["threshold_min_session_rho"] = min(rho(k, c) for c in var)
            r["threshold_min_slope_r"] = min(float(slo[k].corr(slo[c])) for c in var)
            r["thresholds"] = {c.split("@")[1]: [round(rho(k, c), 3), round(float(slo[k].corr(slo[c])), 3),
                                                 round(float(d[c].median()), 4)] for c in var}
        alt = [c for c in d if str(c).startswith(k + "~")]
        if alt:  # [session rho, slope r, median, SD over animals of the animal mean] per levelling
            by = d.groupby("mouse")
            r["levelling"] = {c.split("~")[1]: [round(rho(k, c), 3), round(float(slo[k].corr(slo[c])), 3),
                                                round(float(d[c].median()), 4), round(float(by[c].mean().std()), 4)]
                              for c in alt}
            r["animal_sd"] = float(by[k].mean().std())
        res["readouts"][k] = {a: (round(b, 4) if isinstance(b, float) else b) for a, b in r.items()}
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cohort", action="append", required=True, help="name=dir of per-animal outputs")
    ap.add_argument("--sessions", type=Path, required=True)
    ap.add_argument("--labels", nargs="*", default=[], help="<A|B>-<name>=analysis dir with labels/ (validation)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=13)
    a = ap.parse_args(argv)
    s = pd.read_csv(a.sessions, keep_default_na=False)
    s = s[s["included"].astype(str) == "True"]
    labels = dict(x.split("=", 1) for x in a.labels)
    jobs = [(str(Path(c.split("=", 1)[1]) / m), g[["mouse", "cohort", "recording", "week", "arena"]].to_dict("records"))
            for c in a.cohort for m, g in s[s["cohort"] == c.split("=", 1)[0]].groupby("mouse")]
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        res = list(ex.map(animal, [j[0] for j in jobs], [j[1] for j in jobs], [labels] * len(jobs)))
    a.out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([r for x, _ in res for r in x])
    df.to_csv(a.out / "readouts.csv", index=False)
    print(f"{len(df)} readout rows, {df['recording'].nunique()} sessions")
    if labels:
        v = validate(pd.DataFrame([r for _, x in res for r in x]))
        (a.out / "validation.json").write_text(json.dumps(v, indent=1))
        print(json.dumps(v, indent=1))


if __name__ == "__main__":
    main()
