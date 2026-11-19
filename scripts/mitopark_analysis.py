"""MitoPark analysis (SPEC "MitoPark longitudinal protocol", steps 4-6): label every window with a frozen vocabulary,
compute the per-session readouts (genotype-blind), then the pre-registered statistics (needs the genotype key).

    # genotype-blind: labels + readouts of every animal with design A's or B's vocabulary model
    python scripts/mitopark_analysis.py label --fit /work/ac-out/mitopark/fit-A --run hmm-vocab \
        --cohort mp1=/work/ac-out/mp1/legacy --cohort mp2=/work/ac-out/mp2/legacy \
        --sessions /work/ac-out/mitopark/sessions.csv --out /work/ac-out/mitopark/analysis-A
    # unblinding: statistics (genotypes.csv: mouse,genotype with genotype in {mitopark, control})
    python scripts/mitopark_analysis.py stats --design A --readouts .../analysis-A/readouts.csv \
        --genotypes /work/ac-out/mitopark/genotypes.csv --out .../analysis-A/stats

Labels: the vocabulary model (half-model A of ``vocabulary.json``'s model) decodes every part of every animal; model
states map to vocabulary states (``state_to_vocab``) and to kinematic / transition groups (the model's own Markov-
stability partition at the level-stability n*, nearest available n, ties to the smaller). Readouts per included
session and time set (minutes 0-30, 30-60, and 30-min bins of the whole session; a set needs >= 50% of its windows):
vertical share, kinematic-group usage counts, bouts per minute and median dwell per group, entropy rate of the
vocabulary states (bits per 0.3 s window), centroid distance per 30 min (cleaned track).

Statistics (``stats``): primary = per-animal OLS slope of the 3D-arena vertical share on week (minutes 0-30, animals
with >= 5 weeks), statistic = MitoPark - control mean slope (stratified by cohort, weighted by animals), exact
permutation over animals within cohort, one-sided (MitoPark declines faster); the linear mixed model alongside
(statsmodels, ``--extra stats``); leave-one-animal-out; secondary family with Benjamini-Hochberg; lab-plan stages
(weeks 8/16/24); early-warning classification per week. Design A: discovery = cohort 1, confirmation = cohort 2.
"""

from __future__ import annotations

import argparse
import itertools
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from accelcluster.dataset import Dataset
from accelcluster.metrics import _entropy_rate

sys.path.insert(0, str(Path(__file__).parent))
from mitopark_sets import session_windows  # noqa: E402

STEP_S = 0.3
SETS = {"0-30": (0.0, 1800.0), "30-60": (1800.0, 3600.0)}
BIN_S = 1800.0
MIN_SET_COVER = 0.5
GAP_S = 1.0  # windows further apart than this break a bout (dropped windows)
STAGES = (8, 16, 24)
PSEUDO = 0.5


# ---------------------------------------------------------------- label (genotype-blind)

def nearest_level(levels: dict, graph: str, n_star: int) -> int:
    avail = np.array(sorted(levels["graphs"][graph]))
    return int(avail[np.lexsort((avail, np.abs(avail - n_star)))][0])


def load_vocabulary(fit: Path, run: str, path: Path | None = None) -> dict:
    """The run's frozen vocabulary, or ``path`` (a vocabulary.json written by vocabulary.py --write-to for a
    sensitivity check); the model, its levels and the level stability always come from the run."""
    res = fit / "resolution" / run / "frac1_block150"
    voc = json.loads((path or res / "vocabulary.json").read_text())
    lev = pickle.loads((res / f"{voc['model']}_A_levels.pkl").read_bytes())
    ls = json.loads((res / "level_stability.json").read_text())
    n = {g: nearest_level(lev, g, int(ls["graphs"][g]["n_star"])) for g in ("kinematic", "transition")}
    return {"model_path": str(res / f"{voc['model']}_A.pkl"), "model": voc["model"], "K": int(lev["K"]),
            "V": int(voc["V"]), "state_to_vocab": voc["state_to_vocab"],
            "vertical": sorted(int(s["v"]) for s in voc["states"] if s["vertical_share"] > 1 / 3),
            "n_star": {g: int(ls["graphs"][g]["n_star"]) for g in n}, "n_used": n,
            "kin_map": np.asarray(lev["graphs"]["kinematic"][n["kinematic"]]).tolist(),
            "trans_map": np.asarray(lev["graphs"]["transition"][n["transition"]]).tolist()}


def label_animal(mdir: str, voc: dict, out: str) -> str:
    from threadpoolctl import threadpool_limits

    with threadpool_limits(1):
        ds = Dataset(Path(mdir))
        m = pickle.loads(Path(voc["model_path"]).read_bytes())
        state = m.window_labels(ds)
    tw = session_windows(Path(mdir)).set_index("window")["tis"]
    w = ds.windows
    lab = pd.DataFrame({
        "window": w["window"].to_numpy(), "part_id": w["part_id"].to_numpy(), "recording": w["recording"].to_numpy(),
        "t_start": w["t_start"].to_numpy(), "tis": tw.reindex(w["window"]).to_numpy(), "state": state,
        "vocab": np.asarray(voc["state_to_vocab"])[state - 1],
        "kin": np.asarray(voc["kin_map"])[state - 1] + 1, "trans": np.asarray(voc["trans_map"])[state - 1] + 1,
        "centroid_speed": w["centroid_speed"].to_numpy()})
    lab["vertical"] = lab["vocab"].isin(voc["vertical"])
    p = Path(out) / "labels" / f"{Path(mdir).name}.parquet"
    p.parent.mkdir(parents=True, exist_ok=True)
    lab.to_parquet(p, index=False)
    return str(p)


def readouts_of(sel: pd.DataFrame, n_kin: int, span_s: float) -> dict:
    sel = sel.sort_values(["part_id", "t_start"])
    seg = ((sel["part_id"] != sel["part_id"].shift()) | (sel["t_start"].diff() > GAP_S)).cumsum().to_numpy()
    kin = sel["kin"].to_numpy()
    new = np.r_[True, (kin[1:] != kin[:-1]) | (seg[1:] != seg[:-1])]
    run_id = np.cumsum(new)
    runs = pd.DataFrame({"g": kin[new], "n": np.bincount(run_id)[1:]})
    minutes = len(sel) * STEP_S / 60
    r = {"minutes": round(minutes, 2), "vertical_share": float(sel["vertical"].mean())}
    counts = np.bincount(kin, minlength=n_kin + 1)[1:]
    for g in range(1, n_kin + 1):
        rg = runs[runs["g"] == g]
        r[f"kin{g}_count"] = int(counts[g - 1])
        r[f"kin{g}_bouts_per_min"] = len(rg) / minutes
        r[f"kin{g}_dwell_s"] = float(rg["n"].median() * STEP_S) if len(rg) else np.nan
    r["entropy_rate"] = _entropy_rate(sel["vocab"].to_numpy() - 1, seg)
    sp = sel["centroid_speed"].to_numpy()
    r["centroid_distance_px"] = float(np.nanmean(sp) * span_s) if np.isfinite(sp).mean() >= 0.5 else np.nan
    return r


def label_main(a: argparse.Namespace) -> None:
    voc = load_vocabulary(a.fit, a.run, a.vocabulary)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "vocabulary_used.json").write_text(json.dumps({k: v for k, v in voc.items()}, indent=1))
    cohorts = {k: Path(v) for k, v in (s.split("=", 1) for s in a.cohort)}
    mdirs = [str(p) for root in cohorts.values() for p in sorted(root.iterdir()) if (p / "windows.parquet").exists()]
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        paths = list(ex.map(label_animal, mdirs, [voc] * len(mdirs), [str(a.out)] * len(mdirs)))
    s = pd.read_csv(a.sessions, keep_default_na=False)
    s = s[s["included"].astype(str) == "True"]
    n_kin = voc["n_used"]["kinematic"]
    rows = []
    for p in paths:
        lab = pd.read_parquet(p)
        mouse = Path(p).stem
        for r in s[s["mouse"] == mouse].itertuples():
            ls = lab[lab["recording"] == r.recording]
            n_bins = int(np.ceil(ls["tis"].max() / BIN_S)) if len(ls) else 0
            sets = {**SETS, **{f"bin{k}": (k * BIN_S, (k + 1) * BIN_S) for k in range(n_bins)}}
            for name, (t0, t1) in sets.items():
                sel = ls[(ls["tis"] >= t0) & (ls["tis"] < t1)]
                if len(sel) * STEP_S < MIN_SET_COVER * (t1 - t0):
                    continue
                rows.append({"mouse": mouse, "cohort": r.cohort, "recording": r.recording, "week": int(r.week),
                             "arena": r.arena, "set": name, **readouts_of(sel, n_kin, t1 - t0)})
    df = pd.DataFrame(rows)
    df.to_csv(a.out / "readouts.csv", index=False)
    print(f"{len(paths)} animals labelled; {len(df)} readout rows; model {voc['model']} K{voc['K']} V{voc['V']}, "
          f"{len(voc['vertical'])} vertical states; kinematic n* {voc['n_star']['kinematic']} -> "
          f"{voc['n_used']['kinematic']}, transition n* {voc['n_star']['transition']} -> {voc['n_used']['transition']}")


# ---------------------------------------------------------------- stats (unblinded)

def slopes(df: pd.DataFrame, col: str, min_weeks: int = 5) -> pd.Series:
    out = {}
    for mouse, d in df.dropna(subset=[col]).groupby("mouse"):
        if d["week"].nunique() >= min_weeks:
            out[mouse] = float(np.polyfit(d["week"].to_numpy(float), d[col].to_numpy(float), 1)[0])
    return pd.Series(out, dtype=float)


def session_slopes(df: pd.DataFrame, col: str, min_weeks: int = 5) -> pd.Series:
    """Per-animal week coefficient of ``col ~ week + C(bin)`` over the whole session's 30-min bins."""
    out = {}
    for mouse, d in df.dropna(subset=[col]).groupby("mouse"):
        if d["week"].nunique() < min_weeks:
            continue
        X = pd.get_dummies(d["set"], drop_first=True, dtype=float)
        X.insert(0, "week", d["week"].astype(float))
        X.insert(0, "const", 1.0)
        out[mouse] = float(np.linalg.lstsq(X.to_numpy(), d[col].to_numpy(float), rcond=None)[0][1])
    return pd.Series(out, dtype=float)


def _sdiff(x: np.ndarray, mp: np.ndarray, st: np.ndarray) -> float:
    """MitoPark - control mean within each stratum having both groups, weighted by the stratum's animals."""
    num, den = 0.0, 0
    for s in np.unique(st):
        m = st == s
        if mp[m].any() and (~mp[m]).any():
            num += m.sum() * (x[m & mp].mean() - x[m & ~mp].mean())
            den += m.sum()
    return num / den if den else np.nan


def strat_diff(v: pd.Series, geno: pd.Series, strata: pd.Series) -> float:
    return _sdiff(v.to_numpy(float), (geno.reindex(v.index) == "mitopark").to_numpy(),
                  strata.reindex(v.index).to_numpy())


def relabellings(mp: np.ndarray, st: np.ndarray):
    """Every relabelling of genotype across animals within strata (group sizes kept), as boolean masks."""
    per = []
    for s in np.unique(st):
        idx = np.flatnonzero(st == s)
        per.append([np.asarray(c, dtype=int) for c in itertools.combinations(idx, int(mp[idx].sum()))])
    for combo in itertools.product(*per):
        g = np.zeros(len(mp), dtype=bool)
        for c in combo:
            g[c] = True
        yield g


def perm_test(v: pd.Series, geno: pd.Series, strata: pd.Series) -> dict:
    v = v.dropna()
    x, st = v.to_numpy(float), strata.reindex(v.index).to_numpy()
    mp = (geno.reindex(v.index) == "mitopark").to_numpy()
    obs = _sdiff(x, mp, st)
    null = np.array([_sdiff(x, g, st) for g in relabellings(mp, st)])
    if not np.isfinite(obs) or len(null) < 2:
        return {"stat": obs, "n_animals": len(v), "n_mitopark": int(mp.sum()), "n_perm": len(null),
                "p_less": np.nan, "p_two": np.nan, "p_min": np.nan}
    return {"stat": obs, "n_animals": len(v), "n_mitopark": int(mp.sum()), "n_perm": len(null),
            "p_less": float(np.mean(null <= obs + 1e-12)), "p_two": float(np.mean(np.abs(null) >= abs(obs) - 1e-12)),
            "p_min": 1 / len(null)}


def lmm(df: pd.DataFrame, col: str, geno: pd.Series, cohort_term: bool) -> dict:
    try:
        import statsmodels.formula.api as smf
    except ImportError:
        return {"error": "statsmodels not installed (uv sync --extra stats)"}
    d = df.dropna(subset=[col]).assign(mp=lambda x: (x["mouse"].map(geno) == "mitopark").astype(float),
                                       wk=lambda x: x["week"] - x["week"].mean(), y=lambda x: x[col])
    f = "y ~ mp * wk" + (" + C(cohort)" if cohort_term and d["cohort"].nunique() > 1 else "")
    for re_formula in ("~wk", "~1"):
        try:
            r = smf.mixedlm(f, d, groups=d["mouse"], re_formula=re_formula).fit(reml=True)
        except (np.linalg.LinAlgError, ValueError):
            continue
        if re_formula == "~wk" and (not r.converged or np.linalg.eigvalsh(np.asarray(r.cov_re)).min() < 1e-10):
            continue  # singular random-slope variance: random intercept only (protocol)
        b, se = float(r.params["mp:wk"]), float(r.bse["mp:wk"])
        return {"random_effects": re_formula, "interaction": b, "se": se, "ci95": [b - 1.96 * se, b + 1.96 * se],
                "p_less_wald": float(r.pvalues["mp:wk"] / 2 if b < 0 else 1 - r.pvalues["mp:wk"] / 2)}
    return {"error": "mixed model failed"}


def bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.minimum(q, 1)
    return out


def stage_values(df: pd.DataFrame, col: str, week: int) -> pd.Series:
    out = {}
    for mouse, d in df.dropna(subset=[col]).groupby("mouse"):
        dist = (d["week"] - week).abs()
        d = d[dist <= 1].assign(dist=dist, early=d["week"])
        if len(d):
            out[mouse] = float(d.sort_values(["dist", "early"])[col].iloc[0])
    return pd.Series(out, dtype=float)


def add_clr(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    cols = sorted((c for c in df if c.startswith("kin") and c.endswith("_count")), key=lambda c: int(c[3:-6]))
    lg = np.log(df[cols].to_numpy(float) + PSEUDO)
    clr = lg - lg.mean(1, keepdims=True)
    names = [c.replace("_count", "_clr") for c in cols]
    return pd.concat([df, pd.DataFrame(clr, columns=names, index=df.index)], axis=1), names


def early_warning(df: pd.DataFrame, feats: list[str], geno: pd.Series, strata: pd.Series, n_perm: int,
                  seed: int) -> pd.DataFrame:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(seed)

    def loao(X: np.ndarray, y: np.ndarray) -> float:
        pred = np.empty(len(y), dtype=y.dtype)
        for i in range(len(y)):
            tr = np.arange(len(y)) != i
            if len(np.unique(y[tr])) < 2:
                return np.nan
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
            pred[i] = clf.fit(X[tr], y[tr]).predict(X[i:i + 1])[0]
        return float(balanced_accuracy_score(y, pred))

    rows = []
    for week, d in df.groupby("week"):
        d = d.drop_duplicates("mouse").set_index("mouse")
        y = (geno.reindex(d.index) == "mitopark").to_numpy()
        if y.sum() < 2 or (~y).sum() < 2:
            continue
        X = d[feats].to_numpy(float)
        obs = loao(X, y)
        st = strata.reindex(d.index).to_numpy()
        null = []
        for _ in range(n_perm):
            yp = y.copy()
            for s in np.unique(st):
                m = st == s
                yp[m] = rng.permutation(yp[m])
            null.append(loao(X, yp))
        null = np.array(null)
        rows.append({"week": int(week), "animals": len(y), "balanced_accuracy": obs,
                     "null_p95": float(np.nanpercentile(null, 95)), "p": float(np.nanmean(null >= obs))})
    ew = pd.DataFrame(rows)
    if len(ew):
        beats = (ew["balanced_accuracy"] > ew["null_p95"]).to_numpy()
        tail = np.flatnonzero([beats[i:].all() for i in range(len(beats))])
        ew.attrs["earliest_week"] = int(ew["week"].iloc[tail[0]]) if len(tail) else None
    return ew


def run_stats(df: pd.DataFrame, geno: pd.Series, n_perm: int) -> dict:
    df, clr = add_clr(df)
    df["arena2"] = np.where(df["arena"] == "3d_high", "3d_high", "flat")
    strata = df.drop_duplicates("mouse").set_index("mouse")["cohort"]
    prim = df[(df["set"] == "0-30") & (df["arena2"] == "3d_high")]
    sl = slopes(prim, "vertical_share")
    res: dict = {"primary": {**perm_test(sl, geno, strata), "slopes": sl.round(5).to_dict(),
                             "lmm": lmm(prim, "vertical_share", geno, cohort_term=True)}}
    loo = {m: strat_diff(sl.drop(m), geno.reindex(sl.drop(m).index), strata.reindex(sl.drop(m).index))
           for m in sl.index}
    res["primary"]["leave_one_animal_out"] = {"stats": loo, "sign_holds_all": bool(
        all(np.sign(v) == np.sign(res["primary"]["stat"]) for v in loo.values()))}
    means = prim.assign(genotype=prim["mouse"].map(geno)).groupby(["week", "genotype"])["vertical_share"]
    res["primary"]["weekly_means"] = means.mean().unstack().round(4).reset_index().to_dict("records")
    # secondary family
    readouts = ["vertical_share", "entropy_rate", "centroid_distance_px"] + clr + \
        [c for c in df if c.endswith("_bouts_per_min") or c.endswith("_dwell_s")]
    tests = []
    for arena, d0 in df[df["set"] == "0-30"].groupby("arena2"):
        for col in readouts:
            if not (arena == "3d_high" and col == "vertical_share"):
                tests.append({"test": "slope", "arena": arena, "readout": col, "set": "0-30",
                              **perm_test(slopes(d0, col), geno, strata)})
            for wk in STAGES:
                tests.append({"test": f"stage_week{wk}", "arena": arena, "readout": col, "set": "0-30",
                              **perm_test(stage_values(d0, col, wk), geno, strata)})
    d1 = df[(df["set"] == "30-60") & (df["arena2"] == "3d_high")]
    tests.append({"test": "slope", "arena": "3d_high", "readout": "vertical_share", "set": "30-60",
                  **perm_test(slopes(d1, "vertical_share"), geno, strata)})
    dw = df[df["set"].str.startswith("bin") & (df["arena2"] == "3d_high")]
    tests.append({"test": "slope_with_time_bins", "arena": "3d_high", "readout": "vertical_share",
                  "set": "whole session", **perm_test(session_slopes(dw, "vertical_share"), geno, strata)})
    t = pd.DataFrame(tests)
    t["q_two"] = bh(t["p_two"].fillna(1).to_numpy())
    res["secondary"] = t
    feats = clr
    res["early_warning"] = early_warning(df[(df["set"] == "0-30") & (df["arena2"] == "3d_high")], feats, geno,
                                         strata, n_perm, seed=20261118)
    return res


def stats_main(a: argparse.Namespace) -> None:
    df = pd.read_csv(a.readouts)
    geno = pd.read_csv(a.genotypes).set_index("mouse")["genotype"]
    bad = set(df["mouse"]) - set(geno.index)
    if bad or not set(geno).issubset({"mitopark", "control"}):
        raise ValueError(f"genotype key incomplete or invalid: missing {sorted(bad)}")
    parts = {"A": {"discovery": ["mp1"], "confirmation": ["mp2"]}, "B": {"pooled": ["mp1", "mp2"]}}[a.design]
    a.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, cohorts in parts.items():
        res = run_stats(df[df["cohort"].isin(cohorts)].copy(), geno, a.n_perm)
        res["secondary"].to_csv(a.out / f"secondary_{name}.csv", index=False)
        ew = res["early_warning"]
        ew.to_csv(a.out / f"early_warning_{name}.csv", index=False)
        summary[name] = {"primary": res["primary"], "early_warning_earliest_week": ew.attrs.get("earliest_week"),
                         "secondary_q_below_0.05": res["secondary"][res["secondary"]["q_two"] < 0.05][
                             ["test", "arena", "readout", "set", "stat", "p_two", "q_two"]].to_dict("records")}
        p = res["primary"]
        print(f"{a.design}/{name}: primary slope diff {p['stat']:+.5f}/week, p(one-sided) {p['p_less']:.3f} "
              f"(min {p['p_min']:.3f}, {p['n_animals']} animals); LOO sign holds: "
              f"{p['leave_one_animal_out']['sign_holds_all']}; LMM {p['lmm']}; early warning from week "
              f"{summary[name]['early_warning_earliest_week']}")
    (a.out / "stats.json").write_text(json.dumps(summary, indent=1, default=float))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    lb = sub.add_parser("label")
    lb.add_argument("--fit", type=Path, required=True)
    lb.add_argument("--run", default="hmm-vocab")
    lb.add_argument("--vocabulary", type=Path, help="sensitivity check: another vocabulary.json (default: the run's)")
    lb.add_argument("--cohort", action="append", required=True)
    lb.add_argument("--sessions", type=Path, required=True)
    lb.add_argument("--out", type=Path, required=True)
    lb.add_argument("--jobs", type=int, default=13)
    st = sub.add_parser("stats")
    st.add_argument("--design", choices=["A", "B"], required=True)
    st.add_argument("--readouts", type=Path, required=True)
    st.add_argument("--genotypes", type=Path, required=True)
    st.add_argument("--out", type=Path, required=True)
    st.add_argument("--n-perm", type=int, default=1000)
    a = ap.parse_args(argv)
    label_main(a) if a.cmd == "label" else stats_main(a)


if __name__ == "__main__":
    main()
