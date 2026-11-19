"""Genotype-blind checks of the MitoPark HMM states taken from the literature (LITERATURE.md §6.4, items 1, 4, 7).

    python scripts/state_checks.py boundaries --labels /work/ac-out/mitopark/analysis-B --cohort mp1=... \
        --cohort mp2=... --sessions /work/ac-out/mitopark/sessions.csv --out /work/ac-out/state-checks/boundaries-B
    python scripts/state_checks.py novelty --vocabulary /work/ac-out/mitopark-imuoff/analysis-B/vocabulary_used.json \
        --fit /work/ac-out/mitopark-imuoff/fit-B --cohort ... --sessions ... --out /work/ac-out/state-checks/novelty-B
    python scripts/state_checks.py animals --labels /work/ac-out/mitopark/analysis-B --sessions ... --out ...

Windows used: included sessions (sessions.csv), minutes 0-30 unless stated. Nothing here reads genotype.

boundaries: are state changes behavioural transitions? (keypoint-MoSeq's changepoint check on our 300 ms grid.) The
  independent signal is the video centroid: per window, mean velocity vector over its frames (track cleaned, Gaussian
  smoothed σ = 2 frames); per boundary between adjacent windows, dv = |v_after - v_before| (px/s). For each
  segmentation, a transition is a boundary where the label changes. Score = the transition's mid-rank percentile among
  the non-transition boundaries of the same session (``pct_session``) or of the same session and the same state on
  either side (``pct_state``, mean of the two sides). Under "transitions are no different from boundaries inside a
  state" both average 0.5. Segmentations: the model's Viterbi states, the vocabulary, the kinematic level, the same
  model's emission-only argmax (no transition model), and ``featjump``: per session, the N boundaries with the
  largest L1 change in the window features, N = that session's number of state transitions (an IMU-only baseline that
  needs no model). Also writes frame-level averages of the z-scored centroid change score |Δv| (per frame) around
  transition vs non-transition boundaries (±1.5 s).
novelty: per-window log-likelihood under a vocabulary model, log Σ_k π_k N(z | μ_k, Σ_k) in its whitened PCA space (π =
  stationary distribution), and the PCA residual (mean squared, standardised features). Per session (minutes 0-30,
  windows not used in the fit): mean, 5th percentile, share of windows below the 1st percentile of the fit windows,
  and the session mean as a robust z within its animal. Per-minute table for whole sessions. DISSeCT's score under a
  reference model, as a QC flag.
animals: per state (vocabulary and model state), how concentrated its use is on one animal (usage share normalised by
  each animal's window count; 1/n_animals = even), the top animal's weeks, and the dwell-time shape against a
  geometric distribution (an HMM's implied dwell; Leos-Barajas 2017).
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from mitopark_sets import session_windows  # noqa: E402

FPS = 30.0
MAX_TIS = 1800.0
LAGS = np.arange(-45, 46)
SEGS = ("state", "vocab", "kin", "emis")


def included(sessions: Path) -> pd.DataFrame:
    s = pd.read_csv(sessions, keep_default_na=False)
    return s[s["included"].astype(str) == "True"]


def animal_dirs(cohorts: list[str]) -> dict[str, Path]:
    out = {}
    for c in cohorts:
        root = Path(c.split("=", 1)[1])
        for p in sorted(root.iterdir()):
            if (p / "windows.parquet").exists():
                out[p.name] = p
    return out


def emission_scores(m, X: np.ndarray, chunk: int = 50_000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(argmax state 1..K, log Σ_k π_k N(z|μ_k,Σ_k), mean squared PCA residual) per row of features X."""
    h = m.hmm
    mu, var = h.means_, np.diagonal(h.covars_, axis1=1, axis2=2)
    evals, evecs = np.linalg.eig(h.transmat_.T)
    pi = np.abs(np.real(evecs[:, np.argmax(np.real(evals))]))
    log_prior = np.log(pi / pi.sum() + 1e-300) - 0.5 * np.log(2 * np.pi * var).sum(1)
    arg = np.empty(len(X), dtype=np.int64)
    ll = np.empty(len(X))
    res = np.empty(len(X))
    for i in range(0, len(X), chunk):
        xs = m.scaler.transform(X[i:i + chunk])
        z = m.pca.transform(xs)
        res[i:i + chunk] = ((xs - m.pca.inverse_transform(z)) ** 2).mean(1)
        lk = log_prior - 0.5 * (((z[:, None, :] - mu[None]) ** 2) / var[None]).sum(-1)
        top = lk.max(1)
        arg[i:i + chunk] = lk.argmax(1) + 1
        ll[i:i + chunk] = top + np.log(np.exp(lk - top[:, None]).sum(1))
    return arg, ll, res


# ---------------------------------------------------------------- boundaries

def _smooth(xy: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    from scipy.ndimage import gaussian_filter1d

    return gaussian_filter1d(xy, sigma, axis=0, mode="nearest")  # NaN spreads over the kernel: unknown stays unknown


def boundaries_animal(mdir: str, labels: str, recordings: list[str]) -> dict:
    from threadpoolctl import threadpool_limits

    from accelcluster.dataset import Dataset

    with threadpool_limits(1):
        ds = Dataset(Path(mdir))
        lab = pd.read_parquet(labels)
        w = ds.windows
        assert (lab["window"].to_numpy() == w["window"].to_numpy()).all(), "labels not aligned with windows"
        sel = (lab["recording"].isin(recordings) & (lab["tis"] < MAX_TIS)).to_numpy()
        voc = json.loads((Path(labels).parent.parent / "vocabulary_used.json").read_text())
        m = pickle.loads(Path(voc["model_path"]).read_bytes())
        X = m._features(ds)[sel]
        emis = emission_scores(m, X)[0]
    lab = lab[sel].reset_index(drop=True)
    w = w[sel].reset_index(drop=True)
    lab["emis"] = emis
    feat = X
    parts = {p.part_id: p for p in ds.parts}
    rows, trig = [], {}
    for pid, g in lab.groupby("part_id", sort=False):
        g = g.sort_values("t_start")
        ix = g.index.to_numpy()
        part = parts[pid]
        xy = part.centroid
        f0, f1 = w.loc[ix, "frame_start"].to_numpy(), w.loc[ix, "frame_end"].to_numpy()
        if xy is None or len(ix) < 2:
            continue
        xs = _smooth(xy)
        n = len(xs)
        a, b = np.clip(f0, 0, n - 1), np.clip(f1 - 1, 0, n - 1)
        dt = (b - a) / FPS
        with np.errstate(invalid="ignore", divide="ignore"):
            v = np.where((dt > 0)[:, None], (xs[b] - xs[a]) / dt[:, None], np.nan)
        t = g["t_start"].to_numpy()
        adj = (np.diff(t) > 0.2) & (np.diff(t) < 0.4)
        dv = np.hypot(*(v[1:] - v[:-1]).T)
        jump = np.abs(feat[ix[1:]] - feat[ix[:-1]]).sum(1)
        r = {"recording": g["recording"].to_numpy()[1:], "dv": dv, "jump": jump, "frame": f0[1:]}
        for s in SEGS:
            lv = g[s].to_numpy()
            r[f"{s}_prev"], r[f"{s}_next"] = lv[:-1], lv[1:]
        r = {k: np.asarray(x)[adj] for k, x in r.items()}
        # frame-level change score |Δv| per frame, z-scored within the part
        vel = np.diff(xs, axis=0) * FPS
        c = np.r_[np.nan, np.nan, np.hypot(*np.diff(vel, axis=0).T)]
        mu, sd = np.nanmean(c), np.nanstd(c)
        c = (c - mu) / sd if sd > 0 else c * np.nan
        idx = r["frame"][:, None] + LAGS[None, :]
        ok = (idx >= 0) & (idx < n)
        C = np.where(ok, c[np.clip(idx, 0, n - 1)], np.nan)
        r["_C"] = C
        rows.append(r)
    if not rows:
        return {"mouse": Path(mdir).name, "table": pd.DataFrame(), "trig": {}}
    cat = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    C = cat.pop("_C")
    tab = pd.DataFrame(cat)
    tab["mouse"] = Path(mdir).name
    # featjump: per session, the N largest feature jumps, N = that session's state transitions
    tab["featjump"] = False
    for _, g in tab.groupby("recording"):
        n_t = int((g["state_prev"] != g["state_next"]).sum())
        top = g["jump"].nlargest(n_t).index
        tab.loc[top, "featjump"] = True
    for s in (*SEGS, "featjump"):
        chg = tab["featjump"].to_numpy() if s == "featjump" else (tab[f"{s}_prev"] != tab[f"{s}_next"]).to_numpy()
        for kind, mk in (("transition", chg), ("within", ~chg)):
            Cm = C[mk]
            trig[(s, kind)] = (np.nansum(Cm, 0), np.isfinite(Cm).sum(0))
    return {"mouse": Path(mdir).name, "table": tab, "trig": trig}


def midrank_pct(dv: np.ndarray, key: np.ndarray, is_ref: np.ndarray, query: np.ndarray, qkey: np.ndarray,
                min_n: int = 20) -> np.ndarray:
    """Mid-rank percentile of each query value among the reference values (``is_ref``) with the same key."""
    out = np.full(len(query), np.nan)
    rk, rv = key[is_ref], dv[is_ref]
    order = np.lexsort((rv, rk))
    rk, rv = rk[order], rv[order]
    ukeys, start, count = np.unique(rk, return_index=True, return_counts=True)
    pos = np.searchsorted(ukeys, qkey)
    found = (pos < len(ukeys)) & (ukeys[np.clip(pos, 0, len(ukeys) - 1)] == qkey)
    for j in np.unique(pos[found]):
        if count[j] < min_n:
            continue
        ref = rv[start[j]:start[j] + count[j]]
        m = found & (pos == j)
        q = query[m]
        out[m] = (np.searchsorted(ref, q, "left") + np.searchsorted(ref, q, "right")) / (2 * len(ref))
    return out


def boundary_summary(tab: pd.DataFrame) -> pd.DataFrame:
    tab = tab[np.isfinite(tab["dv"])].reset_index(drop=True)
    sess = pd.factorize(tab["mouse"] + "|" + tab["recording"])[0].astype(np.int64)
    cam = pd.factorize(tab["mouse"] + "|" + tab["arena"])[0].astype(np.int64)  # state strata: animal x arena
    dv = tab["dv"].to_numpy()
    minutes = len(tab) * 0.3 / 60
    out = []
    for s in (*SEGS, "featjump"):
        if s == "featjump":
            chg = tab["featjump"].to_numpy()
        else:
            prev, nxt = tab[f"{s}_prev"].to_numpy(), tab[f"{s}_next"].to_numpy()
            chg = prev != nxt
        p_sess = midrank_pct(dv, sess, ~chg, dv[chg], sess[chg])
        row = {"segmentation": s, "transitions_per_min": chg.sum() / minutes,
               "median_run_windows": float(np.median(np.diff(np.r_[0, np.flatnonzero(chg) + 1, len(chg)])))}
        row["pct_session"] = float(np.nanmean(p_sess))
        if s != "featjump":
            big = int(max(prev.max(), nxt.max())) + 1
            within = ~chg
            k_ref = cam * big + prev  # within: prev == next
            pa = midrank_pct(dv, k_ref, within, dv[chg], cam[chg] * big + prev[chg])
            pb = midrank_pct(dv, k_ref, within, dv[chg], cam[chg] * big + nxt[chg])
            p_state = 0.5 * (pa + pb)
            row["pct_state"] = float(np.nanmean(p_state))
            row["pct_state_coverage"] = float(np.isfinite(p_state).mean())
        else:
            p_state = None
        mice = tab["mouse"].to_numpy()[chg]
        per = pd.Series(p_state if p_state is not None else p_sess).groupby(mice).mean()
        row["per_animal_min"], row["per_animal_median"], row["per_animal_max"] = per.min(), per.median(), per.max()
        out.append(row)
    return pd.DataFrame(out)


def boundaries_main(a: argparse.Namespace) -> None:
    s = included(a.sessions)
    dirs = animal_dirs(a.cohort)
    lab_dir = a.labels / "labels"
    mice = [mm for mm in dirs if (lab_dir / f"{mm}.parquet").exists() and (s["mouse"] == mm).any()]
    if a.only:
        mice = [mm for mm in mice if mm in a.only]
    recs = [s.loc[s["mouse"] == mm, "recording"].tolist() for mm in mice]
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        res = list(ex.map(boundaries_animal, [str(dirs[mm]) for mm in mice],
                          [str(lab_dir / f"{mm}.parquet") for mm in mice], recs))
    tab = pd.concat([r["table"] for r in res], ignore_index=True)
    # recording names are not unique across animals (cohort 2's carry no mouse id)
    tab = tab.merge(s[["mouse", "recording", "arena"]], on=["mouse", "recording"], how="left")
    a.out.mkdir(parents=True, exist_ok=True)
    tab.to_parquet(a.out / "boundaries.parquet", index=False)
    summ = boundary_summary(tab)
    summ.to_csv(a.out / "summary.csv", index=False)
    trig = []
    for key in res[0]["trig"]:
        sm = sum(r["trig"][key][0] for r in res if key in r["trig"])
        n = sum(r["trig"][key][1] for r in res if key in r["trig"])
        trig += [{"segmentation": key[0], "kind": key[1], "lag_ms": round(lag * 1000 / FPS), "mean_z": x, "n": k}
                 for lag, x, k in zip(LAGS, sm / np.maximum(n, 1), n, strict=True)]
    trig_df = pd.DataFrame(trig)
    trig_df.to_csv(a.out / "triggered.csv", index=False)
    print(f"{len(mice)} animals, {len(tab)} boundaries, labels {a.labels}")
    print(summ.round(3).to_string(index=False))
    pk = trig_df[trig_df["lag_ms"].abs() <= 167].groupby(["segmentation", "kind"])["mean_z"].mean().unstack()
    print("mean z of the frame change score within ±167 ms of the boundary:")
    print(pk.round(3).to_string())


# ---------------------------------------------------------------- novelty

def novelty_animal(mdir: str, fit_dir: str | None, model_path: str, recordings: list[str]) -> dict:
    from threadpoolctl import threadpool_limits

    from accelcluster.dataset import Dataset

    with threadpool_limits(1):
        m = pickle.loads(Path(model_path).read_bytes())
        ds = Dataset(Path(mdir))
        tw = session_windows(Path(mdir))
        w = ds.windows
        sel = w["recording"].isin(recordings).to_numpy()
        _, ll, res = emission_scores(m, m._features(ds)[sel])
        fit_ll = np.array([])
        fit_keys: set = set()
        if fit_dir and (Path(fit_dir) / "windows.parquet").exists():
            fds = Dataset(Path(fit_dir))
            fit_ll = emission_scores(m, m._features(fds))[1]
            fw = fds.windows
            fit_keys = set(zip(fw["part_id"], fw["t_start"].round(4), strict=True))
    ws = w[sel]
    df = pd.DataFrame({"mouse": Path(mdir).name, "recording": ws["recording"].to_numpy(),
                       "tis": tw.set_index("window")["tis"].reindex(ws["window"]).to_numpy(),
                       "ll": ll.astype(np.float32), "resid": res.astype(np.float32)})
    df["in_fit"] = [k in fit_keys for k in zip(ws["part_id"], ws["t_start"].round(4), strict=True)]
    return {"windows": df, "fit_ll": fit_ll}


def robust_z(x: pd.Series) -> pd.Series:
    med = x.median()
    mad = 1.4826 * (x - med).abs().median()
    return (x - med) / mad if mad > 0 else x * np.nan


def novelty_main(a: argparse.Namespace) -> None:
    s = included(a.sessions)
    dirs = animal_dirs(a.cohort)
    voc = json.loads(a.vocabulary.read_text())
    mice = [mm for mm in dirs if (s["mouse"] == mm).any() and (not a.only or mm in a.only)]
    recs = [s.loc[s["mouse"] == mm, "recording"].tolist() for mm in mice]
    fits = [str(a.fit / mm) if (a.fit / mm).exists() else None for mm in mice]
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        res = list(ex.map(novelty_animal, [str(dirs[mm]) for mm in mice], fits, [voc["model_path"]] * len(mice), recs))
    win = pd.concat([r["windows"] for r in res], ignore_index=True)
    fit_ll = np.concatenate([r["fit_ll"] for r in res])
    thr = float(np.quantile(fit_ll, 0.01))
    win["low"] = win["ll"] < thr
    a.out.mkdir(parents=True, exist_ok=True)
    win["minute"] = (win["tis"] // 60).astype(int)
    per_min = win.groupby(["mouse", "recording", "minute"]).agg(
        n=("ll", "size"), ll_mean=("ll", "mean"), resid_mean=("resid", "mean"), low_share=("low", "mean"))
    per_min.reset_index().to_csv(a.out / "per_minute.csv", index=False)
    prim = win[(win["tis"] < MAX_TIS) & ~win["in_fit"]]
    ses = prim.groupby(["mouse", "recording"]).agg(
        n=("ll", "size"), ll_mean=("ll", "mean"), ll_q05=("ll", lambda x: float(np.quantile(x, 0.05))),
        low_share=("low", "mean"), resid_mean=("resid", "mean")).reset_index()
    ses["ll_z_in_animal"] = ses.groupby("mouse")["ll_mean"].transform(robust_z)
    ses["low_z_in_animal"] = ses.groupby("mouse")["low_share"].transform(robust_z)
    fit_ses = win.loc[win["in_fit"], ["mouse", "recording"]].drop_duplicates()
    ses["in_model_fit"] = pd.MultiIndex.from_frame(ses[["mouse", "recording"]]).isin(
        pd.MultiIndex.from_frame(fit_ses))
    ses = ses.merge(s[["mouse", "recording", "week", "arena"]], on=["mouse", "recording"])
    ses = ses.sort_values("ll_z_in_animal").reset_index(drop=True)
    ses.to_csv(a.out / "sessions.csv", index=False)
    info = {"model": voc["model_path"], "fit_windows": len(fit_ll), "fit_ll_q01": thr,
            "fit_ll_median": float(np.median(fit_ll)), "sessions": len(ses)}
    (a.out / "info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))
    cols = ["mouse", "recording", "week", "arena", "in_model_fit", "n", "ll_mean", "ll_z_in_animal", "low_share",
            "low_z_in_animal", "resid_mean"]
    print("lowest 15 sessions by within-animal z of the mean log-likelihood (min 0-30, windows not in the fit):")
    print(ses[cols].head(15).round(3).to_string(index=False))
    print("highest 10 by share of windows below the fit windows' 1st percentile:")
    print(ses.sort_values("low_share", ascending=False)[cols].head(10).round(3).to_string(index=False))
    if a.watch:
        pm_all = per_min.reset_index()
        for item in a.watch:
            mouse, rec = item.split(":", 1)
            pm = pm_all[(pm_all["mouse"] == mouse) & (pm_all["recording"] == rec) & (pm_all["minute"] < 60)]
            if len(pm):
                print(f"per minute 0-59, {mouse} {rec} (minute:low_share/ll_mean):")
                print(" ".join(f"{int(r.minute)}:{r.low_share:.2f}/{r.ll_mean:.0f}" for r in pm.itertuples()))


# ---------------------------------------------------------------- animals

def animals_main(a: argparse.Namespace) -> None:
    s = included(a.sessions)
    frames = []
    for p in sorted((a.labels / "labels").glob("*.parquet")):
        if a.only and p.stem not in a.only:
            continue
        lab = pd.read_parquet(p, columns=["part_id", "recording", "t_start", "tis", "state", "vocab"])
        lab = lab[lab["recording"].isin(s["recording"]) & (lab["tis"] < MAX_TIS)]
        lab["mouse"] = p.stem
        frames.append(lab)
    lab = pd.concat(frames, ignore_index=True).merge(s[["mouse", "recording", "week"]], on=["mouse", "recording"])
    lab = lab.sort_values(["mouse", "part_id", "t_start"]).reset_index(drop=True)
    seg_break = (lab["part_id"] != lab["part_id"].shift()) | (lab["t_start"].diff() > 0.45)
    n_animals = lab["mouse"].nunique()
    a.out.mkdir(parents=True, exist_ok=True)
    for col in ("vocab", "state"):
        x = lab[col].to_numpy()
        new = seg_break.to_numpy() | np.r_[True, x[1:] != x[:-1]]
        run_id = np.cumsum(new)
        runs = pd.DataFrame({"s": x[new], "len": np.bincount(run_id)[1:]})
        tot = lab.groupby("mouse").size()
        cnt = lab.groupby([col, "mouse"]).size().unstack(fill_value=0)
        usage = cnt / tot  # per-animal usage share of each state
        conc = usage.max(axis=1) / usage.sum(axis=1)
        top = usage.idxmax(axis=1)
        rows = []
        for st in cnt.index:
            tm = top[st]
            ls = lab[(lab["mouse"] == tm)]
            per_ses = ls.groupby("week")[col].apply(lambda v, st=st: float((v == st).mean()))
            rl = runs.loc[runs["s"] == st, "len"].to_numpy()
            mean_run = rl.mean()
            p_geo = 1 / mean_run
            rows.append({col: int(st), "windows": int(cnt.loc[st].sum()), "share_all": cnt.loc[st].sum() / len(lab),
                         "concentration": float(conc[st]), "top_animal": tm,
                         "animals_over_0.1pct": int((usage.loc[st] > 0.001).sum()),
                         "top_weeks_over_1pct": int((per_ses > 0.01).sum()), "top_weeks": int(len(per_ses)),
                         "top_first_week_over_1pct": int(per_ses.index[per_ses > 0.01].min())
                         if (per_ses > 0.01).any() else -1,
                         "mean_run_s": mean_run * 0.3, "p_run1_obs": float((rl == 1).mean()), "p_run1_geom": p_geo,
                         "cv_obs": float(rl.std() / mean_run), "cv_geom": float(np.sqrt(1 - p_geo))})
        df = pd.DataFrame(rows).sort_values("concentration", ascending=False)
        df.to_csv(a.out / f"{col}.csv", index=False)
        print(f"== {col}: {len(df)} states, {n_animals} animals (even = {1 / n_animals:.3f}); "
              f"concentration > 0.5: {(df['concentration'] > 0.5).sum()}, > 0.3: {(df['concentration'] > 0.3).sum()}")
        print(df.head(12).round(3).to_string(index=False))
        print(f"dwell: P(run = 1 window) observed / geometric, median over states "
              f"{(df['p_run1_obs'] / df['p_run1_geom']).median():.2f}; CV observed / geometric, median "
              f"{(df['cv_obs'] / df['cv_geom']).median():.2f}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("boundaries")
    b.add_argument("--labels", type=Path, required=True, help="an analysis dir (labels/ + vocabulary_used.json)")
    n = sub.add_parser("novelty")
    n.add_argument("--vocabulary", type=Path, required=True, help="vocabulary_used.json (its model_path is used)")
    n.add_argument("--fit", type=Path, required=True, help="the model's fit dir (per-animal fit windows)")
    n.add_argument("--watch", nargs="*", help="mouse:recording items to print per minute")
    an = sub.add_parser("animals")
    an.add_argument("--labels", type=Path, required=True)
    for p in (b, n, an):
        p.add_argument("--sessions", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--only", nargs="*", help="smoke test: these animals only")
    for p in (b, n):
        p.add_argument("--cohort", action="append", required=True, help="name=dir of per-animal outputs")
        p.add_argument("--jobs", type=int, default=13)
    a = ap.parse_args(argv)
    {"boundaries": boundaries_main, "novelty": novelty_main, "animals": animals_main}[a.cmd](a)


if __name__ == "__main__":
    main()
