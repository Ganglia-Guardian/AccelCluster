"""Paper 1 composition analysis (Fig 2-4; SPEC "Paper 1 protocol" 3-7): label both rounds with the frozen round-1
dictionary, freeze terrain and effort classes on round 1, test them on round 2.

    python scripts/paper1_composition.py --root /work/ac-out/paper1 --run dict --jobs 6

Writes ``<root>/composition/``: ``<round>/labels/<mouse>.parquet``, ``occupancy_<level>.csv`` (round x mouse x arena x
motif), ``classes_<level>.csv`` (round 1), ``tests.json`` (round 2). Levels: kin (primary), vocab (support).
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from mitopark_analysis import label_animal, load_vocabulary  # noqa: E402
from paper1_sets import ARENAS, FLAT, TERRAIN, WINDOW_S, recorded_time  # noqa: E402

LEVELS = ("kin", "vocab")
GAP_S = 0.45  # a longer step between windows ends a bout
WINDOWS_PER_SESSION = WINDOW_S / 0.3
MAX_GAP_DAYS = 42  # round 2: 8 mice went from low to high in 20-28 days, 5 in 58-61 (high only in August)


def sign_flip(x: np.ndarray) -> float:
    """Exact two-sided sign-flip p of the mean of ``x`` (one value per mouse)."""
    x = np.asarray(x, float)
    signs = np.array(list(itertools.product((1.0, -1.0), repeat=len(x))))
    return float((np.abs(signs @ x) >= abs(x.sum()) - 1e-12).mean())


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    q = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1.0)
    return out


def log2_enrichment(occ: pd.DataFrame) -> pd.DataFrame:
    """Mouse x motif log2(3D / flat) from a (mouse, arena) x motif occupancy table; pseudocount = one window."""
    eps = 1.0 / WINDOWS_PER_SESSION
    mean = {k: occ[occ.index.get_level_values("arena").isin(v)].groupby(level="mouse").mean()
            for k, v in (("3d", TERRAIN), ("flat", FLAT))}
    return np.log2((mean["3d"] + eps) / (mean["flat"] + eps))


def terrain_classes(occ: pd.DataFrame, q: float = 0.05) -> pd.DataFrame:
    fe = log2_enrichment(occ)
    t = pd.DataFrame({"log2_fe": fe.mean(), "p": [sign_flip(fe[c].to_numpy()) for c in fe],
                      "mice_same_sign": [int((np.sign(fe[c]) == np.sign(fe[c].mean())).sum()) for c in fe]})
    t["q"] = bh(t["p"].to_numpy())
    t["terrain"] = np.where(t["q"] > q, "shared", np.where(t["log2_fe"] > 0, "volumetric", "planar"))
    return t


def effort_classes(bouts: pd.DataFrame) -> pd.DataFrame:
    """Motif median and IQR of bout-median TBA, tertiles of the motif ranking, and the rank agreement across mice."""
    g = bouts.groupby("motif")["tba"]
    t = pd.DataFrame({"tba": g.median(), "tba_iqr": g.quantile(0.75) - g.quantile(0.25), "bouts": g.size()})
    rank = t["tba"].rank(method="first").to_numpy() - 1
    t["effort"] = np.array(["low", "medium", "high"])[(rank * 3 // len(t)).astype(int)]
    per = bouts.groupby(["mouse", "motif"])["tba"].median().unstack("mouse")
    t.attrs["rank_rho_min"] = float(min(per[m].corr(t["tba"], method="spearman") for m in per))
    return t


def bouts_of(lab: pd.DataFrame, level: str) -> pd.DataFrame:
    """Bouts of one session's windows (time order): motif, windows, median TBA."""
    new = ((lab[level] != lab[level].shift()) | (lab["part_id"] != lab["part_id"].shift())
           | (lab["t_start"].diff() > GAP_S)).cumsum()
    g = lab.groupby(new.to_numpy())
    return pd.DataFrame({"motif": g[level].first(), "n": g.size(), "tba": g["tba"].median()})


def contrasts(share: pd.DataFrame) -> pd.DataFrame:
    """Per mouse (rows) from arena columns: terrain effect, area control, graded slope."""
    s = share[list(ARENAS)]
    d3 = s[list(TERRAIN)].mean(axis=1)
    return pd.DataFrame({"terrain": d3 - s[list(FLAT)].mean(axis=1),
                         "beyond_area": (d3 - s["open"]) - (s["open"] - s["restricted"]),
                         "area": s["open"] - s["restricted"], "graded": (s["3d_high"] - s["3d_low"]) / 2})


def summarise(x: pd.Series) -> dict:
    return {"n": len(x), "mean": float(x.mean()), "sem": float(x.sem()), "mice_positive": int((x > 0).sum()),
            "p": sign_flip(x.to_numpy())}


def cramers_v(a: pd.Series, b: pd.Series) -> float:
    ct = pd.crosstab(a, b).to_numpy(float)
    e = ct.sum(1, keepdims=True) * ct.sum(0, keepdims=True) / ct.sum()
    k = min(ct.shape) - 1
    return float(np.sqrt(((ct - e) ** 2 / e).sum() / ct.sum() / k)) if k else float("nan")


def tests(occ: pd.DataFrame, cls: pd.DataFrame, order: list[str]) -> dict:
    """Round-2 tests and the order check, from occupancy indexed (round, mouse, arena) and frozen classes."""
    res: dict = {}
    shares = {"volumetric": occ[cls.index[cls["terrain"] == "volumetric"]].sum(axis=1),
              "high_effort": occ[cls.index[cls["effort"] == "high"]].sum(axis=1)}
    for name, s in shares.items():
        wide = s.unstack("arena")
        res[name] = {"mean_by_arena_r2": wide.loc["r2", order].mean().to_dict(),
                     "r2": {k: summarise(v) for k, v in contrasts(wide.loc["r2"]).items()}}
        both = wide.loc["r1"].index.intersection(wide.loc["r2"].index)
        back = wide.loc["r1"].loc[both, "3d_high"] - wide.loc["r2"].loc[both, "restricted"]
        res[name]["order_check_r1_high_minus_r2_small_flat"] = summarise(back)
    fam = [("volumetric", "graded"), ("high_effort", "terrain"), ("high_effort", "beyond_area"),
           ("high_effort", "graded")]
    for (a, b), q in zip(fam, bh(np.array([res[a]["r2"][b]["p"] for a, b in fam])), strict=True):
        res[a]["r2"][b]["q"] = float(q)
    return res


def time_checks(occ: pd.DataFrame, cls: pd.DataFrame, start: pd.Series) -> dict:
    """SPEC Paper 1 amendment 2. ``start`` = session start, indexed like ``occ`` (round, mouse, arena).

    repeat: same arena, round 2 minus round 1, per mouse, arena mean. adjusted: round-2 contrasts after removing the
    mouse's change per week times the time between the arenas. graded_short_gap: the graded slope without mice whose
    low and high sessions are more than ``MAX_GAP_DAYS`` apart."""
    days = ((start - start.min()).dt.total_seconds() / 86400).unstack("arena")[list(ARENAS)]
    gap = (days["3d_high"] - days["3d_low"]).loc["r2"]
    res: dict = {}
    for name, col, val in (("volumetric", "terrain", "volumetric"), ("high_effort", "effort", "high")):
        wide = occ[cls.index[cls[col] == val]].sum(axis=1).unstack("arena")[list(ARENAS)]
        both = wide.loc["r1"].index.intersection(wide.loc["r2"].index)
        change = wide.loc["r2"].loc[both] - wide.loc["r1"].loc[both]
        weeks = (days.loc["r2"].loc[both] - days.loc["r1"].loc[both]) / 7
        rate = change.mean(axis=1) / weeks.mean(axis=1)
        d2 = days.loc["r2"].loc[both]
        adj = wide.loc["r2"].loc[both] - d2.sub(d2.mean(axis=1), axis=0).mul(rate, axis=0) / 7
        raw = contrasts(wide.loc["r2"].loc[both])
        res[name] = {"repeat": summarise(change.mean(axis=1)), "repeat_by_arena": change.mean().to_dict(),
                     "weeks_between": float(weeks.to_numpy().mean()),
                     "same_mice_unadjusted": {k: summarise(raw[k]) for k in raw},
                     "adjusted": {k: summarise(v) for k, v in contrasts(adj).items()},
                     "graded_short_gap": summarise(contrasts(wide.loc["r2"])["graded"][gap <= MAX_GAP_DAYS])}
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--run", default="dict")
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args(argv)
    out = a.root / "composition"
    voc = load_vocabulary(a.root / "fit", a.run, None)
    ses = pd.read_csv(a.root / "sessions.csv", keep_default_na=False)
    ses = ses[ses["included"].astype(str).eq("True") & ses["complete"].astype(str).eq("True")]
    todo = list(ses[["round", "mouse"]].drop_duplicates().itertuples(index=False, name=None))
    with ProcessPoolExecutor(a.jobs) as ex:
        paths = list(ex.map(label_animal, [str(a.root / r / m) for r, m in todo], [voc] * len(todo),
                            [str(out / r) for r, _ in todo]))
    occ: dict = {lv: {} for lv in LEVELS}
    bouts: dict = {lv: [] for lv in LEVELS}
    for (r, m), p in zip(todo, paths, strict=True):
        lab = pd.read_parquet(p)
        kin = pd.read_parquet(a.root / r / m / "kinematics.parquet", columns=["window", "av2", "ah2"])
        assert (kin["window"].to_numpy() == lab["window"].to_numpy()).all()
        lab["tba"] = np.sqrt(kin["av2"] + kin["ah2"]).to_numpy()
        lab["rec_s"] = recorded_time(lab)
        for s in ses[(ses["round"] == r) & (ses["mouse"] == m)].itertuples():
            x = lab[(lab["recording"] == s.recording) & (lab["rec_s"] < WINDOW_S)].sort_values("tis")
            for lv in LEVELS:
                occ[lv][r, m, s.arena] = x[lv].value_counts(normalize=True)
                if r == "r1":
                    bouts[lv].append(bouts_of(x, lv).assign(mouse=m))
    start = pd.to_datetime(ses.set_index(["round", "mouse", "arena"])["start"])
    res = {"model": voc["model"], "V": voc["V"], "n_kinematic": voc["n_used"]["kinematic"]}
    for lv in LEVELS:
        o = pd.DataFrame(occ[lv]).T.fillna(0.0).sort_index(axis=1)
        o.index.names = ["round", "mouse", "arena"]
        o.to_csv(out / f"occupancy_{lv}.csv")
        eff = effort_classes(pd.concat(bouts[lv]))
        cls = terrain_classes(o.loc["r1"]).join(eff)
        cls.to_csv(out / f"classes_{lv}.csv", index_label="motif")
        known = cls.dropna(subset=["effort"])
        res[lv] = {"classes": cls["terrain"].value_counts().to_dict(),
                   "cramers_v": cramers_v(known["terrain"], known["effort"]),
                   "tba_rank_rho_min_mouse": eff.attrs["rank_rho_min"], **tests(o, cls, list(ARENAS)),
                   "time_checks": time_checks(o, cls, start)}
    (out / "tests.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
