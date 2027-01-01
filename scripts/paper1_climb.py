"""Paper 1, motifs and climbing (SPEC "Paper 1 protocol" amendment 3): do the motifs that marked climbing in round 1
mark it in round 2, and does climbing grow with terrain height?

    python scripts/paper1_climb.py --define <climb>/win --test <climb>/r2/win --sessions <csv> --out <json>

Input: one parquet per mouse with every 3D window, its motifs and kinematics, and the surface height under the mouse
(``ac-out/paper1/climb/heights.py``): z = height at mid window, dz / net / path = height change, displacement and path
length over +-14 video frames (px), rec_s = recorded seconds since the session started.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from paper1_composition import MAX_GAP_DAYS, bh, sign_flip  # noqa: E402

CLIMB_MM = 70.0  # 99.9th percentile of the height change that tracker error alone gives (round 1)
LEVEL_MM = 10.0
HOLD_MM = 40.0  # height range allowed in the second before and the second after
MOVE_PX = 51.0  # one hexagon
PATH_TOL = 0.1
MIN_PAIRS = 20
PSEUDO = 0.002
UP_MOTIF, DOWN_MOTIF = 10, 8  # kinematic motifs, fixed on round 1
TERRAIN = ("3d_low", "3d_mid", "3d_high")
KIN = ["pitch", "g_y", "g_z", "av2", "ah2", "gyro_x_sd", "gyro_y_sd", "gyro_z_sd"]
LAGS = range(-3, 4)


def classify(d: pd.DataFrame) -> pd.DataFrame:
    """Adds cls (up / down / level / other) and known (height and path known over the whole +-1.5 s)."""
    z = d.groupby("part_id")["z"]
    post = np.column_stack([z.shift(-k) for k in (2, 3, 4, 5)])
    pre = np.column_stack([z.shift(k) for k in (2, 3, 4, 5)])
    step = np.median(post, axis=1) - np.median(pre, axis=1)  # NaN if any is unknown
    hold = (np.ptp(post, axis=1) <= HOLD_MM) & (np.ptp(pre, axis=1) <= HOLD_MM)
    known = np.isfinite(step) & np.isfinite(d["path"]) & np.isfinite(d["dz"])
    dz = d["dz"]
    climb = (known & hold & (d["net"] >= MOVE_PX) & (dz.abs() >= CLIMB_MM) & (np.abs(step) >= CLIMB_MM)
             & (np.sign(dz) == np.sign(step)))
    level = known & (dz.abs() <= LEVEL_MM) & (np.abs(step) <= LEVEL_MM)
    cls = np.select([climb & (dz > 0), climb & (dz < 0), level], ["up", "down", "level"], "other")
    return d.assign(cls=cls, known=known)


def match_level(d: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Each climb/descent window with the level window of the same recording closest in path length (within 10%), each
    level window used once. Rows come in pairs; ``pair`` = the direction of the pair."""
    rows = []
    for _, r in d.groupby("recording"):
        lev = r[r["cls"] == "level"].sort_values("path")
        path, used = lev["path"].to_numpy(), np.zeros(len(lev), bool)
        for i, e in r[r["cls"].isin(["up", "down"])].sample(frac=1, random_state=seed).iterrows():
            a, b = np.searchsorted(path, [e["path"] * (1 - PATH_TOL), e["path"] * (1 + PATH_TOL)])
            free = a + np.flatnonzero(~used[a:b])
            if len(free):
                j = free[np.argmin(np.abs(path[free] - e["path"]))]
                used[j] = True
                rows += [(i, e["cls"], e["cls"]), (lev.index[j], "level", e["cls"])]
    m = pd.DataFrame(rows, columns=["i", "cls", "pair"])
    return d.loc[m["i"]].reset_index(drop=True).assign(cls=m["cls"], pair=m["pair"])


def climb_rates(d: pd.DataFrame, first_s: float = 3600.0) -> pd.DataFrame:
    """Per arena: climbs + descents per hour of known height (runs of event windows count once), first hour and whole
    session, and per minute of locomotion (>= one hexagon in 0.93 s)."""
    ev = d["cls"].isin(["up", "down"])
    new = ev & ~((d["cls"] == d["cls"].shift()) & (d["part_id"] == d["part_id"].shift()))
    x = d.assign(new=new, loco=d["known"] & (d["net"] >= MOVE_PX))
    out = {}
    for arena, g in x.groupby("arena"):
        early = g[g["rec_s"] < first_s]
        out[arena] = {"per_hour": early["new"].sum() / (early["known"].sum() * 0.3 / 3600),
                      "per_hour_all": g["new"].sum() / (g["known"].sum() * 0.3 / 3600),
                      "per_loco_min": g["new"].sum() / max(g["loco"].sum() * 0.3 / 60, 1e-9)}
    return pd.DataFrame(out).T


def prepare(path: Path) -> tuple[str, pd.DataFrame, pd.DataFrame]:
    """One mouse: matched pairs with +-0.9 s context (kinematics as difference from the recording's median), rates."""
    d = pd.read_parquet(path).reset_index(drop=True)
    for c in KIN[3:]:
        d[c] = np.log(d[c] + 1e-5)
    d[KIN] = d[KIN] - d.groupby("recording")[KIN].transform("median")
    d = classify(d)
    rates = climb_rates(d)
    g = d.groupby("part_id")
    d = pd.concat([d, *[g[[*KIN, "kin", "vocab"]].shift(-k).add_suffix(f"@{k}") for k in LAGS]], axis=1)
    whole = d["kin@-3"].notna() & d["kin@3"].notna()
    return path.stem, match_level(d[whole]).assign(mouse=path.stem), rates


def enrichment(pairs: pd.DataFrame, direction: str, motif: int, level: str = "kin") -> pd.DataFrame:
    """Per mouse: share of the motif in climbs (or descents) and in their matched level windows, log2 ratio."""
    p = pairs[pairs["pair"] == direction]
    p = p[p.groupby("mouse")["cls"].transform("size") >= 2 * MIN_PAIRS]
    hit = (p[level] == motif).groupby([p["mouse"], p["cls"]]).mean().unstack()
    e = pd.DataFrame({"event": hit[direction], "level": hit["level"]})
    return e.assign(log2=np.log2((e["event"] + PSEUDO) / (e["level"] + PSEUDO)))


def decoders(define: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Classifiers fitted on round 1 only, applied unchanged to round 2: AUC per mouse."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder

    out = []
    for feat in ("motifs", "imu"):
        cols = [f"{c}@{k}" for c in (["kin"] if feat == "motifs" else KIN) for k in LAGS]
        for pos, neg in (("up", "level"), ("down", "level"), ("up", "down")):
            def pick(x: pd.DataFrame, pos: str = pos, neg: str = neg) -> pd.DataFrame:
                x = x[x["cls"].isin([pos, neg])]
                return x[x["pair"] == pos] if neg == "level" else x

            a, b = pick(define), pick(test)
            model = (make_pipeline(OneHotEncoder(handle_unknown="ignore", min_frequency=20),
                                   LogisticRegression(C=0.1, max_iter=300)) if feat == "motifs" else
                     HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, random_state=0))
            model.fit(a[cols], a["cls"] == pos)
            for mouse, g in b.groupby("mouse"):
                if g["cls"].value_counts().reindex([pos, neg]).fillna(0).min() >= MIN_PAIRS:
                    auc = roc_auc_score(g["cls"] == pos, model.predict_proba(g[cols])[:, 1])
                    out.append((feat, f"{pos} vs {neg}", mouse, auc))
    return pd.DataFrame(out, columns=["features", "contrast", "mouse", "auc"])


def summary(x: pd.Series) -> dict:
    return {"n": len(x), "mean": float(x.mean()), "sem": float(x.sem()), "mice_positive": int((x > 0).sum()),
            "p": sign_flip(x.to_numpy())}


def run(define: dict, test: dict, gap_days: pd.Series, seen: set[str]) -> tuple[dict, dict[str, pd.DataFrame]]:
    """``define`` / ``test``: mouse -> (pairs, rates). ``seen``: mice the dictionary was fitted on."""
    a, b = (pd.concat([v[0] for v in s.values()], ignore_index=True) for s in (define, test))
    up, down = enrichment(b, "up", UP_MOTIF), enrichment(b, "down", DOWN_MOTIF)
    rate = pd.concat({m: v[1] for m, v in test.items()}, names=["mouse", "arena"])
    slope = {c: np.log2(rate[c].unstack()[list(TERRAIN)] + 1).pipe(lambda x: (x["3d_high"] - x["3d_low"]) / 2).dropna()
             for c in rate}
    res: dict = {"primary": {"climb_motif": summary(up["log2"]), "descent_motif": summary(down["log2"]),
                             "graded_climbing": summary(slope["per_hour"])}}
    q = bh(np.array([v["p"] for v in res["primary"].values()]))
    for v, qi in zip(res["primary"].values(), q, strict=True):
        v["q"] = float(qi)
    new = {"climb_motif": up["log2"], "descent_motif": down["log2"], "graded_climbing": slope["per_hour"]}
    res["new_animals"] = {k: summary(v[~v.index.isin(seen)]) for k, v in new.items()}
    short = gap_days.reindex(slope["per_hour"].index) <= MAX_GAP_DAYS
    res["graded_checks"] = {"short_gap": summary(slope["per_hour"][short]),
                            "whole_session": summary(slope["per_hour_all"]),
                            "per_loco_min": summary(slope["per_loco_min"])}
    dec = decoders(a, b)
    res["decoders"] = {f"{f}: {c}": {"auc": float(g["auc"].mean()), "min": float(g["auc"].min()), "n": len(g),
                                     "p": sign_flip(g["auc"].to_numpy() - 0.5)}
                       for (f, c), g in dec.groupby(["features", "contrast"])}
    return res, {"up": up, "down": down, "rates": rate.reset_index(), "decoders": dec}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--define", type=Path, required=True, help="round-1 window tables")
    ap.add_argument("--test", type=Path, required=True, help="round-2 window tables")
    ap.add_argument("--sessions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args(argv)
    with ProcessPoolExecutor(a.jobs) as ex:
        sets = [{m: (p, r) for m, p, r in ex.map(prepare, sorted(d.glob("*.parquet")))} for d in (a.define, a.test)]
    s = pd.read_csv(a.sessions, keep_default_na=False)
    s = s[(s["round"] == "r2") & (s["included"].astype(str) == "True")]
    day = s.assign(t=pd.to_datetime(s["start"])).pivot(index="mouse", columns="arena", values="t")
    res, tables = run(*sets, (day["3d_high"] - day["3d_low"]).dt.days, set(sets[0]))
    a.out.write_text(json.dumps(res, indent=1))
    for k, t in tables.items():
        t.to_csv(a.out.with_name(f"{a.out.stem}_{k}.csv"))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
