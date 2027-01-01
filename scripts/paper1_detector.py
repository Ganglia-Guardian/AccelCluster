"""Paper 1, climb detector from the IMU alone (SPEC "Paper 1 protocol" amendment 4): learn climbs and descents from the
surface height under the mouse in round 1, then count them in every arena of round 2, flat ones included.

    python scripts/paper1_detector.py --root ../ac-out/paper1 --out ../ac-out/paper1/disamb/round2

Features are differences from the median of the session's moving windows (unsupervised), so neither the way the sensor
sits nor a long rest sets the reference. The detector is trained inside the 3D arenas only and its threshold is the
score that the flat arenas of round-1 mice it wasn't trained on exceed ``FLAT_PER_HOUR`` windows per hour.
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
from paper1_climb import KIN, MAX_GAP_DAYS, classify, summary  # noqa: E402
from paper1_composition import bh, contrasts  # noqa: E402
from paper1_sets import ARENAS, WINDOW_S, recorded_time  # noqa: E402

ACTIVE_DPS = 5.0  # gyro-y SD of a moving window (amendment 1)
FLAT_PER_HOUR = 5.0
NEGATIVES = 2500  # per mouse
NEAR = 2  # windows (0.6 s) between a detection and the climb it belongs to
LAGS_KIN, LAGS_EXT = (-3, -2, -1, 0, 1, 2, 3), (-3, 0, 3)
SIGN = {"up": 1, "down": -1}


def load(root: Path, rnd: str, mouse: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(windows with motif, arena, height class; feature matrix with context)."""
    s = pd.read_csv(root / "sessions.csv", keep_default_na=False)
    s = s[(s["round"] == rnd) & (s["mouse"] == mouse) & (s["complete"].astype(str) == "True")]
    if rnd == "r2":
        s = s[s["included"].astype(str) == "True"]
    lab = pd.read_parquet(root / "composition" / rnd / "labels" / f"{mouse}.parquet",
                          columns=["window", "part_id", "recording", "kin", "tis"])
    lab["rec_s"] = recorded_time(lab)
    kin = pd.read_parquet(root / rnd / mouse / "kinematics.parquet", columns=["window", *KIN])
    ext = pd.read_parquet(root / "disamb" / rnd / f"{mouse}.parquet")
    d = lab.merge(kin, on="window", validate="1:1").merge(ext, on="window", validate="1:1")
    d["arena"] = d["recording"].map(s.set_index("recording")["arena"])
    d = d[d["arena"].notna()].reset_index(drop=True)
    d["active"] = d["gyro_y_sd"] > ACTIVE_DPS
    for c in KIN[3:]:
        d[c] = np.log(d[c] + 1e-5)
    cols = [*KIN, *ext.columns.drop("window")]
    d[cols] = (d[cols] - d[cols].where(d["active"]).groupby(d["recording"]).transform("median")).astype(np.float32)
    win = root / "climb" / ("win" if rnd == "r1" else "r2/win") / f"{mouse}.parquet"
    h = classify(pd.read_parquet(win).reset_index(drop=True))[["window", "dz", "cls", "known"]]
    d = d.merge(h, on="window", how="left").sort_values(["recording", "tis"]).reset_index(drop=True)
    d["known"] = d["known"].fillna(False).astype(bool)
    g = d.groupby("part_id")
    x = pd.concat([*[g[KIN].shift(-k).add_suffix(f"@{k}") for k in LAGS_KIN],
                   *[g[list(ext.columns.drop("window"))].shift(-k).add_suffix(f"@{k}") for k in LAGS_EXT]], axis=1)
    return d[["part_id", "recording", "arena", "kin", "rec_s", "active", "dz", "cls", "known"]].assign(mouse=mouse), x


def examples(root: Path, mouse: str, direction: str) -> pd.DataFrame:
    """Round 1, 3D only: every climb (or descent) window, and moving windows without one."""
    d, x = load(root, "r1", mouse)
    pos = np.flatnonzero(d["cls"] == direction)
    neg = np.flatnonzero(d["known"] & (SIGN[direction] * d["dz"] < 30) & d["active"])
    k = np.r_[pos, np.random.default_rng(0).choice(neg, NEGATIVES, replace=False)]
    return x.loc[k].assign(y=np.r_[np.ones(len(pos)), np.zeros(NEGATIVES)], mouse=mouse)


def fit_score(train: pd.DataFrame, root: Path, rnd: str, mice: list[str], direction: str) -> list[pd.DataFrame]:
    """Fit on ``train`` and score every window of ``mice``."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    cols = list(train.columns.drop(["y", "mouse"]))
    w = np.where(train["y"] == 1, 0.5 / train["y"].mean(), 0.5 / (1 - train["y"].mean()))
    model = HistGradientBoostingClassifier(max_iter=80, learning_rate=0.1, min_samples_leaf=40, l2_regularization=1,
                                           random_state=0).fit(train[cols], train["y"], sample_weight=w)
    out = []
    for m in mice:
        d, x = load(root, rnd, m)
        out.append(d.assign(score=model.predict_proba(x[cols])[:, 1], direction=direction))
    return out


def runs(on: np.ndarray, part: np.ndarray) -> np.ndarray:
    """Event number per window (0 = none); consecutive windows of one part are one event."""
    prev = np.r_[False, on[:-1] & (part[1:] == part[:-1])]
    return np.where(on, np.cumsum(on & ~prev), 0)


def near(on: np.ndarray, part: np.ndarray, k: int = NEAR) -> np.ndarray:
    g = pd.Series(on.astype(float)).groupby(part)
    return np.nanmax([g.shift(i).to_numpy() for i in range(-k, k + 1)], axis=0) > 0


def counts(d: pd.DataFrame, threshold: float) -> dict:
    """Detections per hour in each arena (first hour; ``all`` = whole session), and against the height:
    recall = climbs with a detection within 0.6 s; precision = detections with >= 50 mm in that direction within 0.6 s.
    """
    on, part = (d["score"] >= threshold).to_numpy(), d["part_id"].to_numpy()
    ev, early = runs(on, part), (d["rec_s"] < WINDOW_S).to_numpy()
    res = {}
    for a in ARENAS:
        here = (d["arena"] == a).to_numpy()
        for name, k in (("", here & early), ("all ", here)):
            res[name + a] = len(np.unique(ev[k & on])) / max(k.sum() * 0.3 / 3600, 1e-9)
    sign = SIGN[d["direction"].iloc[0]]
    true = (d["cls"] == d["direction"]).to_numpy()
    res["recall"] = float(pd.Series(near(on, part)[true]).groupby(runs(true, part)[true]).max().mean())
    k = on & d["known"].to_numpy()
    res["precision"] = float(pd.Series(near((sign * d["dz"] >= 50).to_numpy(), part)[k]).groupby(ev[k]).max().mean())
    return res


def threshold_of(scores: list[pd.DataFrame]) -> float:
    flat = np.sort(np.concatenate([s["score"][~s["arena"].str.startswith("3d")] for s in scores]))[::-1]
    return float(flat[int(FLAT_PER_HOUR * len(flat) * 0.3 / 3600)])


def family(rate: pd.DataFrame, gap_days: pd.Series, seen: set[str]) -> dict:
    """Contrasts of log2(1 + detections per hour), one value per mouse, BH over the three."""
    c = contrasts(np.log2(1 + rate[list(ARENAS)]))[["terrain", "beyond_area", "graded"]]
    res = {k: summary(c[k]) for k in c}
    for v, q in zip(res.values(), bh(np.array([v["p"] for v in res.values()])), strict=True):
        v["q"] = float(q)
    return {**res, "new_animals": {k: summary(c[k][~c.index.isin(seen)]) for k in c},
            "graded_short_gap": summary(c["graded"][gap_days.reindex(c.index) <= MAX_GAP_DAYS])}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="prefix of the output files")
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args(argv)
    one, two = (sorted(p.stem for p in (a.root / "climb" / d).glob("*.parquet")) for d in ("win", "r2/win"))
    s = pd.read_csv(a.root / "sessions.csv", keep_default_na=False)
    s = s[(s["round"] == "r2") & (s["included"].astype(str) == "True")]
    day = s.assign(t=pd.to_datetime(s["start"])).pivot(index="mouse", columns="arena", values="t")
    res, tables = {}, []
    with ProcessPoolExecutor(a.jobs) as ex:
        train = {k: list(ex.map(examples, [a.root] * len(one), one, [k] * len(one))) for k in SIGN}
        out1 = {(k, m): ex.submit(fit_score, pd.concat([t for t in train[k] if t["mouse"].iloc[0] != m]), a.root, "r1",
                                  [m], k) for k in SIGN for m in one}
        out2 = {(k, i): ex.submit(fit_score, pd.concat(train[k]), a.root, "r2", two[i::4], k)
                for k in SIGN for i in range(4)}
        for k in SIGN:
            r1 = [x for (kk, _), f in out1.items() if kk == k for x in f.result()]
            r2 = [x for (kk, _), f in out2.items() if kk == k for x in f.result()]
            th = threshold_of(r1)
            tab = pd.DataFrame({(r, x["mouse"].iloc[0]): counts(x, th) for r, xs in (("r1", r1), ("r2", r2))
                                for x in xs}).T.rename_axis(["round", "mouse"])
            tables.append(tab.assign(direction=k))
            r = tab.loc["r2"]
            res[k] = {"threshold": th, "recall": float(r["recall"].mean()), "precision": float(r["precision"].mean()),
                      **family(r, (day["3d_high"] - day["3d_low"]).dt.days, set(one))}
            pd.concat(r1 + r2, keys=["r1"] * len(r1) + ["r2"] * len(r2), names=["round"]).reset_index(0).to_parquet(
                a.out.with_name(f"{a.out.name}_scores_{k}.parquet"), index=False)
    pd.concat(tables).to_csv(a.out.with_name(f"{a.out.name}_rates.csv"))
    a.out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
