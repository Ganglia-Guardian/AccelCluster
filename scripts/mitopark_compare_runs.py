"""Compare two labelled MitoPark runs (e.g. a refit without some sessions vs the original), genotype-blind.

    python scripts/mitopark_compare_runs.py --a /work/ac-out/mitopark --b /work/ac-out/mitopark-imuoff \
        --design A --out /work/reports/imu-off-2026-11-19/refit_A.json

Reads ``<run>/analysis-<design>/`` (labels, readouts.csv, vocabulary_used.json) and the split-half stability of
the vocabulary's K. Reports: the two vocabularies; label agreement (ARI) in minutes 0-30 of the sessions included in
both, next to the split-half ARI at the same K (the agreement of two fits of the same data); the primary readout
(3D-arena vertical share, minutes 0-30) per session and the per-animal slope over weeks (same rule as the stats
step); entropy rate per session. Never reads genotype.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

PRIMARY_ARENA = "3d_high"


def slopes(df: pd.DataFrame, col: str, min_weeks: int = 5) -> pd.Series:
    out = {}
    for m, g in df.groupby("mouse"):
        g = g.dropna(subset=[col])
        if g["week"].nunique() >= min_weeks:
            out[m] = float(np.polyfit(g["week"], g[col], 1)[0])
    return pd.Series(out)


def split_half_ari(run: Path, design: str, model: str) -> float | None:
    st = json.loads((run / f"fit-{design}" / "resolution" / "hmm-vocab" / "frac1_block150" / "stability.json")
                    .read_text())
    k = model.split("n_states")[1].split("_")[0]
    c = st["curve"].get(k)
    return None if c is None else float(c["mean"])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--a", type=Path, required=True)
    ap.add_argument("--b", type=Path, required=True)
    ap.add_argument("--design", choices=["A", "B"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--b-analysis", type=Path, help="labels of run --b with another vocabulary (mitopark_analysis.py "
                    "label --vocabulary); default <b>/analysis-<design>")
    a = ap.parse_args(argv)
    da, db = a.a / f"analysis-{a.design}", a.b_analysis or a.b / f"analysis-{a.design}"
    va, vb = (json.loads((d / "vocabulary_used.json").read_text()) for d in (da, db))
    res: dict = {"design": a.design, "a": str(da), "b": str(db)}
    for name, v, run in (("vocab_a", va, a.a), ("vocab_b", vb, a.b)):
        res[name] = {"model": v["model"], "K": v["K"], "V": v["V"], "n_vertical": len(v["vertical"]),
                     "n_kinematic": v["n_used"]["kinematic"], "n_transition": v["n_used"]["transition"],
                     "split_half_ari_at_K": split_half_ari(run, a.design, v["model"])}
    sa = pd.read_csv(a.a / "sessions.csv", keep_default_na=False)
    sb = pd.read_csv(a.b / "sessions.csv", keep_default_na=False)
    inc = (sa[sa["included"].astype(str) == "True"][["mouse", "recording"]]
           .merge(sb[sb["included"].astype(str) == "True"][["mouse", "recording"]]))
    # labels: minutes 0-30 of sessions included in both runs
    ari, n = {}, 0
    lab_a, lab_b = [], []
    for p in sorted((da / "labels").glob("*.parquet")):
        x = pd.read_parquet(p)
        y = pd.read_parquet(db / "labels" / p.name)
        # match by time: runs can differ in which windows exist (board-off data removed), which renumbers them
        k = x[["recording", "tis"]].merge(y[["recording", "tis"]], validate="one_to_one")
        x, y = (k.merge(v, on=["recording", "tis"], how="left") for v in (x, y))
        keep = (x["tis"] < 1800) & x["recording"].isin(inc.loc[inc["mouse"] == p.stem, "recording"])
        lab_a.append(x.loc[keep, ["state", "vocab", "kin", "trans", "vertical"]])
        lab_b.append(y.loc[keep, ["state", "vocab", "kin", "trans", "vertical"]])
        n += int(keep.sum())
    la, lb = pd.concat(lab_a), pd.concat(lab_b)
    for c in ("state", "vocab", "kin", "trans"):
        ari[c] = round(float(adjusted_rand_score(la[c], lb[c])), 3)
    va_, vb_ = la["vertical"].to_numpy(), lb["vertical"].to_numpy()
    res["labels"] = {"windows": n, "ari": ari, "vertical_share_a": round(float(va_.mean()), 4),
                     "vertical_share_b": round(float(vb_.mean()), 4),
                     "vertical_both": int((va_ & vb_).sum()), "vertical_a_only": int((va_ & ~vb_).sum()),
                     "vertical_b_only": int((~va_ & vb_).sum())}
    # readouts
    ra, rb = (pd.read_csv(d / "readouts.csv") for d in (da, db))
    key = ["mouse", "recording", "week", "arena", "set"]
    m = ra.merge(rb, on=key, suffixes=("_a", "_b"))
    p = m[(m["set"] == "0-30") & (m["arena"] == PRIMARY_ARENA)]
    d = p["vertical_share_b"] - p["vertical_share_a"]
    res["primary_sessions"] = {
        "n": len(p), "pearson_r": round(float(np.corrcoef(p["vertical_share_a"], p["vertical_share_b"])[0, 1]), 3),
        "spearman_r": round(float(p["vertical_share_a"].rank().corr(p["vertical_share_b"].rank())), 3),
        "mean_a": round(float(p["vertical_share_a"].mean()), 4),
        "mean_b": round(float(p["vertical_share_b"].mean()), 4),
        "sd_between_sessions_a": round(float(p["vertical_share_a"].std()), 4),
        "mean_abs_diff": round(float(d.abs().mean()), 4), "max_abs_diff": round(float(d.abs().max()), 4)}
    e = m[m["set"] == "0-30"]
    res["entropy_rate_sessions"] = {"n": len(e), "pearson_r": round(float(
        np.corrcoef(e["entropy_rate_a"], e["entropy_rate_b"])[0, 1]), 3)}
    # per-animal slopes: common sessions, and each run's own sessions (what the stats step would see)
    pa = ra[(ra["set"] == "0-30") & (ra["arena"] == PRIMARY_ARENA)]
    pb = rb[(rb["set"] == "0-30") & (rb["arena"] == PRIMARY_ARENA)]
    common = p.rename(columns={"vertical_share_a": "va", "vertical_share_b": "vb"})
    s_common_a, s_common_b = slopes(common, "va"), slopes(common, "vb")
    s_own_a, s_own_b = slopes(pa, "vertical_share"), slopes(pb, "vertical_share")
    tab = pd.DataFrame({"slope_a": s_own_a, "slope_b": s_own_b, "slope_a_common": s_common_a,
                        "slope_b_common": s_common_b})
    tab["n_weeks_a"] = pa.groupby("mouse")["week"].nunique()
    tab["n_weeks_b"] = pb.groupby("mouse")["week"].nunique()
    sd = float(tab["slope_a"].std())
    res["slopes"] = {
        "sd_between_animals_a": round(sd, 5),
        "pearson_r_own": round(float(tab["slope_a"].corr(tab["slope_b"])), 3),
        "pearson_r_common": round(float(tab["slope_a_common"].corr(tab["slope_b_common"])), 3),
        "max_abs_change_own_in_sd": round(float((tab["slope_b"] - tab["slope_a"]).abs().max() / sd), 3),
        "per_animal": tab.round(5).reset_index(names="mouse").to_dict(orient="records")}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k != "slopes"}, indent=1, default=float))
    print(json.dumps({k: v for k, v in res["slopes"].items() if k != "per_animal"}, indent=1))
    print(tab.round(5).to_string())


if __name__ == "__main__":
    main()
