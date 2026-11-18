"""Clusterwise stability of fine states and their vertical-kinematic profile (LABNOTES iteration 4b).

    uv run python scripts/fine_clusters.py --out ~/ac-out/dev30 --dir ~/ac-out/dev30/resolution/hmm/frac1_block300 \
        [--profile n_states64_seed0] [--vertical-k 64]

1. For every half-pair (A, B) of ac-stability: each state of A is matched to the state of B with the highest Jaccard
   index over windows (both models label the same windows), and vice versa. Per K: number of states with Jaccard
   >= 0.75 / 0.6 (fpc::clusterboot, Hennig 2007: >= 0.75 stable; 0.6-0.75 a pattern with doubtful membership;
   < 0.6 not trusted). Hennig resamples by bootstrap; here the two halves stand in for the resample.
2. For one model: per-state kinematics from the cleaned IMU, in a gravity-aligned frame (orientation-invariant):
   vertical dynamic acceleration a_v = BA · ĝ, horizontal |BA − a_v ĝ|, vertical share = E[a_v²] / E[|BA|²]
   (1/3 for isotropic motion), pitch = −ĝ_x (device x ≈ anterior-posterior), gyro SD per axis.
3. ``--vertical-k K``: for every seed's half-model A at K, the number of reproducible vertical states
   (vertical share > 1/3 and Jaccard >= 0.6), and their usage (LABNOTES iteration 4e selection rule).
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from accelcluster.dataset import Dataset, open_dataset
from accelcluster.features import WIN, ProcessingOptions, _highpass, _medfilt


def jaccard_match(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """For each label of ``a`` (1..K), the best Jaccard index with any label of ``b``."""
    ct = pd.crosstab(a, b)
    inter = ct.to_numpy().astype(float)
    union = inter.sum(1, keepdims=True) + inter.sum(0, keepdims=True) - inter
    return pd.Series((inter / union).max(1), index=ct.index)


def window_kinematics(ds: Dataset) -> pd.DataFrame:
    opt = ProcessingOptions()
    rows = []
    for part in ds.parts:
        t, raw = part.motion()
        acc = raw[:, 0:3] * (opt.acc_range_g / 32768.0)
        gyr = raw[:, 3:6] * (opt.gyr_range_dps / 32768.0)
        med = np.column_stack([_medfilt(acc[:, i], opt.medfilt) for i in range(3)])
        gm = np.column_stack([_medfilt(gyr[:, i], opt.medfilt) for i in range(3)])
        ba = np.column_stack([_highpass(med[:, i], opt.highpass) for i in range(3)])
        ga = med - ba
        g = ga / np.linalg.norm(ga, axis=1, keepdims=True)
        av = (ba * g).sum(1)
        ah2 = (ba ** 2).sum(1) - av ** 2
        w = ds.windows[ds.windows["part_id"] == part.part_id]
        i0 = np.searchsorted(t, w["t_start"].to_numpy())  # this dataset's windows (hold-out sets have gaps)
        if (np.abs(t[np.minimum(i0, len(t) - 1)] - w["t_start"].to_numpy()) > 1e-6).any():
            raise ValueError(f"{part.part_id}: window starts not found in the cleaned samples")
        idx = i0[:, None] + np.arange(WIN)

        def r(x: np.ndarray, idx: np.ndarray = idx) -> np.ndarray:
            return x[idx]

        rows.append(pd.DataFrame({
            "window": w["window"].to_numpy(), "part_id": part.part_id,
            "pitch": r(-g[:, 0]).mean(1),
            "av2": r(av ** 2).mean(1), "ah2": r(ah2).mean(1),
            **{f"gyro_{ax}_sd": r(gm[:, i]).std(1) for i, ax in enumerate("xyz")},
        }))
    k = pd.concat(rows, ignore_index=True)
    # rows in ds.windows order (window numbers repeat across the animals of a cohort; part ids don't)
    k = ds.windows[["part_id", "window"]].merge(k, on=["part_id", "window"], how="left", validate="1:1")
    if k["pitch"].isna().any():
        raise ValueError(f"{int(k['pitch'].isna().sum())} windows without kinematics")
    return k[["window", *k.columns.drop(["window"])]]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--profile", default=None, help="half-model to profile, e.g. n_states64_seed0")
    p.add_argument("--vertical-k", type=int, default=None, help="count reproducible vertical states at this K")
    a = p.parse_args()
    ds = open_dataset(a.out)
    res: dict = {"per_K": {}}
    per_state = {}
    for f in sorted(a.dir.glob("*_A.pkl")):
        base = f.name.removesuffix("_A.pkl")
        lv = {h: pickle.loads((a.dir / f"{base}_{h}_levels.pkl").read_bytes())["labels"] for h in "AB"}
        ok = (lv["A"] > 0) & (lv["B"] > 0)
        ja = jaccard_match(lv["A"][ok], lv["B"][ok])
        jb = jaccard_match(lv["B"][ok], lv["A"][ok])
        K = int(base.split("_")[1].removeprefix("states"))
        per_state[base] = ja
        res["per_K"].setdefault(K, []).append({
            "pair": base, "K": K, "used_states": len(ja),
            "stable_075": int((ja >= 0.75).sum()), "pattern_06": int((ja >= 0.6).sum()),
            "stable_075_B": int((jb >= 0.75).sum()), "median_jaccard": round(float(ja.median()), 3),
            "share_windows_in_stable": round(float(pd.Series(lv["A"][ok]).isin(ja.index[ja >= 0.75]).mean()), 3)})
    summary = {K: {k: float(np.mean([r[k] for r in rs])) for k in rs[0] if k not in ("pair", "K")}
               for K, rs in sorted(res["per_K"].items())}
    res["summary"] = summary
    kin = window_kinematics(ds) if (a.profile or a.vertical_k) else None

    def profile(model: str) -> pd.DataFrame:
        lab = pickle.loads((a.dir / f"{model}_A_levels.pkl").read_bytes())["labels"]
        k = kin.assign(state=lab)
        prof = k[k.state > 0].groupby("state").agg(
            usage=("pitch", "size"), pitch=("pitch", "mean"), av2=("av2", "mean"), ah2=("ah2", "mean"),
            gyro_x_sd=("gyro_x_sd", "mean"), gyro_y_sd=("gyro_y_sd", "mean"), gyro_z_sd=("gyro_z_sd", "mean"))
        prof["usage"] = prof["usage"] / prof["usage"].sum()
        prof["vertical_share"] = prof["av2"] / (prof["av2"] + prof["ah2"])
        prof["dyn_rms_g"] = np.sqrt(prof["av2"] + prof["ah2"])
        prof["jaccard"] = per_state[model]
        return prof

    if a.profile:
        prof = profile(a.profile)
        res["profile"] = {"model": a.profile,
                          "states": prof.drop(columns=["av2", "ah2"]).round(3).reset_index().to_dict("records")}
    if a.vertical_k:
        per_seed = {}
        for model in sorted(m for m in per_state if m.startswith(f"n_states{a.vertical_k}_")):
            prof = profile(model)
            v = prof[(prof.vertical_share > 1 / 3) & (prof.jaccard >= 0.6)]
            per_seed[model] = {"n": len(v), "usage": round(float(v.usage.sum()), 4),
                               "n_vertical_any": int((prof.vertical_share > 1 / 3).sum())}
        res["vertical"] = {"K": a.vertical_k, "per_seed": per_seed,
                           "mean_n": float(np.mean([r["n"] for r in per_seed.values()]))}
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
