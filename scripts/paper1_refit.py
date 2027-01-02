"""Paper 1: dictionary on features that don't depend on how the sensor sits (SPEC "Paper 1 protocol" amendment 5).
Round 1 only.

    python scripts/paper1_refit.py prepare  --root /work/ac-out/paper1                # before the fit
    python scripts/paper1_refit.py evaluate --root /work/ac-out/paper1 --out <json>   # old against new dictionary

prepare: the 39 features of ``paper1_imu_features.py`` as differences from the median of the session's moving windows ->
``r1/<mouse>/features.parquet``, and the old fitting windows with these features -> ``fit_rel/<mouse>/``.
evaluate: the three criteria of amendment 5: split-half stability, labels after turning the sensor, climbs against
raised heads in the same posture. The surface height is used only here, never in the fit.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from mitopark_analysis import label_animal, load_vocabulary  # noqa: E402
from mitopark_sets import write_subset  # noqa: E402
from paper1_climb import LAGS, classify, summary  # noqa: E402

from accelcluster.dataset import Dataset  # noqa: E402

ACTIVE_DPS = 5.0  # gyro-y SD of a moving window (amendment 1)
TILT_DEG = 14.0  # SD of the sensor's tilt between round-1 mice
STILL_PX = 10.0  # a head raise in place: less travel than this in 0.93 s
POSTURE_DEG = 5.0
RUNS = {"old": ("fit", "dict"), "new": ("fit_rel", "rel")}


def relative(x: pd.DataFrame, active: np.ndarray, recording: np.ndarray) -> pd.DataFrame:
    """Difference from the median of the session's moving windows."""
    moving = x.astype(float)
    moving[~np.asarray(active)] = np.nan
    return (x - moving.groupby(np.asarray(recording)).transform("median")).astype(np.float32)


def prepare_mouse(mouse: str, root: Path) -> tuple[str, int]:
    """Sessions outside the analysis have no features: their windows get 0 and are never used."""
    d = root / "r1" / mouse
    w = pd.read_parquet(d / "windows.parquet", columns=["window", "part_id", "recording"])
    gyro = pd.read_parquet(d / "kinematics.parquet", columns=["window", "gyro_y_sd"])
    ext = pd.read_parquet(root / "disamb" / "r1" / f"{mouse}.parquet")
    m = ext.merge(w, on="window", validate="1:1").merge(gyro, on="window", validate="1:1")
    cols = list(ext.columns.drop("window"))
    f = relative(m[cols], (m["gyro_y_sd"] > ACTIVE_DPS).to_numpy(), m["recording"].to_numpy())
    if f.isna().any().any():
        raise ValueError(f"{mouse}: missing features")
    full = f.set_axis(m["window"].to_numpy()).reindex(w["window"]).fillna(0.0)
    full = full.rename_axis("window").reset_index()
    full.to_parquet(d / "features.parquet", index=False)
    used = pd.read_parquet(root / "fit" / mouse / "windows.parquet", columns=["window"])["window"]
    if not used.isin(m["window"]).all():
        raise ValueError(f"{mouse}: fitting windows without features")
    mask = w["window"].isin(used).to_numpy()
    n = write_subset(d, root / "fit_rel" / mouse, mask)
    full[mask].to_parquet(root / "fit_rel" / mouse / "features.parquet", index=False)
    return mouse, n


class Turned(Dataset):
    """The fitting windows of one mouse as if the sensor sat ``degrees`` further about one of its axes."""

    def __init__(self, fit_dir: Path, root: Path, axis: int, degrees: float, kind: str):
        from paper1_imu_features import imu_features
        from scipy.spatial.transform import Rotation

        from accelcluster.distance import cdf_transform
        from accelcluster.features import ProcessingOptions, features, window_histograms

        super().__init__(fit_dir)
        rot = Rotation.from_rotvec(np.radians(degrees) * np.eye(3)[axis]).as_matrix()
        w, out = self.windows, []
        for p in self.parts:
            k = w["part_id"] == p.part_id
            t, raw = p.motion()
            start = np.searchsorted(t, w.loc[k, "t_start"].to_numpy())
            if kind == "old":
                x = pd.DataFrame(window_histograms(features(raw, ProcessingOptions(), rotation=rot), start))
            else:
                turned = np.column_stack([raw[:, :3] @ rot.T, raw[:, 3:6] @ rot.T])
                x = imu_features(turned, start)
            out.append(x.set_axis(w.index[k]))
        x = pd.concat(out).loc[w.index]
        if kind == "old":
            self.__dict__["window_cdf"] = cdf_transform(x.to_numpy(), self.bin_counts)
        else:  # reference again from the turned signal: same moving windows, from the fitting stretches of each session
            kin = pd.read_parquet(root / "r1" / fit_dir.name / "kinematics.parquet", columns=["window", "gyro_y_sd"])
            active = kin.set_index("window")["gyro_y_sd"].reindex(w["window"]).to_numpy() > ACTIVE_DPS
            self.__dict__["window_features"] = relative(x, active, w["recording"].to_numpy()).to_numpy()


def turned_agreement(job: tuple[str, str, str, float], root: Path, vocs: dict) -> dict:
    """ARI between the motifs of one mouse before and after turning the sensor."""
    from sklearn.metrics import adjusted_rand_score

    kind, mouse, axis, degrees = job
    m = pickle.loads(Path(vocs[kind]["model_path"]).read_bytes())
    kin = np.asarray(vocs[kind]["kin_map"])
    fit = root / RUNS[kind][0] / mouse
    a, b = (kin[m.window_labels(Turned(fit, root, "xyz".index(axis), g, kind)) - 1] for g in (0.0, degrees))
    return {"dict": kind, "mouse": mouse, "axis": axis, "ari": adjusted_rand_score(a, b),
            "same": float((a == b).mean())}


def posture_pairs(d: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Each climb with a raised head in place: level ground, moving, < 10 px of travel, same recording, head tilt
    closest to the climb's (within 5 deg), each used once. So posture alone can't tell the two apart."""
    rows = []
    for _, r in d.groupby("recording"):
        h = r[(r["cls"] == "level") & r["active"] & (r["net"] < STILL_PX)].sort_values("tilt")
        tilt, free = h["tilt"].to_numpy(), np.ones(len(h), bool)
        for i, e in r[r["cls"] == "up"].sample(frac=1, random_state=seed).iterrows():
            gap = np.where(free, np.abs(tilt - e["tilt"]), np.inf)
            if len(gap) and gap.min() <= POSTURE_DEG:
                j = int(gap.argmin())
                free[j] = False
                rows += [(i, 1), (h.index[j], 0)]
    return d.loc[[i for i, _ in rows]].assign(y=[y for _, y in rows])


def climb_table(mouse: str, root: Path, labels: dict[str, Path]) -> pd.DataFrame:
    """Pairs of one mouse with both dictionaries' motifs +-0.9 s."""
    d = classify(pd.read_parquet(root / "climb" / "win" / f"{mouse}.parquet").reset_index(drop=True))
    d = d.drop(columns=[c for c in ("kin", "vocab") if c in d])
    f = pd.read_parquet(root / "r1" / mouse / "features.parquet", columns=["window", "tilt"])
    d = d.merge(f, on="window", validate="1:1")
    d["active"] = d["gyro_y_sd"] > ACTIVE_DPS
    for k, p in labels.items():
        lab = pd.read_parquet(p / "labels" / f"{mouse}.parquet", columns=["window", "kin", "vocab"])
        d = d.merge(lab.rename(columns={"kin": f"{k}_kin", "vocab": f"{k}_vocab"}), on="window", validate="1:1")
    g = d.groupby("part_id")
    cols = [f"{k}_{lv}" for k in labels for lv in ("kin", "vocab")]
    d = pd.concat([d, *[g[cols].shift(-k).add_suffix(f"@{k}") for k in LAGS]], axis=1)
    return posture_pairs(d[d[f"{cols[0]}@-3"].notna() & d[f"{cols[0]}@3"].notna()]).assign(mouse=mouse)


def leave_one_out(x: pd.DataFrame, cols: list[str]) -> pd.Series:
    """AUC per mouse of a logistic model on the motifs, trained on the other mice."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder

    out = {}
    for m in sorted(x["mouse"].unique()):
        t = x["mouse"] == m
        model = make_pipeline(OneHotEncoder(handle_unknown="ignore", min_frequency=20),
                              LogisticRegression(C=0.1, max_iter=300)).fit(x.loc[~t, cols], x.loc[~t, "y"])
        out[m] = roc_auc_score(x.loc[t, "y"], model.predict_proba(x.loc[t, cols])[:, 1])
    return pd.Series(out)


def stability(root: Path, kind: str) -> dict:
    fit, run = RUNS[kind]
    s = json.loads((root / fit / "resolution" / run / "frac1_block150" / "level_stability.json").read_text())
    k = s["graphs"]["kinematic"]
    return {"n_star": k["n_star"], **k["curve"][str(k["n_star"])]}


def decide(old: dict, new: dict, tilt: dict, climb: dict) -> dict[str, bool]:
    """Amendment 5: all three must hold."""
    return {"stable": new["mean"] >= old["mean"] - old["se"],
            "tilt": tilt["mean"] > 0 and tilt["p"] < 0.05,
            "climb": climb["mean"] > 0 and climb["p"] < 0.05}


def evaluate(root: Path, out: Path, jobs: int) -> None:
    mice = sorted(p.stem for p in (root / "climb" / "win").glob("*.parquet"))
    vocs = {k: load_vocabulary(root / fit, run) for k, (fit, run) in RUNS.items()}
    labels = {"old": root / "composition" / "r1", "new": out.parent / "labels_r1"}
    todo = [(k, m, a, TILT_DEG) for k in RUNS for m in mice for a in "yxz"]
    with ProcessPoolExecutor(jobs) as ex:
        list(ex.map(label_animal, [str(root / "r1" / m) for m in mice], [vocs["new"]] * len(mice),
                    [str(labels["new"])] * len(mice)))
        turned = pd.DataFrame(ex.map(partial(turned_agreement, root=root, vocs=vocs), todo))
        x = pd.concat(ex.map(partial(climb_table, root=root, labels=labels), mice), ignore_index=True)
        names = [f"{k}_{lv}" for k in RUNS for lv in ("kin", "vocab")]
        cols = [[f"{n}@{k}" for k in LAGS] for n in names]
        auc = pd.DataFrame(dict(zip(names, ex.map(partial(leave_one_out, x), cols), strict=True)))
    ari = turned.pivot(index="mouse", columns=["axis", "dict"], values="ari")
    st = {k: stability(root, k) for k in RUNS}
    tilt, climb = summary(ari["y"]["new"] - ari["y"]["old"]), summary(auc["new_kin"] - auc["old_kin"])
    ok = decide(st["old"], st["new"], tilt, climb)
    res = {"stability": st, "tilt": tilt,
           "tilt_ari": {f"{a}_{k}": float(ari[a][k].mean()) for a in "yxz" for k in RUNS},
           "climb_auc": auc.mean().to_dict(), "climb": climb,
           "climb_vocab": summary(auc["new_vocab"] - auc["old_vocab"]),
           "pairs_per_mouse": (x.groupby("mouse").size() // 2).to_dict(), "criteria": ok, "adopt": all(ok.values()),
           "motifs": {k: v["n_used"]["kinematic"] for k, v in vocs.items()}, "V": {k: v["V"] for k, v in vocs.items()}}
    out.write_text(json.dumps(res, indent=1))
    turned.to_csv(out.with_name("turned.csv"), index=False)
    auc.to_csv(out.with_name("climb_auc.csv"), index_label="mouse")
    print(json.dumps(res, indent=1))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=["prepare", "evaluate"])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, help="evaluate: result json")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args(argv)
    if a.step == "evaluate":
        a.out.parent.mkdir(parents=True, exist_ok=True)
        evaluate(a.root, a.out, a.jobs)
        return
    mice = sorted(p.stem for p in (a.root / "disamb" / "r1").glob("*.parquet"))
    with ProcessPoolExecutor(a.jobs) as ex:
        for m, n in ex.map(partial(prepare_mouse, root=a.root), mice):
            print(m, n)


if __name__ == "__main__":
    main()
