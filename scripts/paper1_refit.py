"""Paper 1: dictionary on features that don't depend on how the sensor sits (SPEC "Paper 1 protocol" amendment 5).
Round 1 only.

    python scripts/paper1_refit.py prepare  --root /work/ac-out/paper1                # before the fit
    python scripts/paper1_refit.py turn     --root /work/ac-out/paper1                # inputs of criterion 2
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


def turn_part(job: tuple[str, str], root: Path) -> dict[str, pd.DataFrame]:
    """One part with its signal turned by ``TILT_DEG`` about each axis ("0" = not turned, to check the code): the old
    histograms of the fitting windows, and the new features of every window (their reference is the whole session)."""
    from paper1_imu_features import imu_features
    from scipy.spatial.transform import Rotation

    from accelcluster.features import ProcessingOptions, features, window_histograms

    mouse, part_id = job
    ds = Dataset(root / "r1" / mouse)
    w = ds.windows[ds.windows["part_id"] == part_id]
    used = pd.read_parquet(root / "fit" / mouse / "windows.parquet", columns=["window"])["window"]
    fit = w["window"].isin(used).to_numpy()
    t, raw = next(p for p in ds.parts if p.part_id == part_id).motion()
    start, out = np.searchsorted(t, w["t_start"].to_numpy()), {}
    for axis in ("0", "x", "y", "z"):
        turn = np.zeros(3) if axis == "0" else np.radians(TILT_DEG) * np.eye(3)["xyz".index(axis)]
        rot = Rotation.from_rotvec(turn).as_matrix()
        if fit.any():
            h = window_histograms(features(raw, ProcessingOptions(), rotation=rot), start[fit])
            out[f"old_{axis}"] = pd.DataFrame(h, index=w["window"][fit]).rename(columns=str)
        x = imu_features(np.column_stack([raw[:, :3] @ rot.T, raw[:, 3:6] @ rot.T]), start)
        out[f"new_{axis}"] = x.set_axis(w["window"]).assign(recording=w["recording"].to_numpy())
    return out


def turn(root: Path, jobs: int) -> None:
    """Writes ``rel/turned/<mouse>_<old|new>_<axis>.parquet``, rows = the fitting windows."""
    todo, out = [], root / "rel" / "turned"
    out.mkdir(parents=True, exist_ok=True)
    for mouse in sorted(p.stem for p in (root / "disamb" / "r1").glob("*.parquet")):
        done = pd.read_parquet(root / "disamb" / "r1" / f"{mouse}.parquet", columns=["window"])["window"]
        w = pd.read_parquet(root / "r1" / mouse / "windows.parquet", columns=["window", "part_id"])
        todo += [(mouse, p) for p in w.loc[w["window"].isin(done), "part_id"].unique()]
    with ProcessPoolExecutor(jobs) as ex:
        parts = list(ex.map(partial(turn_part, root=root), todo))
    for mouse in sorted({m for m, _ in todo}):
        used = pd.read_parquet(root / "fit" / mouse / "windows.parquet", columns=["window"])["window"]
        gyro = pd.read_parquet(root / "r1" / mouse / "kinematics.parquet", columns=["window", "gyro_y_sd"])
        for name in (f"{k}_{a}" for k in RUNS for a in "0xyz"):
            x = pd.concat([p[name] for (m, _), p in zip(todo, parts, strict=True) if m == mouse and name in p])
            if name.startswith("new"):
                active = gyro.set_index("window")["gyro_y_sd"].loc[x.index].to_numpy() > ACTIVE_DPS
                x = relative(x.drop(columns="recording"), active, x["recording"].to_numpy())
            x.loc[used].to_parquet(out / f"{mouse}_{name}.parquet")
        print(mouse, flush=True)


class Turned(Dataset):
    """One mouse's fitting windows with the inputs of ``turn``."""

    def __init__(self, root: Path, mouse: str, kind: str, axis: str):
        from accelcluster.distance import cdf_transform

        super().__init__(root / RUNS[kind][0] / mouse)
        x = pd.read_parquet(root / "rel" / "turned" / f"{mouse}_{kind}_{axis}.parquet")
        if not np.array_equal(x.index.to_numpy(), self.windows["window"].to_numpy()):
            raise ValueError(f"{mouse}: turned windows don't match the fitting windows")
        if kind == "old":
            self.__dict__["window_cdf"] = cdf_transform(x.to_numpy(), self.bin_counts)
        else:
            self.__dict__["window_features"] = x.to_numpy()


def turned_agreement(job: tuple[str, str], root: Path, vocs: dict) -> list[dict]:
    """ARI between the motifs of one mouse before and after turning the sensor."""
    from sklearn.metrics import adjusted_rand_score
    from threadpoolctl import threadpool_limits

    kind, mouse = job
    m = pickle.loads(Path(vocs[kind]["model_path"]).read_bytes())
    kin = np.asarray(vocs[kind]["kin_map"])
    with threadpool_limits(1):
        lab = {a: kin[m.window_labels(Turned(root, mouse, kind, a)) - 1] for a in "0xyz"}
    return [{"dict": kind, "mouse": mouse, "axis": a, "ari": adjusted_rand_score(lab["0"], lab[a]),
             "same": float((lab["0"] == lab[a]).mean())} for a in "xyz"]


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
    """Amendment 5: all must hold (``detail`` belongs to the first criterion)."""
    return {"stable": new["mean"] >= old["mean"] - old["se"], "detail": 2 * new["n_star"] >= old["n_star"],
            "tilt": tilt["mean"] > 0 and tilt["p"] < 0.05,
            "climb": climb["mean"] > 0 and climb["p"] < 0.05}


def evaluate(root: Path, out: Path, jobs: int) -> None:
    mice = sorted(p.stem for p in (root / "climb" / "win").glob("*.parquet"))
    vocs = {k: load_vocabulary(root / fit, run) for k, (fit, run) in RUNS.items()}
    labels = {"old": root / "composition" / "r1", "new": out.parent / "labels_r1"}
    todo = [(k, m) for k in RUNS for m in mice]
    with ProcessPoolExecutor(jobs) as ex:
        list(ex.map(label_animal, [str(root / "r1" / m) for m in mice], [vocs["new"]] * len(mice),
                    [str(labels["new"])] * len(mice)))
        rows = ex.map(partial(turned_agreement, root=root, vocs=vocs), todo)
        turned = pd.DataFrame([r for part in rows for r in part])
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
    ap.add_argument("step", choices=["prepare", "turn", "evaluate"])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, help="evaluate: result json")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args(argv)
    if a.step == "evaluate":
        a.out.parent.mkdir(parents=True, exist_ok=True)
        evaluate(a.root, a.out, a.jobs)
        return
    if a.step == "turn":
        turn(a.root, a.jobs)
        return
    mice = sorted(p.stem for p in (a.root / "disamb" / "r1").glob("*.parquet"))
    with ProcessPoolExecutor(a.jobs) as ex:
        for m, n in ex.map(partial(prepare_mouse, root=a.root), mice):
            print(m, n)


if __name__ == "__main__":
    main()
