"""Per-window kinematics from the cleaned IMU in a gravity-aligned frame, independent of any clustering model.

    ac-kinematics --out <dataset or cohort dir>   # writes <animal dir>/kinematics.parquet

Same median filter and gravity split as the features. ĝ = GA/‖GA‖, BA = dynamic acceleration, a_v = BA·ĝ (vertical),
a_h = the rest. Columns: window, part_id, pitch (−ĝ_x, uprightness), g_y, g_z (rest of ĝ, device
axes), av2 = mean a_v², ah2 = mean ‖a_h‖² (g²), gyro_{x,y,z}_sd.
Vertical share of a window or a group of windows = av2 / (av2 + ah2); 1/3 for isotropic motion.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import CohortDataset, Dataset, open_dataset
from .features import WIN, ProcessingOptions, _highpass, _medfilt


def window_kinematics(ds: Dataset) -> pd.DataFrame:
    opt = ProcessingOptions()
    rows = []
    for part in ds.parts:
        w = ds.windows[ds.windows["part_id"] == part.part_id]
        if w.empty:  # every window dropped (data loss, board off)
            continue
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
        i0 = np.searchsorted(t, w["t_start"].to_numpy())  # this dataset's windows (hold-out sets have gaps)
        if (np.abs(t[np.minimum(i0, len(t) - 1)] - w["t_start"].to_numpy()) > 1e-6).any():
            raise ValueError(f"{part.part_id}: window starts not found in the cleaned samples")
        idx = i0[:, None] + np.arange(WIN)
        rows.append(pd.DataFrame({
            "window": w["window"].to_numpy(), "part_id": part.part_id,
            "pitch": (-g[:, 0])[idx].mean(1),
            "g_y": g[:, 1][idx].mean(1), "g_z": g[:, 2][idx].mean(1),
            "av2": (av ** 2)[idx].mean(1), "ah2": ah2[idx].mean(1),
            **{f"gyro_{ax}_sd": gm[:, i][idx].std(1) for i, ax in enumerate("xyz")},
        }))
    k = pd.concat(rows, ignore_index=True)
    # rows in ds.windows order (window numbers repeat across the animals of a cohort; part ids don't)
    k = ds.windows[["part_id", "window"]].merge(k, on=["part_id", "window"], how="left", validate="1:1")
    if k["pitch"].isna().any():
        raise ValueError(f"{int(k['pitch'].isna().sum())} windows without kinematics")
    return k[["window", *k.columns.drop(["window"])]]


def write_kinematics(out: str) -> str:
    dst = Path(out) / "kinematics.parquet"
    window_kinematics(Dataset(Path(out))).to_parquet(dst, index=False)
    return str(dst)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Per-window gravity-aligned kinematics (model-free)")
    p.add_argument("--out", type=Path, required=True, help="dataset dir, or a dir of per-animal outputs")
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args(argv)
    ds = open_dataset(a.out)
    outs = [str(d.out) for d in (ds.members if isinstance(ds, CohortDataset) else [ds])]
    with ProcessPoolExecutor(max_workers=min(a.jobs, len(outs))) as ex:
        for f in ex.map(write_kinematics, outs):
            print(f)
