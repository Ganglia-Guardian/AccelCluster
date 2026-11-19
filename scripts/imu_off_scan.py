"""Find sessions where the IMU was not moving with the animal: prolonged motionless stretches, and the board orientation
during them. Genotype-blind; reads decoded motion only (LABNOTES "MitoPark: IMU off the animal").

    python scripts/imu_off_scan.py --cohort mp1=/work/ac-out/mp1/legacy --cohort mp2=/work/ac-out/mp2/legacy \
        --sessions /work/ac-out/mitopark/sessions.csv --out /work/reports/imu-off-2026-11-19/scan.csv --jobs 6

Per second of recording: still = gyro-y SD < 1 °/s and acceleration RMS deviation (all axes) < 0.01 g; gravity
direction ĝ = mean acceleration / its norm (device axes, as recorded). A *still run* is a stretch of consecutive still
seconds. For each run ≥ ``--min-run`` s the table keeps its length, ĝ, magnetometer range (counts) and whether ĝ is
outside the head-mounted range (``flat``: |ĝ_z| > 0.9, i.e. the board's z axis vertical; a head-mounted wireless board
has gravity mostly on x, median pitch -ĝ_x 0.88). Per session: longest run, longest flat run, seconds in flat runs
(whole session and minutes 0-30), and the time of the first flat run.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ACC_LSB_G = 8192.0  # ±4 g, 16 bit
GYR_LSB_DPS = 32.768  # ±1000 °/s, 16 bit
FLAT_GZ = 0.9


def per_second(motion: pd.DataFrame) -> pd.DataFrame:
    t = motion["t"].to_numpy()
    sec = np.floor(t - t[0]).astype(np.int64)
    acc = motion[["acc_x", "acc_y", "acc_z"]].to_numpy() / ACC_LSB_G
    df = pd.DataFrame({"sec": sec, "ax": acc[:, 0], "ay": acc[:, 1], "az": acc[:, 2],
                       "gy": motion["gyr_y"].to_numpy() / GYR_LSB_DPS,
                       "mx": motion["mag_x"].to_numpy(), "my": motion["mag_y"].to_numpy(),
                       "mz": motion["mag_z"].to_numpy()})
    g = df.groupby("sec")
    b = g[["ax", "ay", "az", "mx", "my", "mz"]].mean()
    sd = g[["ax", "ay", "az", "gy"]].std()
    b["still"] = (sd["gy"] < 1.0) & (np.sqrt((sd[["ax", "ay", "az"]] ** 2).sum(axis=1)) < 0.01)
    n = np.sqrt(b["ax"] ** 2 + b["ay"] ** 2 + b["az"] ** 2)
    for c in ("x", "y", "z"):
        b[f"g{c}"] = b[f"a{c}"] / n
    return b.reset_index()


def runs(b: pd.DataFrame, min_run: int) -> list[dict]:
    s = b["still"].to_numpy().astype(int)
    edges = np.flatnonzero(np.diff(np.r_[0, s, 0]))
    out = []
    for i0, i1 in zip(edges[0::2], edges[1::2], strict=True):
        if i1 - i0 < min_run:
            continue
        r = b.iloc[i0:i1]
        gz = float(r["gz"].median())
        out.append({"tis_start": float(r["tis"].iloc[0]), "seconds": int(i1 - i0),
                    "g_x": round(float(r["gx"].median()), 3), "g_y": round(float(r["gy"].median()), 3),
                    "g_z": round(gz, 3), "flat": bool(abs(gz) > FLAT_GZ),
                    "mag_range": float((r[["mx", "my", "mz"]].max() - r[["mx", "my", "mz"]].min()).max())})
    return out


def scan_animal(mdir: str, recordings: list[str], min_run: int) -> list[dict]:
    mdir_p = Path(mdir)
    dec = json.loads((mdir_p / "decode.manifest.json").read_text())
    rows = []
    for rec in recordings:
        parts = [p for p in dec["parts"] if p["recording"] == rec]
        if not parts:
            continue
        s0 = min(pd.Timestamp(p["start"]) for p in parts)
        allr, secs, prim_s, flat_s, flat_prim = [], 0, 0, 0, 0
        for p in parts:
            b = per_second(pd.read_parquet(mdir_p / "decoded" / p["part_id"] / "motion.parquet"))
            b["tis"] = (pd.Timestamp(p["start"]) - s0).total_seconds() + b["sec"]
            secs += len(b)
            prim_s += int((b["tis"] < 1800).sum())
            rr = runs(b, min_run)
            for r in rr:
                r["part_id"] = p["part_id"]
                if r["flat"]:
                    flat_s += r["seconds"]
                    flat_prim += int(max(0.0, min(r["tis_start"] + r["seconds"], 1800) - r["tis_start"]))
            allr += rr
        flat = [r for r in allr if r["flat"]]
        rows.append({"mouse": mdir_p.name, "recording": rec, "seconds": secs,
                     "n_still_runs": len(allr), "longest_still_run_s": max((r["seconds"] for r in allr), default=0),
                     "n_flat_runs": len(flat), "longest_flat_run_s": max((r["seconds"] for r in flat), default=0),
                     "flat_s": flat_s, "flat_share": round(flat_s / max(secs, 1), 4),
                     "flat_share_0_30": round(flat_prim / max(prim_s, 1), 4),
                     "first_flat_min": round(min(r["tis_start"] for r in flat) / 60, 1) if flat else np.nan,
                     "runs": json.dumps(allr)})
    return rows


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cohort", action="append", required=True, help="name=dir of per-animal outputs")
    ap.add_argument("--sessions", type=Path, required=True, help="mitopark_sets.py sessions.csv (all sessions used)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-run", type=int, default=60, help="shortest still run kept (s)")
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args(argv)
    s = pd.read_csv(a.sessions, keep_default_na=False)
    roots = [Path(v) for v in (c.split("=", 1)[1] for c in a.cohort)]
    jobs = []
    for root in roots:
        for mdir in sorted(p for p in root.iterdir() if (p / "decode.manifest.json").exists()):
            recs = s.loc[s["mouse"] == mdir.name, "recording"].tolist()
            if recs:
                jobs.append((str(mdir), recs))
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        res = list(ex.map(scan_animal, [j[0] for j in jobs], [j[1] for j in jobs], [a.min_run] * len(jobs)))
    df = pd.DataFrame([r for rr in res for r in rr])
    df = df.merge(s[["mouse", "recording", "week", "arena", "included", "reason"]], on=["mouse", "recording"])
    df = df.sort_values("flat_s", ascending=False)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    inc = df[df["included"].astype(str) == "True"]
    n_still, n_flat = int((df["n_still_runs"] > 0).sum()), int((df["n_flat_runs"] > 0).sum())
    print(f"{len(df)} sessions scanned ({len(inc)} included); still runs >= {a.min_run} s in {n_still}; "
          f"flat runs (|g_z| > {FLAT_GZ}) in {n_flat}")
    cols = ["mouse", "recording", "week", "arena", "included", "seconds", "longest_still_run_s", "n_flat_runs",
            "longest_flat_run_s", "flat_share", "flat_share_0_30", "first_flat_min"]
    print(df[df["n_flat_runs"] > 0][cols].to_string(index=False))
    print("longest still runs that are not flat:")
    nf = df[df["n_flat_runs"] == 0].sort_values("longest_still_run_s", ascending=False)
    print(nf[cols[:7]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
