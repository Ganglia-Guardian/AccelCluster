"""Pipeline stages. Each reads/writes under one output directory and records a manifest."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import harp
from .discover import Part, discover

QC_REGISTERS = {43: "temperature", 44: "tx_retries", 45: "battery", 55: "rx_quality"}


def _write_manifest(out: Path, stage: str, info: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{stage}.manifest.json").write_text(json.dumps(info, indent=1, default=str))


def run_decode(data_root: Path, out: Path, *, force: bool = False) -> list[Part]:
    """Stage 2: Harp .bin -> Parquet per part (motion, camera pulses, DI, QC)."""
    parts = discover(data_root)
    t0 = time.perf_counter()
    info = {"data_root": str(data_root), "parts": []}
    for part in parts:
        dst = out / "decoded" / part.part_id
        if (dst / "motion.parquet").exists() and not force:
            info["parts"].append({**part.to_json(), "skipped": True})
            continue
        dst.mkdir(parents=True, exist_ok=True)
        regs = harp.decode_file(part.harp_bin)
        motion = regs[(harp.EVENT, harp.REG_MOTION)]
        mdf = pd.DataFrame(motion.values, columns=list(harp.MOTION_COLUMNS))
        mdf.insert(0, "t", motion.timestamp)
        mdf.to_parquet(dst / "motion.parquet", index=False)
        cam = regs.get((harp.EVENT, harp.REG_CAM1))
        pd.DataFrame({"t": cam.timestamp if cam else np.array([])}).to_parquet(
            dst / "cam_pulses.parquet", index=False
        )
        qc = {
            name: pd.DataFrame({"t": regs[(harp.EVENT, a)].timestamp, name: regs[(harp.EVENT, a)].values[:, 0]})
            for a, name in QC_REGISTERS.items()
            if (harp.EVENT, a) in regs
        }
        for name, df in qc.items():
            df.to_parquet(dst / f"qc_{name}.parquet", index=False)
        info["parts"].append(
            {
                **part.to_json(),
                "n_motion": len(mdf),
                "n_cam_pulses": 0 if cam is None else len(cam.timestamp),
                "registers": {f"{k[0]}:{k[1]}": len(v.timestamp) for k, v in regs.items()},
            }
        )
    info["seconds"] = round(time.perf_counter() - t0, 2)
    _write_manifest(out, "decode", info)
    return parts
