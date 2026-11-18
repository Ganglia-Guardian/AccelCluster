"""Mounting rotations per animal (or per part): the minimal rotation taking each unit's mean gravity onto a common
reference direction (LABNOTES 4i). Output for ``ac-windows --rotation-map``.

    python scripts/mounting_rotations.py --outs /work/ac-out/wt1/legacy/* --level animal --write rot_animal.json

Each ``--outs`` directory is one animal (``ac-decode`` output). Mean gravity of a part = mean acceleration over its
cleaned samples (body acceleration averages out over hours); of an animal = the sample-weighted mean of its parts.
Reference = the normalised mean of the units' gravity directions (or ``--reference x y z``). Prints each unit's angle
to the reference.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from accelcluster import features, harp


def rotation_onto(v: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Minimal rotation R (Rodrigues) with R @ v = u for unit vectors v, u."""
    v, u = v / np.linalg.norm(v), u / np.linalg.norm(u)
    k = np.cross(v, u)
    s, c = np.linalg.norm(k), float(v @ u)
    if s < 1e-12:
        if c > 0:
            return np.eye(3)
        raise ValueError("opposite vectors: rotation axis undefined")
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]) / s
    theta = np.arctan2(s, c)
    return np.eye(3) + np.sin(theta) * kx + (1 - np.cos(theta)) * kx @ kx


def part_gravity(decoded: Path) -> tuple[np.ndarray, int]:
    m = pd.read_parquet(decoded / "motion.parquet")
    cm = features.clean_motion(m["t"].to_numpy(), m[list(harp.MOTION_COLUMNS)].to_numpy(np.int64))
    acc = cm.raw[:, 0:3] * (features.ProcessingOptions().acc_range_g / 32768.0)
    return acc.mean(0), len(acc)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--outs", type=Path, nargs="+", required=True, help="one ac-decode output dir per animal")
    ap.add_argument("--level", choices=["animal", "part"], default="animal")
    ap.add_argument("--reference", type=float, nargs=3, help="target gravity direction (default: mean of the units)")
    ap.add_argument("--write", type=Path, required=True)
    a = ap.parse_args(argv)
    units: dict[str, tuple[np.ndarray, list[str]]] = {}
    for out in sorted(a.outs):
        dec = json.loads((out / "decode.manifest.json").read_text())
        g_sum, n_sum, pids = np.zeros(3), 0, []
        for p in dec["parts"]:
            g, n = part_gravity(out / "decoded" / p["part_id"])
            if a.level == "part":
                units[p["part_id"]] = (g / np.linalg.norm(g), [p["part_id"]])
            g_sum, n_sum = g_sum + g * n, n_sum + n
            pids.append(p["part_id"])
        if a.level == "animal":
            g = g_sum / n_sum
            units[out.name] = (g / np.linalg.norm(g), pids)
    ref = np.asarray(a.reference, float) if a.reference else np.mean([g for g, _ in units.values()], axis=0)
    ref /= np.linalg.norm(ref)
    rot_map, angles = {}, {}
    for name, (g, pids) in units.items():
        r = rotation_onto(g, ref)
        angles[name] = float(np.degrees(np.arccos(np.clip(g @ ref, -1, 1))))
        for pid in pids:
            rot_map[pid] = r.round(12).tolist()
    a.write.write_text(json.dumps(rot_map))
    print(f"reference gravity direction {np.round(ref, 3)}; {len(units)} {a.level} units, {len(rot_map)} parts")
    print(f"angle to reference: median {np.median(list(angles.values())):.1f} deg, max {max(angles.values()):.1f} deg")
    for name, deg in sorted(angles.items(), key=lambda x: -x[1])[:8]:
        print(f"  {name}: {deg:.1f} deg")


if __name__ == "__main__":
    main()
