"""V1: compare accelcluster.harp against a LabVIEW csv_converter CSV, row by row.

    uv run scripts/validate_decoder.py <Harp-Motion*.bin> <Harp-Motion*.csv>

Exits non-zero on any mismatch. Prints a JSON summary.
"""

from __future__ import annotations

import csv
import json
import sys
import time

import numpy as np

from accelcluster.harp import decode_file


def load_csv(path: str):
    cmds, regs, ts, vals = [], [], [], []
    with open(path, newline="") as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            cmds.append(int(row[0]))
            regs.append(int(row[1]))
            ts.append(float(row[2]))
            vals.append([int(v) for v in row[3:] if v != ""])
    return np.array(cmds), np.array(regs), np.array(ts), vals


def main(bin_path: str, csv_path: str) -> int:
    t0 = time.perf_counter()
    dec = decode_file(bin_path)
    t_decode = time.perf_counter() - t0

    cmds, regs, ts, vals = load_csv(csv_path)
    keys = sorted({(int(c), int(r)) for c, r in zip(cmds, regs, strict=True)})
    summary: dict = {"decode_seconds": round(t_decode, 2), "registers": {}}
    ok = True
    for key in keys:
        m = (cmds == key[0]) & (regs == key[1])
        rd = dec.get(key)
        n_csv = int(m.sum())
        n_bin = 0 if rd is None else len(rd.timestamp)
        entry = {"csv_rows": n_csv, "bin_msgs": n_bin}
        if rd is not None and n_csv == n_bin:
            csv_ts = ts[m]
            entry["max_abs_ts_diff"] = float(np.max(np.abs(csv_ts - rd.timestamp)))
            # LabVIEW writes timestamps rounded to 0.1 ms; Harp resolution is 32 us.
            entry["ts_equal_after_round_1e-4"] = bool(np.all(np.abs(np.round(rd.timestamp, 4) - csv_ts) < 1e-9))
            csv_vals = np.array([vals[i] for i in np.flatnonzero(m)])
            bin_vals = rd.values.astype(np.int64)
            entry["values_equal"] = bool(csv_vals.shape == bin_vals.shape and np.array_equal(csv_vals, bin_vals))
            entry_ok = entry["values_equal"] and entry["ts_equal_after_round_1e-4"]
        else:
            entry_ok = False
        entry["ok"] = entry_ok
        ok &= entry_ok
        summary["registers"][f"{key[0]}:{key[1]}"] = entry
    extra = sorted(set(dec) - set(keys))
    summary["only_in_bin"] = {f"{k[0]}:{k[1]}": len(dec[k].timestamp) for k in extra}
    summary["ok"] = ok
    print(json.dumps(summary, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
