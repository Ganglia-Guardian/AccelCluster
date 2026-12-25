"""Run methods through the common interface and evaluate them; one configuration per process.

    ac-cluster --out <dir> --config '{"method": "ap_exact", "pref_scale": 1, "tag": "ap_exact_p1"}'
    ac-bench   --out <dir> --grid baseline [--reference ap_exact_p1]   # appends rows to <dir>/bench/results.jsonl

A run writes <out>/clusters/<tag>/: frame_labels.parquet, model.pkl, metrics.json.
"""

from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import open_dataset
from .evaluate import agreement, evaluate, grid, paired_bootstrap, sensitivity
from .methods import make_method

GRIDS: dict[str, list[dict]] = {
    # granularity sweep of the baseline; preference = min similarity × pref_scale (1 = MATLAB rule)
    "baseline": [
        {"method": "ap_exact", "pref_scale": 1.0, "tag": "ap_exact_p1"},
        *({"method": "ap_exact", "pref_scale": s, "tag": f"ap_exact_p{s:g}"} for s in (0.25, 0.5, 2.0, 4.0)),
        {"method": "ap_exact", "pref_scale": 1.0, "seed": 1, "tag": "ap_exact_p1_seed1"},
        {"method": "ap_exact", "pref_scale": 1.0, "matlab_lower_triangle": True, "tag": "ap_exact_lowertri"},
        {"method": "ap_clara", "n_sample": 2000, "preference": "scaled", "tag": "ap_clara_scaled_2000"},
    ],
    # candidate 2: sticky HMM on window features; sweep states (granularity) and stickiness
    "hmm": [
        *({"method": "hmm_windows", "n_states": k, "kappa": 100.0, "tag": f"hmm_k{k}"} for k in (12, 24, 36)),
        {"method": "hmm_windows", "n_states": 24, "kappa": 0.0, "tag": "hmm_k24_kappa0"},
        {"method": "hmm_windows", "n_states": 24, "kappa": 1000.0, "tag": "hmm_k24_kappa1000"},
        {"method": "hmm_windows", "n_states": 24, "kappa": 100.0, "seed": 1, "tag": "hmm_k24_seed1"},
    ],
    # EM restarts (keep best log-likelihood) and a higher iteration cap: does seed reproducibility improve?
    "hmm_restarts": [
        *({"method": "hmm_windows", "n_states": 24, "kappa": 100.0, "n_init": 8, "n_iter": 500, "seed": s,
           "tag": f"hmm_k24_init8_seed{s}"} for s in (0, 1, 2)),
    ],
    # ranking set (dev30, ~42k windows): exact AP does not fit in memory, so sampled AP is the baseline
    "dev": [
        *({"method": "ap_clara", "n_sample": 2000, "preference": "scaled", "seed": s,
           "tag": f"ap_clara_scaled_2000_seed{s}"} for s in (0, 1)),
        {"method": "ap_clara", "n_sample": 5000, "preference": "scaled", "tag": "ap_clara_scaled_5000"},
        *({"method": "hmm_windows", "n_states": k, "kappa": 100.0, "n_init": 4, "n_iter": 500,
           "tag": f"hmm_k{k}_init4"} for k in (12, 24, 36)),
        {"method": "hmm_windows", "n_states": 24, "kappa": 0.0, "n_init": 4, "n_iter": 500,
         "tag": "hmm_k24_kappa0_init4"},
        {"method": "hmm_windows", "n_states": 24, "kappa": 100.0, "n_init": 4, "n_iter": 500, "seed": 1,
         "tag": "hmm_k24_init4_seed1"},
    ],
    # candidate 1 (DEV-003's next step): sparse AP on the k-nearest-neighbour graph; k sweep up to the complete
    # graph (= exact AP) on mini5, reference ap_exact_p1; levels 2 = exact AP on the level-1 exemplars
    "knn_mini": [
        *({"method": "ap_knn", "k": k, "n_jobs": 6, "tag": f"ap_knn_k{k}"} for k in (10, 30, 100, 300, 1000, 6960)),
        {"method": "ap_knn", "k": 100, "n_jobs": 6, "seed": 1, "tag": "ap_knn_k100_seed1"},
        *({"method": "ap_knn", "k": k, "levels": 2, "n_jobs": 6, "tag": f"ap_knn_k{k}_l2"} for k in (30, 100)),
    ],
    "knn_dev": [
        *({"method": "ap_knn", "k": k, "n_jobs": 6, "tag": f"ap_knn_k{k}"} for k in (30, 100, 300, 1000)),
        {"method": "ap_knn", "k": 100, "n_jobs": 6, "seed": 1, "tag": "ap_knn_k100_seed1"},
        *({"method": "ap_knn", "k": k, "levels": 2, "n_jobs": 6, "tag": f"ap_knn_k{k}_l2"} for k in (100, 300)),
    ],
    "knn_full": [
        *({"method": "ap_knn", "k": k, "n_jobs": 6, "tag": f"ap_knn_k{k}"} for k in (100, 300)),
        *({"method": "ap_knn", "k": k, "levels": 2, "n_jobs": 6, "tag": f"ap_knn_k{k}_l2"} for k in (100, 300)),
    ],
    # full data (all of mouse 021125_20, ~19 h): measures scale-up time/memory and whether more data sharpens HMM
    "full": [
        {"method": "ap_clara", "n_sample": 2000, "preference": "scaled", "tag": "ap_clara_scaled_2000"},
        *({"method": "hmm_windows", "n_states": 24, "kappa": 100.0, "n_init": 4, "n_iter": 500, "seed": s,
           "tag": f"hmm_k24_init4_seed{s}"} for s in (0, 1)),
    ],
}


def _git_rev() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).parent).stdout.strip()
    except OSError:
        return "unknown"


def _peak_rss_mb() -> float:
    """Peak resident memory of this process in MB (Linux ru_maxrss is KB, macOS bytes, Windows peak working set)."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class _MemCounters(ctypes.Structure):  # PROCESS_MEMORY_COUNTERS
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        *((n, ctypes.c_size_t) for n in (
                            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                            "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage",
                            "PeakPagefileUsage"))]

        k32 = ctypes.WinDLL("kernel32")
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_MemCounters), wintypes.DWORD]
        mc = _MemCounters()
        mc.cb = ctypes.sizeof(mc)
        k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(mc), mc.cb)
        return mc.PeakWorkingSetSize / 2**20
    import resource

    maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return maxrss / 2**20 if sys.platform == "darwin" else maxrss / 1024


def save_frames(path: Path, frames: dict[str, np.ndarray]) -> None:
    pd.concat([pd.DataFrame({"part_id": k, "frame": np.arange(len(v)), "label": v}) for k, v in frames.items()],
              ignore_index=True).to_parquet(path, index=False)


def load_frames(path: Path) -> dict[str, np.ndarray]:
    df = pd.read_parquet(path)
    return {str(k): g.sort_values("frame")["label"].to_numpy() for k, g in df.groupby("part_id")}


def run(out: Path, cfg: dict, reference: str | None = None) -> dict:
    ds = open_dataset(out)
    seed = cfg.get("seed", 0)
    m = make_method(cfg)
    t0 = time.perf_counter()
    m.fit(ds, seed=seed)
    t_fit = time.perf_counter() - t0
    t1 = time.perf_counter()
    frames = m.label(ds)
    t_label = time.perf_counter() - t1
    d = out / "clusters" / cfg["tag"]
    d.mkdir(parents=True, exist_ok=True)
    save_frames(d / "frame_labels.parquet", frames)
    (d / "model.pkl").write_bytes(pickle.dumps(m))  # for labelling other data and for ac-groups
    met = evaluate(ds, frames, seed=seed)
    ref_path = out / "clusters" / str(reference) / "frame_labels.parquet"
    if reference and reference != cfg["tag"] and ref_path.exists():
        met["vs_reference"] = {"reference": reference, **agreement(ds, load_frames(ref_path), frames)}
    row = {
        "time": datetime.now(UTC).isoformat(timespec="seconds"), "git": _git_rev(), "out": str(out),
        "config": cfg, "fit_seconds": round(t_fit, 2), "label_seconds": round(t_label, 2),
        "peak_rss_mb": round(_peak_rss_mb(), 1),
        "method_info": m.info, "metrics": met,
    }
    (d / "metrics.json").write_text(json.dumps(row, indent=1, default=float))
    return row


def cluster_main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Fit + label + evaluate one method configuration")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", type=json.loads, required=True, help='e.g. {"method": "ap_exact", "tag": "x"}')
    p.add_argument("--reference", help="tag of a run to compute ARI/NMI against")
    a = p.parse_args(argv)
    a.config.setdefault("tag", a.config["method"])
    print(json.dumps(run(a.out, a.config, a.reference), default=float))


def summary_line(row: dict) -> str:
    m = row["metrics"]
    s, t, sens = m["size"], m["temporal"], m["sensitivity"]
    ref = m.get("vs_reference", {})
    nan = float("nan")
    lo, hi = sens.get("session_bal_acc_ci95", [nan, nan])
    return (f"{row['config']['tag']:22s} K={s['K']:4d} Keff={s['K_effective']:6.1f} fit={row['fit_seconds']:7.1f}s "
            f"rss={row['peak_rss_mb']:6.0f}MB bout={t['bout_ratio']:.2f} "
            f"eta2={m['centroid_speed']['eta2']:.3f} bnd={m.get('boundaries', {}).get('pct_state', nan):.3f} "
            f"js_ratio={sens.get('js_ratio', nan):.2f} "
            f"sess_acc={sens.get('session_bal_acc', nan):.2f}"
            f"[{lo:.2f},{hi:.2f}]"
            f"(null95={sens.get('session_bal_acc_null_p95', nan):.2f}) "
            f"ARIref={ref.get('ari', nan):.3f}")


def bench_main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Run a benchmark grid; one subprocess per config")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--grid", choices=sorted(GRIDS), default="baseline")
    p.add_argument("--reference", default="ap_exact_p1")
    p.add_argument("--rerun", action="store_true", help="rerun configs already in results.jsonl")
    a = p.parse_args(argv)
    res = a.out / "bench" / "results.jsonl"
    res.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if res.exists():
        for line in res.read_text().splitlines():
            row = json.loads(line)
            if "fit_seconds" in row:  # rows from the current runner only
                done[row["config"]["tag"]] = row
    grid = sorted(GRIDS[a.grid], key=lambda c: c["tag"] != a.reference)  # reference first
    for cfg in grid:
        if cfg["tag"] in done and not a.rerun:
            print(summary_line(done[cfg["tag"]]) + "  (cached)", flush=True)
            continue
        r = subprocess.run([sys.executable, "-c", "from accelcluster.bench import cluster_main; cluster_main()",
                            "--out", str(a.out), "--config", json.dumps(cfg), "--reference", a.reference],
                           capture_output=True, text=True)
        if r.returncode:
            print(f"{cfg['tag']} FAILED\n{r.stderr[-2000:]}", file=sys.stderr, flush=True)
            continue
        line = r.stdout.strip().splitlines()[-1]
        with open(res, "a") as f:
            f.write(line + "\n")
        print(summary_line(json.loads(line)), flush=True)


def compare_main(argv: list[str] | None = None) -> None:
    """Re-score saved runs on the same chunks: accuracy + 95% CI, paired difference vs a reference."""
    p = argparse.ArgumentParser(description="Paired sensitivity comparison of saved runs")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reference", default="ap_exact_p1")
    p.add_argument("tags", nargs="*", help="default: every run in <out>/clusters")
    p.add_argument("--n-perm", type=int, default=0, help="permutation-null draws (slow; 0 = skip)")
    a = p.parse_args(argv)
    ds = open_dataset(a.out)
    tags = a.tags or sorted(d.name for d in (a.out / "clusters").iterdir() if (d / "frame_labels.parquet").exists())
    sens = {}
    for t in [a.reference, *[t for t in tags if t != a.reference]]:
        frames = load_frames(a.out / "clusters" / t / "frame_labels.parquet")
        g = grid(ds, frames)
        K = int(max(v.max() for v in g.values()))
        sens[t] = sensitivity(ds, g, K, n_perm=a.n_perm)
    ref = sens[a.reference]
    rows = []
    for t, s in sens.items():
        row = {"tag": t, "acc": s["session_bal_acc"], "ci95": s["session_bal_acc_ci95"]}
        if t != a.reference:
            row["vs_ref"] = paired_bootstrap(ref, s)
        rows.append(row)
        d = row.get("vs_ref")
        print(f"{t:24s} acc={row['acc']:.3f} [{row['ci95'][0]:.3f},{row['ci95'][1]:.3f}]"
              + (f"  diff_vs_{a.reference}={d['diff']:+.3f} [{d['ci95'][0]:+.3f},{d['ci95'][1]:+.3f}]" if d else ""))
    out = a.out / "bench" / "compare.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
