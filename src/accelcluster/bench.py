"""Clustering runs + metrics, one configuration per process (peak RSS is per run).

    ac-cluster --out <dir> --method clara --n-sample 2000 --draws 5 [--tag name]
    ac-bench   --out <dir> --grid mini     # runs a predefined grid, appends to <dir>/bench/results.jsonl

A run writes <out>/clusters/<tag>/: labels.parquet, exemplars.npy, cluster_detail_results.csv, metrics.json.
"""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics
from .cluster import ap_exact, clara_ap, relabel
from .distance import cdf_transform, similarity
from .features import BIN_COUNTS

GRIDS = {
    "mini": [
        {"method": "exact", "matlab_lower_triangle": True, "tag": "exact_lowertri"},
        {"method": "exact", "tag": "exact_full"},
        *({"method": "clara", "n_sample": n, "draws": 5, "tag": f"clara_{n}"} for n in (500, 1000, 2000, 4000)),
    ],
    "mini2": [
        {"method": "exact", "tag": "exact_full"},  # reference, already computed
        *({"method": "exact", "seed": s, "tag": f"exact_full_seed{s}"} for s in (1, 2)),
        *({"method": "clara", "n_sample": n, "draws": 5, "preference": "scaled", "tag": f"clara_scaled_{n}"}
          for n in (500, 1000, 2000, 4000)),
    ],
}


def _git_rev() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).parent).stdout.strip()
    except OSError:
        return "unknown"


def cluster_run(out: Path, cfg: dict, reference: str | None = None) -> dict:
    meta = pd.read_parquet(out / "windows.parquet")
    T = cdf_transform(np.load(out / "hist.npy"), BIN_COUNTS)
    strata = meta["part_id"].to_numpy()
    t0 = time.perf_counter()
    info: dict = {}
    if cfg["method"] == "exact":
        lower = cfg.get("matlab_lower_triangle", False)
        ex_of, _, n_iter = ap_exact(similarity(T, T), matlab_lower_triangle=lower, random_state=cfg.get("seed", 0))
        # exemplars in relabel order (by exemplar index), labels 1..K
        exemplars = np.unique(ex_of)
        labels = relabel(ex_of)
        info["ap_iter"] = n_iter
    else:
        r = clara_ap(T, strata, n_sample=cfg["n_sample"], n_draws=cfg.get("draws", 5), seed=cfg.get("seed", 0),
                     preference=cfg.get("preference", "sample_min"))
        labels, exemplars = r.labels, r.exemplars
        info.update(draws=r.draws, stability_ari=r.stability_ari,
                    stability_ari_median=float(np.median(r.stability_ari)) if r.stability_ari else None)
    seconds = time.perf_counter() - t0

    tag = cfg["tag"]
    d = out / "clusters" / tag
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"window": meta["window"], "cluster": labels}).to_parquet(d / "labels.parquet", index=False)
    np.save(d / "exemplars.npy", exemplars)
    pd.DataFrame({"ClusterIdx": labels, "Timestamp": meta["t_start"], "Folder_Name": meta["part_id"],
                  "FrameStart": meta["frame_start"], "FrameEnd": meta["frame_end"]}).to_csv(
        d / "cluster_detail_results.csv", index=False)

    m = {
        "size": metrics.size_stats(labels),
        "cohesion": metrics.cohesion(T, labels, exemplars),
        "silhouette_emd": metrics.silhouette(T, labels, strata),
        "temporal": metrics.temporal(labels, strata),
        "centroid_speed": metrics.eta_squared(meta["centroid_speed"].to_numpy(), labels),
    }
    if reference and (out / "clusters" / reference / "labels.parquet").exists() and reference != tag:
        ref = pd.read_parquet(out / "clusters" / reference / "labels.parquet")["cluster"].to_numpy()
        m["vs_" + reference] = metrics.agreement(ref, labels)
    row = {
        "time": datetime.now(UTC).isoformat(timespec="seconds"), "git": _git_rev(), "out": str(out),
        "n_windows": int(len(T)), "config": cfg, "cluster_seconds": round(seconds, 2),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        **info, "metrics": m,
    }
    (d / "metrics.json").write_text(json.dumps(row, indent=1, default=float))
    return row


def cluster_main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Cluster windows and compute metrics")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", type=json.loads, help="JSON config (overrides the flags below)")
    p.add_argument("--method", choices=["exact", "clara"], default="clara")
    p.add_argument("--n-sample", type=int, default=5000)
    p.add_argument("--draws", type=int, default=5)
    p.add_argument("--matlab-lower-triangle", action="store_true")
    p.add_argument("--tag")
    p.add_argument("--reference", help="tag of a run to compute ARI/NMI against")
    a = p.parse_args(argv)
    cfg = a.config or {"method": a.method, "n_sample": a.n_sample, "draws": a.draws,
                       "matlab_lower_triangle": a.matlab_lower_triangle}
    cfg.setdefault("tag", a.tag or f"{cfg['method']}_{cfg.get('n_sample', 'all')}")
    print(json.dumps(cluster_run(a.out, cfg, a.reference), default=float))


def bench_main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Run a benchmark grid; one subprocess per config")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--grid", choices=sorted(GRIDS), default="mini")
    p.add_argument("--reference", default="exact_full")
    p.add_argument("--rerun", action="store_true", help="rerun configs already in results.jsonl")
    a = p.parse_args(argv)
    res = a.out / "bench" / "results.jsonl"
    res.parent.mkdir(parents=True, exist_ok=True)
    grid = sorted(GRIDS[a.grid], key=lambda c: c["tag"] != a.reference)  # reference first
    done = {json.loads(line)["config"]["tag"] for line in res.read_text().splitlines()} if res.exists() else set()
    for cfg in grid:
        if cfg["tag"] in done and not a.rerun:
            print(f"{cfg['tag']:16s} (cached)")
            continue
        r = subprocess.run([sys.executable, "-c", "from accelcluster.bench import cluster_main; cluster_main()",
                            "--out", str(a.out), "--config", json.dumps(cfg), "--reference", a.reference],
                           capture_output=True, text=True)
        if r.returncode:
            print(f"{cfg['tag']} FAILED\n{r.stderr[-2000:]}", file=sys.stderr)
            continue
        line = r.stdout.strip().splitlines()[-1]
        with open(res, "a") as f:
            f.write(line + "\n")
        row = json.loads(line)
        m = row["metrics"]
        vs = m.get("vs_" + a.reference, {})
        print(f"{cfg['tag']:16s} K={m['size']['K']:4d} Keff={m['size']['K_effective']:6.1f} "
              f"t={row['cluster_seconds']:7.2f}s rss={row['peak_rss_mb']:7.0f}MB "
              f"sil={m['silhouette_emd']:.3f} bout={m['temporal']['bout_ratio']:.2f} "
              f"eta2={m['centroid_speed']['eta2']:.3f} ARIref={vs.get('ari', float('nan')):.3f}", flush=True)
