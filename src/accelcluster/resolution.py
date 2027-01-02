"""Data-driven resolution selection (SPEC "Resolution selection"; docs/LITERATURE.md §5).

A. Fine vocabulary, split-half stability (Lange et al. 2004):
    ac-stability --out <dir> --config '{"method": "hmm_windows", "kappa": 100, "n_init": 4, "n_iter": 500}' \
                 --knob n_states --values 8 12 16 24 32 48 --seeds 0 1 2 [--fraction 0.5] [--jobs 6]
   Each part is cut into BLOCK_S (--block-s) blocks; alternating blocks form halves A and B. The method is fitted
   on each half, both models label all windows, and the ARI between the two labellings (0.3 s grid) is the
   stability of that knob value. K* = largest value whose mean ARI is within one SE of the best (1-SE rule).
   ``--fraction`` keeps a nested random subset of blocks (saturation check, part C).

B. Coarse levels, Markov stability on the states of one fitted run (Delvenne et al. 2010; Schaub et al. 2012):
    ac-groups --out <dir> --tag <run> [--evaluate]
   Graphs over states: kinematic (emission-responsibility overlap) and transition (symmetrised state changes).
   For each Markov time, Louvain with restarts on the pooled graph, and on block-bootstrap graphs (30 s chunks
   resampled). Robust levels = plateaus of one optimal partition over >= 2 consecutive Markov times whose
   bootstrap variation of information (VI) is a local minimum, 2 <= groups < K.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import expm

from .dataset import Dataset, Part, open_dataset

BLOCK_S = 300.0
SUBSET_SEED = 12345  # fixed block order for nested subsamples


# ---------------------------------------------------------------- A: split-half stability

def block_ids(ds, block_s: float = BLOCK_S) -> tuple[np.ndarray, np.ndarray]:
    """(block index within its part, global block number) for every window."""
    w = ds.windows
    t0 = w.groupby("part_id")["t_start"].transform("min").to_numpy()
    blk = np.floor((w["t_start"].to_numpy() - t0) / block_s).astype(np.int64)
    key = w["part_id"].astype(str).to_numpy() + "#" + blk.astype(str)
    return blk, pd.factorize(key)[0]


def split_halves(ds, phase: int, fraction: float = 1.0,
                 block_s: float = BLOCK_S) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Masks (A, B) over windows and the sequence id (part#block) of every window.

    Blocks alternate between halves within each part; ``phase`` swaps them. With ``fraction`` < 1 only a nested
    random subset of blocks is used (the same order for every fraction, so smaller subsets are contained in larger).
    """
    blk, gid = block_ids(ds, block_s)
    n_blocks = gid.max() + 1
    order = np.random.default_rng(SUBSET_SEED).permutation(n_blocks)
    keep_blocks = np.zeros(n_blocks, dtype=bool)
    keep_blocks[order[: max(2, int(np.ceil(fraction * n_blocks)))]] = True
    keep = keep_blocks[gid]
    a = keep & ((blk + phase) % 2 == 0)
    b = keep & ((blk + phase) % 2 == 1)
    seq = ds.windows["part_id"].astype(str).to_numpy() + "#" + blk.astype(str)
    return a, b, seq


class SubsetDataset(Dataset):
    """The windows of ``ds`` selected by ``mask``; every block is its own sequence (pseudo-part).

    For ``Method.fit`` only (window table, CDFs, part ids); it has no frames, so it can't be labelled or evaluated.
    """

    def __init__(self, ds: Dataset, mask: np.ndarray, seq: np.ndarray):  # no super().__init__: reads no files
        self.out = ds.out
        self.__dict__["windows"] = ds.windows.loc[mask].assign(part_id=seq[mask]).reset_index(drop=True)
        self.__dict__["window_cdf"] = ds.window_cdf[mask]
        self.__dict__["bin_counts"] = ds.bin_counts
        if all((d.out / "features.parquet").exists() for d in getattr(ds, "members", [ds])):
            self.__dict__["window_features"] = ds.window_features[mask]
        self.parts = [Part(part_id=str(s), recording="", arena="", frame_t=np.empty(0), centroid_csv=None,
                           decoded=ds.out) for s in pd.unique(self.windows["part_id"])]


def _fit_half(out: str, cfg: dict, seed: int, fraction: float, block_s: float, half: str, path: str) -> dict:
    from threadpoolctl import threadpool_limits

    from .bench import save_frames
    from .methods import make_method

    with threadpool_limits(1):  # one core per worker; workers run in parallel
        ds = open_dataset(out)
        a, b, seq = split_halves(ds, phase=seed % 2, fraction=fraction, block_s=block_s)
        mask = a if half == "A" else b
        if not mask.any():
            raise ValueError(f"half {half} is empty: parts are shorter than two {block_s:g} s blocks (use --block-s)")
        sub = SubsetDataset(ds, mask, seq)
        m = make_method(cfg)
        t0 = time.perf_counter()
        m.fit(sub, seed=seed)
        fit_s = time.perf_counter() - t0
        save_frames(Path(path + ".parquet"), m.label(ds))
        Path(path + ".pkl").write_bytes(pickle.dumps(m))
        info = {"fit_seconds": round(fit_s, 1), "n_windows": len(sub.windows), "method_info": m.info}
        Path(path + ".json").write_text(json.dumps(info, default=float))
        return info


def one_se(values, aris, min_count: int = 1) -> dict:
    """1-SE rule: the largest value whose mean ARI is within one SE of the best mean (values seen >= min_count)."""
    s = pd.DataFrame({"v": values, "ari": aris}).groupby("v")["ari"].agg(["mean", "std", "count"])
    s["se"] = s["std"].fillna(0) / np.sqrt(s["count"])
    curve = {str(k): {"mean": round(r["mean"], 4), "se": round(r["se"], 4), "n": int(r["count"])}
             for k, r in s.iterrows()}
    s = s[s["count"] >= min_count]
    best = s["mean"].idxmax()
    ok = s.index[s["mean"] >= s.loc[best, "mean"] - s.loc[best, "se"]]
    return {"k_star": ok.max().item(), "best": best.item(), "curve": curve}


def k_star(rows: list[dict], knob: str) -> dict:
    return one_se([r["config"][knob] for r in rows], [r["ari"] for r in rows])


def stability_main(argv: list[str] | None = None) -> None:
    from .bench import _git_rev, load_frames
    from .evaluate import agreement

    p = argparse.ArgumentParser(description="Split-half stability sweep over one granularity knob")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", type=json.loads, required=True)
    p.add_argument("--knob", default="n_states")
    p.add_argument("--values", type=float, nargs="+", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--fraction", type=float, default=1.0)
    p.add_argument("--block-s", type=float, default=BLOCK_S, help="block length for the interleaved halves")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--name", default=None, help="results subdirectory (default: method name)")
    a = p.parse_args(argv)
    vals = [int(v) if float(v).is_integer() else v for v in a.values]
    d = a.out / "resolution" / (a.name or a.config["method"]) / f"frac{a.fraction:g}_block{a.block_s:g}"
    d.mkdir(parents=True, exist_ok=True)
    jobs = []
    for v in vals:
        for s in a.seeds:
            for half in ("A", "B"):
                path = d / f"{a.knob}{v}_seed{s}_{half}"
                if not path.with_suffix(".json").exists():
                    jobs.append((str(a.out), {**a.config, a.knob: v}, s, a.fraction, a.block_s, half, str(path)))
    print(f"{len(jobs)} fits to run in {d}", flush=True)
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        futs = [(j, ex.submit(_fit_half, *j)) for j in jobs]
        for j, f in futs:
            info = f.result()
            print(f"done {Path(j[6]).name} fit={info['fit_seconds']}s n={info['n_windows']}", flush=True)
    ds = open_dataset(a.out)
    rows = []
    for v in vals:
        for s in a.seeds:
            base = d / f"{a.knob}{v}_seed{s}"
            la, lb = (load_frames(Path(f"{base}_{h}.parquet")) for h in "AB")
            ia, ib = (json.loads(Path(f"{base}_{h}.json").read_text()) for h in "AB")
            rows.append({"git": _git_rev(), "config": {**a.config, a.knob: v}, "seed": s, "fraction": a.fraction,
                         **agreement(ds, la, lb), "fit_seconds": [ia["fit_seconds"], ib["fit_seconds"]],
                         "n_windows": [ia["n_windows"], ib["n_windows"]]})
            print(f"{a.knob}={v} seed={s} ARI={rows[-1]['ari']:.3f} NMI={rows[-1]['nmi']:.3f}", flush=True)
    summary = {"knob": a.knob, "fraction": a.fraction, "block_s": a.block_s, **k_star(rows, a.knob), "rows": rows}
    (d / "stability.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=1))


# ---------------------------------------------------------------- B: Markov stability grouping

def chunk_ids(ds: Dataset, chunk_s: float = 30.0) -> np.ndarray:
    """Global 30 s chunk index of every window (chunks never span parts); the bootstrap resamples these."""
    w = ds.windows
    t0 = w.groupby("part_id")["t_start"].transform("min").to_numpy()
    c = np.floor((w["t_start"].to_numpy() - t0) / chunk_s).astype(np.int64)
    return pd.factorize(w["part_id"].astype(str).to_numpy() + "#" + c.astype(str))[0]


def transition_graphs(labels: np.ndarray, chunk: np.ndarray, K: int) -> np.ndarray:
    """Per-chunk symmetrised counts of state changes between consecutive windows, shape (chunks, K, K).

    ``labels`` (1..K, 0 = unlabelled) and ``chunk`` are per window, in time order within parts.
    Self-transitions only encode duration and are excluded.
    """
    a, b = labels[:-1], labels[1:]
    ok = (a > 0) & (b > 0) & (a != b) & (chunk[:-1] == chunk[1:])
    C = np.zeros((chunk.max() + 1, K, K))
    np.add.at(C, (chunk[:-1][ok], a[ok] - 1, b[ok] - 1), 1)
    return C + C.transpose(0, 2, 1)


def kinematic_graphs(resp: np.ndarray, chunk: np.ndarray) -> np.ndarray:
    """Per-chunk W_ij = Σ_t r_t(i) r_t(j): states that explain the same windows are kinematically close."""
    K = resp.shape[1]
    out = np.zeros((chunk.max() + 1, K, K))
    for c in range(len(out)):
        r = resp[chunk == c]
        out[c] = r.T @ r
    return out


def stability_matrix(W: np.ndarray, t: float) -> np.ndarray:
    """B(t) = Π exp(-t L) − π πᵀ for the random walk on W (continuous-time Markov stability).

    The quality of a partition H is trace(Hᵀ B H): the probability that a walker is in the same group at times 0
    and t, minus the same at infinite time. Isolated nodes get a tiny self-loop.
    """
    d = W.sum(1)
    if (d <= 0).any():
        W = W + np.eye(len(W)) * 1e-9 * d.mean()
        d = W.sum(1)
    pi = d / d.sum()
    L = np.eye(len(W)) - W / d[:, None]
    A = pi[:, None] * expm(-t * L)
    A = (A + A.T) / 2
    return A - np.outer(pi, pi)


def louvain(B: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Maximise Σ_ij B_ij δ(c_i, c_j) (B symmetric) by Louvain: local moves in random order, then aggregation."""
    n = len(B)
    member = np.arange(n)  # node -> community of the original nodes
    Bc = B.copy()
    while True:
        m = len(Bc)
        c = np.arange(m)
        improved = True
        moved = False
        while improved:
            improved = False
            for i in rng.permutation(m):
                gain = np.bincount(c, weights=Bc[i], minlength=m)  # Σ_{j in g} B_ij
                gain[c[i]] -= Bc[i, i]
                old = c[i]
                best = int(np.argmax(gain))
                if gain[best] > gain[old] + 1e-12:
                    c[i] = best
                    improved = moved = True
        c = pd.factorize(c)[0]
        member = c[member]
        if not moved:
            return member
        H = np.zeros((m, c.max() + 1))
        H[np.arange(m), c] = 1
        Bc = H.T @ Bc @ H


def quality(B: np.ndarray, part: np.ndarray) -> float:
    return float(sum(B[np.ix_(part == g, part == g)].sum() for g in np.unique(part)))


def variation_of_information(a: np.ndarray, b: np.ndarray) -> float:
    """VI between two partitions of the same nodes, normalised by log(n) to [0, 1]."""
    n = len(a)
    if n < 2:
        return 0.0
    joint = pd.crosstab(a, b).to_numpy() / n
    pa, pb = joint.sum(1), joint.sum(0)
    nz = joint > 0
    h_ab = -np.sum(joint[nz] * np.log(joint[nz]))
    h_a, h_b = -np.sum(pa * np.log(pa)), -np.sum(pb * np.log(pb))
    return float((2 * h_ab - h_a - h_b) / np.log(n))


def _best_partition(B: np.ndarray, n_restarts: int, rng: np.random.Generator) -> np.ndarray:
    parts = [louvain(B, rng) for _ in range(n_restarts)]
    return parts[int(np.argmax([quality(B, p) for p in parts]))]


def markov_scan(chunks: np.ndarray, times: np.ndarray, n_restarts: int = 20, n_boot: int = 50,
                seed: int = 0) -> list[dict]:
    """Optimal partition of the pooled graph at every Markov time, and its robustness to resampling the data.

    ``chunks``: per-chunk graphs (chunks, K, K); the graph is their sum. ``vi`` = mean VI between the optimal
    partition of the pooled graph and that of each block-bootstrap graph (chunks resampled with replacement), which
    asks whether the grouping is a property of the data rather than of this sample (Schaub et al. 2012: robust
    partitions persist across Markov time and under small changes of the graph).
    """
    rng = np.random.default_rng(seed)
    W0 = chunks.sum(0)
    boots = [np.tensordot(rng.multinomial(len(chunks), np.full(len(chunks), 1 / len(chunks))).astype(float),
                          chunks, axes=1) for _ in range(n_boot)]
    scan = []
    for t in times:
        B0 = stability_matrix(W0, t)
        best = _best_partition(B0, n_restarts, rng)
        vi = [variation_of_information(best, _best_partition(stability_matrix(Wb, t), 3, rng)) for Wb in boots]
        scan.append({"t": float(t), "n_groups": int(best.max() + 1), "vi": float(np.mean(vi)) if vi else 0.0,
                     "vi_sd": float(np.std(vi)) if vi else 0.0, "quality": quality(B0, best), "partition": best})
    return scan


def robust_levels(scan: list[dict], K: int) -> list[dict]:
    """Robust levels: plateaus of one optimal partition across consecutive Markov times.

    The scan is cut into plateaus (runs of identical best partition). A plateau is a robust level if it spans
    >= 2 Markov times (it persists across scales), its lowest bootstrap VI is a local minimum among plateaus
    (it is the partition most reproducible under resampling nearby in scale), and 2 <= groups < K.
    Sorted by bootstrap VI, most robust first.
    """
    runs: list[list[int]] = []
    for i, s in enumerate(scan):
        if runs and variation_of_information(scan[runs[-1][0]]["partition"], s["partition"]) < 1e-9:
            runs[-1].append(i)
        else:
            runs.append([i])
    vi = [min(scan[i]["vi"] for i in r) for r in runs]  # VI rises near merges, so score each plateau by its best point
    levels = []
    for j, r in enumerate(runs):
        s = scan[r[len(r) // 2]]
        left = vi[j - 1] if j > 0 else np.inf
        right = vi[j + 1] if j + 1 < len(runs) else np.inf
        if len(r) >= 2 and vi[j] <= min(left, right) and 2 <= s["n_groups"] < K:
            levels.append({"t": s["t"], "n_groups": s["n_groups"], "vi": vi[j], "plateau": len(r),
                           "t_range": [scan[r[0]]["t"], scan[r[-1]]["t"]],
                           "groups": (s["partition"] + 1).tolist()})  # state k (1-based) -> groups[k-1]
    return sorted(levels, key=lambda lv: lv["vi"])


def groups_main(argv: list[str] | None = None) -> None:
    from .bench import load_frames
    from .evaluate import grid, sensitivity

    p = argparse.ArgumentParser(description="Markov-stability grouping of one run's states into coarse levels")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--restarts", type=int, default=20)
    p.add_argument("--boot", type=int, default=50, help="block-bootstrap replicates (30 s chunks)")
    p.add_argument("--times", type=float, nargs=3, default=[-2.0, 3.0, 51], metavar=("LOG10_MIN", "LOG10_MAX", "N"))
    p.add_argument("--evaluate", action="store_true", help="session sensitivity of every robust level (reporting only)")
    a = p.parse_args(argv)
    from threadpoolctl import threadpool_limits

    threadpool_limits(1)  # K x K matrices: threading only adds overhead
    d = a.out / "clusters" / a.tag
    ds = open_dataset(a.out)
    m = pickle.loads((d / "model.pkl").read_bytes())
    frames = load_frames(d / "frame_labels.parquet")
    K = int(max(v.max() for v in frames.values()))
    chunk = chunk_ids(ds)
    win_labels = m.window_labels(ds)
    graphs = {"transition": transition_graphs(win_labels, chunk, K)}
    if hasattr(m, "responsibilities"):
        graphs["kinematic"] = kinematic_graphs(m.responsibilities(ds), chunk)
    times = np.logspace(a.times[0], a.times[1], int(a.times[2]))
    result = {"tag": a.tag, "K": K, "times": times.tolist(), "boot": a.boot, "graphs": {}}
    gl = grid(ds, frames)
    for name, C in graphs.items():
        t0 = time.perf_counter()
        scan = markov_scan(C, times, n_restarts=a.restarts, n_boot=a.boot)
        levels = robust_levels(scan, K)
        for lv in levels:
            if a.evaluate:
                lut = np.concatenate([[0], lv["groups"]])
                sens = sensitivity(ds, {k: lut[v] for k, v in gl.items()}, int(max(lv["groups"])))
                lv["session_bal_acc"] = sens["session_bal_acc"]
                lv["session_bal_acc_null_p95"] = sens["session_bal_acc_null_p95"]
        result["graphs"][name] = {
            "scan": [{k: v for k, v in s.items() if k != "partition"} | {"groups": (s["partition"] + 1).tolist()}
                     for s in scan], "levels": levels}
        print(f"{name} ({time.perf_counter() - t0:.0f} s): "
              + "; ".join(f"{lv['n_groups']} groups (VI {lv['vi']:.3f}, plateau {lv['plateau']}"
                          + (f", acc {lv['session_bal_acc']:.2f}" if "session_bal_acc" in lv else "") + ")"
                          for lv in levels), flush=True)
    (d / "groups.json").write_text(json.dumps(result, indent=1, default=float))


# ---------------------------------------------------------------- A+B: stability of coarse levels

GRAPH_TIMES = {"transition": (-2.0, 3.0), "kinematic": (-2.0, 5.0)}  # log10 Markov time range per graph
MAX_GROUP_SHARE = 0.98  # SPEC amendment 2026-11-05 (LABNOTES 4e, finding 3)


def _max_group_share(groups: np.ndarray, n: int) -> float:
    """Largest share of windows in any of the n groups (0-based group ids)."""
    return float(np.max(np.bincount(groups, minlength=n)) / max(len(groups), 1))


def partitions_by_size(scan: list[dict]) -> dict[int, np.ndarray]:
    """For each group count, the optimal partition with the longest plateau (most persistent across Markov time)."""
    best: dict[int, tuple[int, np.ndarray]] = {}
    i = 0
    while i < len(scan):
        j = i
        while j + 1 < len(scan) and variation_of_information(scan[i]["partition"], scan[j + 1]["partition"]) < 1e-9:
            j += 1
        n = scan[i]["n_groups"]
        if n not in best or j - i + 1 > best[n][0]:
            best[n] = (j - i + 1, scan[i]["partition"])
        i = j + 1
    return {n: part for n, (_, part) in best.items()}


def _model_levels(out: str, model_path: str, n_times: int, restarts: int) -> dict:
    from threadpoolctl import threadpool_limits

    cache = Path(model_path.removesuffix(".pkl") + "_levels.pkl")
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    with threadpool_limits(1):
        ds = open_dataset(out)  # one animal, or a directory of per-animal outputs
        m = pickle.loads(Path(model_path).read_bytes())
        K = int(m.info["K"])
        lab = m.window_labels(ds)
        chunk = chunk_ids(ds)
        graphs = {"transition": transition_graphs(lab, chunk, K)}
        if hasattr(m, "responsibilities"):
            graphs["kinematic"] = kinematic_graphs(m.responsibilities(ds), chunk)
        res: dict = {"K": K, "labels": lab, "graphs": {}}
        for name, C in graphs.items():
            lo, hi = GRAPH_TIMES[name]
            scan = markov_scan(C, np.logspace(lo, hi, n_times), n_restarts=restarts, n_boot=0)
            res["graphs"][name] = {n: q for n, q in partitions_by_size(scan).items() if 2 <= n < K}
    cache.write_bytes(pickle.dumps(res))
    return res


def level_stability_main(argv: list[str] | None = None) -> None:
    """Split-half stability of every coarse level: group each half-model's states by Markov stability, map both
    halves' window labels to their n-group partitions, ARI per n. n* = largest n within one SE of the best."""
    from sklearn.metrics import adjusted_rand_score

    p = argparse.ArgumentParser(description="Split-half stability of coarse levels (uses ac-stability's models)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dir", type=Path, required=True, help="an ac-stability result dir (…/resolution/<name>/frac…)")
    p.add_argument("--restarts", type=int, default=20)
    p.add_argument("--times", type=int, default=61, help="Markov times per graph (log-spaced, GRAPH_TIMES)")
    p.add_argument("--min-pairs", type=int, default=3, help="levels seen in fewer half-pairs are not eligible")
    p.add_argument("--max-group", type=float, default=MAX_GROUP_SHARE,
                   help="levels with more than this share of windows in one group (either half) are skipped")
    p.add_argument("--jobs", type=int, default=10)
    a = p.parse_args(argv)
    pairs = sorted(f.name.removesuffix("_A.pkl") for f in a.dir.glob("*_A.pkl"))
    paths = [str(a.dir / f"{b}_{h}.pkl") for b in pairs for h in "AB"]
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        levels = dict(zip(paths, ex.map(_model_levels, [str(a.out)] * len(paths), paths,
                                        [a.times] * len(paths), [a.restarts] * len(paths)), strict=True))
    rows = []
    for b in pairs:
        la, lb = levels[str(a.dir / f"{b}_A.pkl")], levels[str(a.dir / f"{b}_B.pkl")]
        ok = (la["labels"] > 0) & (lb["labels"] > 0)
        base = {"pair": b, "K": la["K"]}
        rows.append({**base, "graph": "fine", "n_groups": la["K"],
                     "ari": adjusted_rand_score(la["labels"][ok], lb["labels"][ok])})
        for g in la["graphs"]:
            for n in sorted(set(la["graphs"][g]) & set(lb["graphs"][g])):
                ca, cb = la["graphs"][g][n][la["labels"] - 1], lb["graphs"][g][n][lb["labels"] - 1]
                if max(_max_group_share(ca[ok], n), _max_group_share(cb[ok], n)) > a.max_group:
                    continue  # degenerate level (nearly one group): ARI ~1 by construction
                rows.append({**base, "graph": g, "n_groups": n, "ari": adjusted_rand_score(ca[ok], cb[ok])})
    df = pd.DataFrame(rows)
    summary: dict = {"dir": str(a.dir), "pairs": len(pairs), "graphs": {}}
    for g, d in df[df["graph"] != "fine"].groupby("graph"):
        sel = one_se(d["n_groups"].to_numpy(), d["ari"].to_numpy(), min_count=a.min_pairs)
        per_k = {str(k): one_se(dk["n_groups"].to_numpy(), dk["ari"].to_numpy(), min_count=1)
                 for k, dk in d.groupby("K")}
        summary["graphs"][g] = {"n_star": sel["k_star"], "best": sel["best"], "curve": sel["curve"], "per_K": per_k}
        print(f"{g}: n* = {sel['k_star']} (best {sel['best']}); " + ", ".join(
            f"{n}: {c['mean']:.2f}±{c['se']:.2f} ({c['n']})" for n, c in sel["curve"].items()), flush=True)
    fine = df[df["graph"] == "fine"].groupby("K")["ari"].mean()
    summary["fine"] = {str(k): round(v, 4) for k, v in fine.items()}
    summary["rows"] = rows
    (a.dir / "level_stability.json").write_text(json.dumps(summary, indent=1, default=float))
