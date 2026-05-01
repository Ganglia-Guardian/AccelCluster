"""Joint t-SNE from two AccelCluster similarity matrices.

Builds a block-diagonal combined similarity matrix (subsampled for memory),
runs a single t-SNE, then saves one plot per session coloured by cluster label.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE


# ── helpers re-used from tsne_from_similarity.py ────────────────────────────

def _infer_n(csv_path: Path) -> int:
    with csv_path.open() as f:
        first = f.readline()
    n = first.count(",") + 1
    if n < 2:
        raise ValueError(f"Could not infer matrix width: {csv_path}")
    return n


def _sample_min(csv_path: Path, n_rows: int = 50) -> float:
    vals: list[float] = []
    with csv_path.open() as f:
        for i, line in enumerate(f):
            if i >= n_rows:
                break
            vals.extend(float(v) for v in line.strip().split(",") if v)
    return float(np.min(vals))


def _choose_indices(n: int, k: int, labels: np.ndarray | None, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    k = min(k, n)
    if k == n:
        return np.arange(n, dtype=int)
    if labels is None or len(labels) != n:
        return np.sort(rng.choice(n, size=k, replace=False).astype(int))

    unique, counts = np.unique(labels, return_counts=True)
    per = np.maximum(1, np.floor(counts / counts.sum() * k).astype(int))
    while per.sum() > k:
        per[np.argmax(per)] -= 1
    while per.sum() < k:
        per[np.argmin(per)] += 1

    chosen: list[int] = []
    for lab, q in zip(unique, per):
        idx = np.flatnonzero(labels == lab)
        chosen.extend((idx if len(idx) <= q else rng.choice(idx, q, replace=False)).tolist())

    chosen = list(dict.fromkeys(chosen))
    if len(chosen) > k:
        chosen = chosen[:k]
    elif len(chosen) < k:
        rest = np.setdiff1d(np.arange(n), np.asarray(chosen, dtype=int))
        chosen.extend(rng.choice(rest, k - len(chosen), replace=False).tolist())
    return np.sort(np.asarray(chosen, dtype=int))


def _load_submatrix(csv_path: Path, indices: np.ndarray, n: int) -> np.ndarray:
    idx_set = set(indices.tolist())
    idx_to_pos = {v: i for i, v in enumerate(indices.tolist())}
    m = len(indices)
    sub = np.empty((m, m), dtype=float)
    with csv_path.open() as f:
        for row_i, line in enumerate(f):
            if row_i > int(indices.max()):
                break
            if row_i not in idx_set:
                continue
            row = np.fromstring(line, sep=",", dtype=float)
            if row.size != n:
                raise ValueError(f"Row {row_i}: expected {n} cols, got {row.size}")
            sub[idx_to_pos[row_i], :] = row[indices]
    return sub


def _to_distance(sim: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.clip(-sim, 0.0, None))
    np.fill_diagonal(d, 0.0)
    return (d + d.T) / 2.0


# ── main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Joint t-SNE from two AccelCluster similarity matrices."
    )
    parser.add_argument("--sim1", type=Path, required=True)
    parser.add_argument("--sim2", type=Path, required=True)
    parser.add_argument("--labels1", type=Path, default=None)
    parser.add_argument("--labels2", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("tsne/mp_1"))
    parser.add_argument("--name1", type=str, default=None, help="Legend/title label for session 1")
    parser.add_argument("--name2", type=str, default=None, help="Legend/title label for session 2")
    parser.add_argument("--max-points", type=int, default=3000,
                        help="Total points across both sessions.")
    parser.add_argument("--perplexity", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    sim1_path = args.sim1.resolve()
    sim2_path = args.sim2.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    n1 = _infer_n(sim1_path)
    n2 = _infer_n(sim2_path)

    def load_labels(path: Path | None, n: int) -> np.ndarray | None:
        if path is None:
            return None
        df = pd.read_csv(path.resolve())
        if "clusterLabel" not in df.columns:
            return None
        lab = df["clusterLabel"].to_numpy()
        return lab if len(lab) == n else None

    labels1 = load_labels(args.labels1, n1)
    labels2 = load_labels(args.labels2, n2)

    k_each = args.max_points // 2
    idx1 = _choose_indices(n1, k_each, labels1, args.seed)
    idx2 = _choose_indices(n2, k_each, labels2, args.seed)

    print(f"Loading submatrices: session1 {len(idx1)} pts, session2 {len(idx2)} pts …")
    sub1 = _load_submatrix(sim1_path, idx1, n1)
    sub2 = _load_submatrix(sim2_path, idx2, n2)

    cross_val = min(_sample_min(sim1_path), _sample_min(sim2_path))
    m1, m2 = len(idx1), len(idx2)
    m = m1 + m2
    combined = np.full((m, m), cross_val)
    combined[:m1, :m1] = sub1
    combined[m1:, m1:] = sub2

    distances = _to_distance(combined)

    perplexity = min(args.perplexity, (m - 1) / 3.0)
    print(f"Running t-SNE on {m} points (perplexity={perplexity:.1f}) …")
    embedding = TSNE(
        n_components=2,
        metric="precomputed",
        init="random",
        random_state=args.seed,
        perplexity=perplexity,
        learning_rate="auto",
    ).fit_transform(distances)

    name1 = args.name1 or sim1_path.stem.replace("_similarity", "")
    name2 = args.name2 or sim2_path.stem.replace("_similarity", "")

    coords_df = pd.DataFrame({
        "session": [name1] * m1 + [name2] * m2,
        "original_index": np.concatenate([idx1, idx2]),
        "tsne1": embedding[:, 0],
        "tsne2": embedding[:, 1],
    })
    if labels1 is not None:
        coords_df.loc[:m1-1, "clusterLabel"] = labels1[idx1]
    if labels2 is not None:
        coords_df.loc[m1:, "clusterLabel"] = labels2[idx2]

    coords_path = out_dir / "joint_tsne.csv"
    coords_df.to_csv(coords_path, index=False)
    print(f"Wrote {coords_path}")

    for session_name, emb_slice, lab_arr, idx_arr in [
        (name1, embedding[:m1], labels1, idx1),
        (name2, embedding[m1:], labels2, idx2),
    ]:
        plot_labels = lab_arr[idx_arr] if lab_arr is not None else None
        plt.figure(figsize=(7, 6))
        if plot_labels is None:
            plt.scatter(emb_slice[:, 0], emb_slice[:, 1], s=8, alpha=0.8)
        else:
            unique = np.unique(plot_labels)
            cmap = plt.get_cmap("tab20", len(unique))
            for i, lab in enumerate(unique):
                mask = plot_labels == lab
                plt.scatter(emb_slice[mask, 0], emb_slice[mask, 1],
                            s=8, alpha=0.85, color=cmap(i), label=str(lab))
            if len(unique) <= 20:
                plt.legend(markerscale=2, fontsize=8, frameon=False, ncol=2)
        plt.title(f"Joint t-SNE: {session_name} (n={n1 if session_name == name1 else n2}, sample={len(idx_arr)})")
        plt.xlabel("t-SNE 1")
        plt.ylabel("t-SNE 2")
        plt.tight_layout()
        png_path = out_dir / f"{session_name}_joint_tsne.png"
        plt.savefig(png_path, dpi=200)
        plt.close()
        print(f"Wrote {png_path}")


if __name__ == "__main__":
    main()
