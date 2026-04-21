import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE


def _infer_n_from_first_line(csv_path: Path) -> int:
    with csv_path.open("r", encoding="utf-8") as f:
        first = f.readline()
    if not first:
        raise ValueError(f"Empty similarity CSV: {csv_path}")
    n = first.count(",") + 1
    if n < 2:
        raise ValueError(f"Could not infer matrix width from first line: {csv_path}")
    return n


def _choose_indices(
    n: int,
    max_points: int,
    seed: int,
    labels: np.ndarray | None,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    m = min(max_points, n)
    if m == n:
        return np.arange(n, dtype=int)

    if labels is None or len(labels) != n:
        return np.sort(rng.choice(n, size=m, replace=False).astype(int))

    unique_labels, counts = np.unique(labels, return_counts=True)
    proportions = counts / counts.sum()
    per_label = np.maximum(1, np.floor(proportions * m).astype(int))
    while per_label.sum() > m:
        per_label[np.argmax(per_label)] -= 1
    while per_label.sum() < m:
        per_label[np.argmin(per_label)] += 1

    chosen: list[int] = []
    for lab, k in zip(unique_labels, per_label, strict=True):
        idx = np.flatnonzero(labels == lab)
        if len(idx) <= k:
            chosen.extend(idx.tolist())
        else:
            chosen.extend(rng.choice(idx, size=int(k), replace=False).tolist())

    # De-dupe while preserving order; then trim/top-up to exact m.
    chosen = list(dict.fromkeys(chosen))
    if len(chosen) > m:
        chosen = chosen[:m]
    elif len(chosen) < m:
        remaining = np.setdiff1d(np.arange(n), np.asarray(chosen, dtype=int))
        chosen.extend(rng.choice(remaining, size=m - len(chosen), replace=False).tolist())

    return np.sort(np.asarray(chosen, dtype=int))


def _load_similarity_submatrix(csv_path: Path, indices: np.ndarray, n: int) -> np.ndarray:
    idx = np.asarray(indices, dtype=int)
    if idx.ndim != 1:
        raise ValueError("indices must be 1D")
    if idx.size < 2:
        raise ValueError("Need at least 2 points to run t-SNE.")
    if idx.min() < 0 or idx.max() >= n:
        raise ValueError(f"indices out of bounds for n={n}")

    idx_set = set(idx.tolist())
    idx_to_pos = {int(v): i for i, v in enumerate(idx.tolist())}
    m = len(idx)
    sub = np.empty((m, m), dtype=float)

    max_row = int(idx.max())
    with csv_path.open("r", encoding="utf-8") as f:
        for row_i, line in enumerate(f):
            if row_i > max_row:
                break
            if row_i not in idx_set:
                continue
            row = np.fromstring(line, sep=",", dtype=float)
            if row.size != n:
                raise ValueError(
                    f"Row {row_i} has {row.size} columns, expected {n} in {csv_path}"
                )
            sub[idx_to_pos[row_i], :] = row[idx]
    return sub


def _similarity_to_distance(similarities: np.ndarray) -> np.ndarray:
    distances = np.sqrt(np.clip(-similarities, 0.0, None))
    np.fill_diagonal(distances, 0.0)
    distances = (distances + distances.T) / 2.0
    return distances


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a t-SNE plot from an AccelCluster similarity matrix."
    )
    parser.add_argument(
        "--similarity-csv",
        type=Path,
        required=True,
        help="Path to the saved similarity matrix CSV (square).",
    )
    parser.add_argument(
        "--labels-csv",
        type=Path,
        default=None,
        help="Optional path to labels CSV produced by the pipeline (for coloring).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output image path (.png). Defaults next to the similarity CSV.",
    )
    parser.add_argument(
        "--perplexity",
        type=float,
        default=30.0,
        help="t-SNE perplexity (auto-adjusted for small samples).",
    )
    parser.add_argument(
        "--max-points",
        type=int,
        default=3000,
        help="Max points to embed (samples if the matrix is larger).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for sampling and t-SNE.",
    )
    args = parser.parse_args()

    similarity_path = args.similarity_csv.resolve()
    if not similarity_path.exists():
        raise FileNotFoundError(f"Similarity CSV not found: {similarity_path}")

    labels = None
    if args.labels_csv is not None:
        labels_path = args.labels_csv.resolve()
        if not labels_path.exists():
            raise FileNotFoundError(f"Labels CSV not found: {labels_path}")
        labels_df = pd.read_csv(labels_path)
        if "clusterLabel" not in labels_df.columns:
            raise ValueError(f"Labels CSV missing 'clusterLabel' column: {labels_path}")
        labels = labels_df["clusterLabel"].to_numpy()

    n = _infer_n_from_first_line(similarity_path)
    if labels is not None and len(labels) != n:
        labels = None

    indices = _choose_indices(
        n=n,
        max_points=int(args.max_points),
        seed=int(args.seed),
        labels=labels,
    )

    similarities_sub = _load_similarity_submatrix(similarity_path, indices=indices, n=n)
    distances = _similarity_to_distance(similarities_sub)
    m = distances.shape[0]

    perplexity = float(args.perplexity)
    max_perplexity = max(1.0, (m - 1) / 3.0)
    if perplexity > max_perplexity:
        perplexity = max_perplexity

    embedding = TSNE(
        n_components=2,
        metric="precomputed",
        init="random",
        random_state=int(args.seed),
        perplexity=perplexity,
        learning_rate="auto",
    ).fit_transform(distances)

    plot_labels = labels[indices] if labels is not None else None

    if args.out is None:
        default_name = (
            similarity_path.stem.replace("_similarity", "") + f"_tsne_sample{m}.png"
        )
        out_path = similarity_path.with_name(default_name)
    else:
        out_path = args.out.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7, 6))
    if plot_labels is None:
        plt.scatter(embedding[:, 0], embedding[:, 1], s=8, alpha=0.8)
    else:
        unique_labels = np.unique(plot_labels)
        cmap = plt.get_cmap("tab20", len(unique_labels))
        for i, lab in enumerate(unique_labels):
            mask = plot_labels == lab
            plt.scatter(
                embedding[mask, 0],
                embedding[mask, 1],
                s=8,
                alpha=0.85,
                color=cmap(i),
                label=str(lab),
            )
        if len(unique_labels) <= 20:
            plt.legend(markerscale=2, fontsize=8, frameon=False, ncol=2)

    plt.title(f"t-SNE: {similarity_path.stem} (n={n}, sample={m})")
    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

    coords_path = out_path.with_suffix(".csv")
    coords_df = pd.DataFrame(
        {
            "index": np.arange(m, dtype=int),
            "original_index": indices,
            "tsne1": embedding[:, 0],
            "tsne2": embedding[:, 1],
        }
    )
    if plot_labels is not None:
        coords_df["clusterLabel"] = plot_labels
    coords_df.to_csv(coords_path, index=False)

    print(f"Wrote {out_path}")
    print(f"Wrote {coords_path}")


if __name__ == "__main__":
    main()
