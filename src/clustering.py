from sklearn.cluster import AffinityPropagation
import matplotlib.pyplot as plt
from pickle import dump
from typing import Dict
from scipy.stats import wasserstein_distance
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
import os
import numpy as np
import pandas as pd
from importCSV import (
    importCSVs,
    filterCSV,
    packToDf,
    timestampConversion,
    getFeatureVector,
    createThresholds,
    partitionFullDf,
    binPartitions,
)


def _compute_similarity_row(
    args: tuple[
        int,
        list[Dict[str, np.ndarray]]
        | list[tuple[float, float, Dict[str, np.ndarray]]],
    ],
) -> tuple[int, np.ndarray, float]:
    i, weights = args
    n = len(weights)
    bins_i = weights[i][2] if isinstance(weights[i], tuple) else weights[i]
    row = np.zeros(n, dtype=float)
    row_min = float("inf")
    for j in range(i, n):
        bins_j = weights[j][2] if isinstance(weights[j], tuple) else weights[j]
        dEM = 0.0
        for k, _ in bins_i.items():
            dEM += wasserstein_distance(
                np.arange(len(bins_i[k])),
                np.arange(len(bins_i[k])),
                bins_i[k],
                bins_j[k],
            ) / (len(bins_i[k]))
        row[j] = -((dEM / 4) ** 2)
        if j > i and row[j] < row_min:
            row_min = row[j]
    return i, row, row_min


def computeSimilarities(
    weights: (
        list[Dict[str, np.ndarray]] | list[tuple[float, float, Dict[str, np.ndarray]]]
    ),
    n_jobs: int | None = None,
    return_preference: bool = False,
) -> np.ndarray:
    """
    distributions: The global thresholds calculated for the signals.

    weights: The list of bins of digitized signals.

    Use EMD (Wasserstein Distance) to compute the similarity between bins. In the paper, they compute EMD for each feature
    and sum them together, there is an n'th dimensional Wasserstein Distance which might prove more accurate than current approach

    I am not sure how they normalize the Wasserstein Distance, I assume division by K - 1 (where K is the number of bins)

    since each bin center is equally spaced, the distributions themselves can just be the indicies, since the geometry is the same up to scaling
    """
    n = len(weights)
    print(n)
    S = np.zeros((n, n), dtype=float)
    if n == 0:
        return (S, np.array([], dtype=float)) if return_preference else S

    max_workers = n_jobs or os.cpu_count() or 1
    row_mins: list[float] = []
    if max_workers == 1:
        for i in tqdm(range(n)):
            _, row, row_min = _compute_similarity_row((i, weights))
            S[i, :] = row
            if row_min != float("inf"):
                row_mins.append(row_min)
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            for i, row, row_min in tqdm(
                executor.map(_compute_similarity_row, [(i, weights) for i in range(n)]),
                total=n,
            ):
                S[i, :] = row
                if row_min != float("inf"):
                    row_mins.append(row_min)
    # distance is by nature a symmetric matrix
    S += S.T - np.diag(S)
    preference = None
    if row_mins:
        min_val = min(row_mins)
        np.fill_diagonal(S, min_val)
        # Set preference below the minimum similarity to bias towards fewest clusters.
        # eps = 1e-6
        preference_val = min_val
        preference = np.full(n, preference_val, dtype=float)

    if return_preference:
        if preference is None:
            preference = np.zeros(n, dtype=float)
        return S, preference
    return S


def plot_columns_stacked(df, x=None, figsize=(10, 2.5), lw=1.5):
    """
    df: pandas DataFrame
    x: None -> use df.index, or a column name to use as x-axis
    figsize: width, height-per-row (scaled by number of columns)
    """
    print("plotting")
    cols = df.columns if x is None else [c for c in df.columns if c != x]
    n = len(cols)

    xvals = df.index if x is None else df[x]

    fig, axes = plt.subplots(
        nrows=n,
        ncols=1,
        sharex=True,
        figsize=(figsize[0], figsize[1] * n),
        constrained_layout=True,
    )

    if n == 1:
        axes = [axes]

    for ax, col in zip(axes, cols):
        ax.plot(xvals, df[col], linewidth=lw)
        ax.set_ylabel(col)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel(x if x is not None else "index")
    plt.show()


def cluster(
    S: np.ndarray,
    model_path: Path = Path("model.pkl"),
    preference: np.ndarray | float | None = None,
) -> AffinityPropagation:
    """
    S: similarity matrix
    """
    clustering = AffinityPropagation(
        affinity="precomputed", verbose=1, preference=preference, max_iter = 1000, convergence_iter = 100
    ).fit(S)
    model_path = model_path.resolve()
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as f:
        dump(clustering, f)
    return clustering


if __name__ == "__main__":
    # imported_dfs = importCSVs(Path("./Data/still_test"))
    imported_df = list(importCSVs(Path("./lab_data/still_test/")))[0]
    print(imported_df.head())
    processed_df = imported_df.pipe(filterCSV).pipe(packToDf).pipe(timestampConversion)
    processed_df = processed_df[processed_df["Timestamp"] < 1800].pipe(getFeatureVector)
    plot_columns_stacked(processed_df)
    thresholds = createThresholds(processed_df)  # global thresholds
    partitions = partitionFullDf(processed_df)  # list of 300 ms partitions
    digitizedPartitions = [
        binPartitions(p, thresholds) for p in tqdm(partitions)
    ]  # distributions
    S, preference = computeSimilarities(digitizedPartitions, return_preference=True)
    Path("s.csv").resolve().parent.mkdir(parents=True, exist_ok=True)
    np.savetxt("s.csv", S, delimiter=",")
    S = np.genfromtxt("s.csv", delimiter=",")
    model = cluster(S, preference=preference)
