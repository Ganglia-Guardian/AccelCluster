from sklearn.cluster import AffinityPropagation
from typing import Dict
from scipy.stats import wasserstein_distance
from pathlib import Path
from tqdm import tqdm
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


def computeSimilarities(weights: list[Dict[str, np.ndarray]]) -> np.ndarray:
    """
    distributions: The global thresholds calculated for the signals.

    weights: The list of bins of digitized signals.

    Use EMD (Wasserstein Distance) to compute the similarity between bins. In the paper, they compute EMD for each feature
    and sum them together, there is an n'th dimensional Wasserstein Distance which might prove more accurate than current approach

    I am not sure how they normalize the Wasserstein Distance, I assume division by K - 1 (where K is the number of bins)

    since each bin center is equally spaced, the distributions themselves can just be the indicies, since the geometry is the same up to scaling
    """
    dEM = 0

    n = len(weights)
    print(n)
    S = np.zeros((n, n), dtype=float)
    for i in tqdm(range(n)):
        for j in range(i, n):
            for k, _ in weights[i].items():
                dEM += wasserstein_distance(
                    np.arange(len(weights[i][k])),
                    np.arange(len(weights[i][k])),
                    weights[i][k],
                    weights[j][k],
                ) / (len(weights[i][k]))
            S[i, j] = -((dEM / 4) ** 2)
            dEM = 0
    return S


def cluster(S: np.matrix) -> AffinityPropagation:
    """
    S: similarity matrix
    """
    ##TODO
    return ""


if __name__ == "__main__":
    imported_dfs = importCSVs(Path("./Data/IMU"))
    imported_dfs = importCSVs(Path("./Data/unmoving_test/IMU/"))
    processed_dfs = [
        df.pipe(filterCSV)
        .pipe(packToDf)
        .pipe(timestampConversion)
        .pipe(getFeatureVector)
        for df in imported_dfs
    ]
    thresholds = createThresholds(processed_dfs[0])  # global thresholds
    partitions = partitionFullDf(processed_dfs[0])  # list of 300 ms partitions
    digitizedPartitions = [
        binPartitions(p, thresholds) for p in tqdm(partitions)
    ]  # distributions
    # print(digitizedPartitions[0])
    computeSimilarities(digitizedPartitions)
