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
    thresholdsToCenter,
)


def computeSimilarities(
    thresholds: Dict[str, np.ndarray], weights: list[Dict[str, np.ndarray]]
) -> np.matrix:
    """
    distributions: The global thresholds calculated for the signals.

    weights: The list of bins of digitized signals.

    Use EMD (Wasserstein Distance) to compute the similarity between bins. In the paper, they compute EMD for each feature
    and sum them together, there is an n'th dimensional Wasserstein Distance which might prove more accurate than current approach
    """
    distributions = thresholdsToCenter(thresholds)
    dEM = 0
    n = len(weights)
    S = np.matrix(np.zeros((n, n), dtype=float))
    for i in range(n):
        for j in range(i, n):
            for k, _ in weights[i].items():
                dEM += wasserstein_distance(
                    distributions[k], distributions[k], weights[i][k], weights[j][k]
                )
            S[i][j] = -((dEM / 4) ** 2)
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
    print(digitizedPartitions[0])
