from sklearn.cluster import AffinityPropagation
import numpy as np
import pandas as pd
import tqdm

from importCSV import *

def similarityStatistics(signals: list[pd.Series]) -> pd.DataFrame:
    """
    Find the minimum, maximum and median similarity between the signals of the. 
    This precomputes the similarity matrix along the way,and can be reused the clustering step

    absolutly massive matrix by the way, surely it must get downsampled or something. 
    """
    #TODO: this needs to use Earthmover distance, not negative squared euclidean
    print("in statistics")

    X = np.vstack([s.to_numpy() for s in tqdm(signals)])
    X = X.astype(np.float32, copy=False)
    sq_norms = np.sum(X**2, axis=1, keepdims=True)       

    print("finished norms")

    S = -(sq_norms + sq_norms.T - 2 * (X @ X.T))

    print("finished S")

    off_diag = S[~np.eye(S.shape[0], dtype=bool)]
    median = np.median(off_diag)
    print(f"median {median}")
    stats = pd.DataFrame({
        "min": off_diag.min(), 
        "median": median,
        "max": off_diag.max()
        })

    return stats

def cluster(signal: list[pd.Series]) -> AffinityPropagation:
    ##TODO
    return ""

if __name__ == "__main__":
    imported_dfs = importCSVs(Path("./Data/IMU"))
    processed_dfs = [df
                     .pipe(filterCSV)
                     .pipe(packToDf)
                     .pipe(timestampConversion)
                     .pipe(binDataframes)
                     for df in imported_dfs]
    print(similarityStatistics(processed_dfs[0]))