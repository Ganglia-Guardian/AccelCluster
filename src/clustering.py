from sklearn.cluster import AffinityPropagation
import numpy as np
import pandas as pd
import tqdm

from importCSV import *

def similarityStatistics(signals: list[pd.Series]) -> pd.DataFrame:
    """
    Find the minimum, maximum and median similarity between the signals of the. 
    This precomputes the similarity matrix along the way,and can be reused the clustering step
    """
    S = [[-(np.sum((x-y)**2)) for y in tqdm(signals)] for x in tqdm(signals)]
    off_diag = S[~np.eye(S.shape[0], dtype=bool)]
    median = np.median(off_diag)
    stats = pd.DataFrame({"min": S.min(), "median": S.median(), "max": S.max()})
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