from pathlib import Path
from typing import Dict
from numpy._core.numeric import ndarray
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import median_filter
from scipy.signal import sosfiltfilt, butter
from sklearn.cluster import KMeans
from collections.abc import Iterator
import numpy as np
from tqdm import tqdm


def importCSVs(data_path: Path) -> Iterator[pd.DataFrame]:
    """
    Import Ragged CSVs as dataframes
    """
    csvs = data_path.glob("**/*.csv")
    imported_dfs = []
    for f in csvs:
        df = pd.read_csv(f, header=None, names=range(13))
        df.columns = df.iloc[0]
        df = df.drop(0)
        imported_dfs.append(df)
    return iter(imported_dfs)


def filterCSV(df: pd.DataFrame) -> pd.DataFrame:
    """
    Takes individual pandas dataframes and return only the registers of interest
    """
    filtered = df[df["RegisterAddress"].isin([34, 35, 37])]
    assert isinstance(filtered, pd.DataFrame), "filtered is not a dataframe"
    return filtered


def packToDf(reg_df: pd.DataFrame) -> pd.DataFrame:
    """
    Take the raw register dataframe and pack into a quantitatively meaningful physical dataframe.

    Note: lots of magic numbers, I can't source what each field means outside of the matlab code, Also
    the data in registers 35 and 37 appears to be meaningful to only different experiments
    """
    reg34 = reg_df[reg_df["RegisterAddress"] == 34]
    reg34.columns = [
        "Command",
        "RegisterAddress",
        "Timestamp",
        "Acc_X",
        "Acc_Y",
        "Acc_Z",
        "Gyro_X",
        "Gyro_Y",
        "Gyro_Z",
        "Mag_X",
        "Mag_Y",
        "Mag_Z",
        "MotionCounter",
    ]

    _reg35 = reg_df[reg_df["RegisterAddress"] == 35]
    _reg37 = reg_df[reg_df["RegisterAddress"] == 37]
    assert isinstance(reg34, pd.DataFrame), "expected data frame return"
    return reg34


def timestampConversion(df: pd.DataFrame) -> pd.DataFrame:
    """
    Center the time stamp column to start at 0
    """
    df = df.dropna()
    df["Timestamp"] = df["Timestamp"] - df["Timestamp"].min()
    return df


def getFeatureVector(df: pd.DataFrame) -> pd.DataFrame:
    """
    From the 9 IMU values extract the following

    GAap : Gravitational Acceleration along the anterior posterior axis
    ACCdv: Raw Acceleration along the dorsal venetral axis
    GYRdv: Gyro value along the dorsal venetral axis
    TotBA: total body acceleartion defined as the square root of the sum of squares of
           body acceleartion along the three axis

    The Z-axis is the anterior-posterior, and the X-axis is the dorsal-venetral axis,
    with the Y-axis being unused, other than as part of the total body accel

    The gravitational acceleration is retrieved from the overall accel by subtracting the
    high frequency component (BAap), leaving only the low frequency component, gravity

    The size of the median filter is not noted in the paper either, need to check with Tang
    """
    sos = butter(N=4, Wn=0.5, btype="high", output="sos")
    BAap = sosfiltfilt(sos, median_filter(df["Acc_Z"].to_numpy(dtype=float), size=3))
    BAdv = sosfiltfilt(sos, median_filter(df["Acc_X"].to_numpy(dtype=float), size=3))
    BAml = sosfiltfilt(sos, median_filter(df["Acc_Y"].to_numpy(dtype=float), size=3))

    GAap = median_filter(df["Acc_Z"].to_numpy(dtype=float), size=3) - BAap
    ACCdv = df["Acc_X"]
    GYRdv = df["Gyro_X"]
    TotBA = np.sqrt(BAap**2 + BAdv**2 + BAml**2)

    feature = pd.DataFrame(
        {"GAap": GAap, "ACCdv": ACCdv, "GYRdv": GYRdv, "TotBA": TotBA}
    )

    return feature


def createThresholds(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """
    df: FULL data frame of the data, returns the thresholds for binning

    The bins for GAap and ACCdv are, in principle, the range of the column subdivided into 12 parts
    The bins for GYRdv are set (0, +/- 50, +/- 100) regardless of the data
    The bins for TotBA are simply resting and non-resting

    Note: there are a couple of ways of finding the threshold value for a bimodal distribution (which is how
    we treat log(TotBA)). Since I cannot say for certain if the distribution is bimodal gaussian, I cannot say
    use the mixture model, so K means to cluster around two centroids and setting the threshold value to be half
    the value between them will do for now. TODO: ask Tang about how his team does this.
    """
    (GAapMax, GAapMin) = (df["GAap"].max(), df["GAap"].min())
    (ACCdvMax, ACCdvMin) = (df["ACCdv"].max(), df["ACCdv"].min())

    GAapThresholds = np.linspace(GAapMin, GAapMax, num=13)
    ACCdvThresholds = np.linspace(ACCdvMin, ACCdvMax, num=13)
    GYRdvThresholds = np.array([-100, -50, 0, 50, 100])

    kmeans = KMeans(n_clusters=2, random_state=0, n_init="auto").fit(
        pd.DataFrame(np.log(df["TotBA"]))
    )
    a, b = kmeans.cluster_centers_
    TotBAThreshold = np.array([a, (a + b) / 2, b])

    return {
        "GAap": GAapThresholds,
        "ACCdv": ACCdvThresholds,
        "GYRdv": GYRdvThresholds,
        "TotBA": TotBAThreshold,
    }


def binPartitions(
    df: pd.DataFrame, thresholds: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Calculate number of entries in each bin
    """
    bins: Dict[str, np.ndarray] = {}
    for k, v in thresholds.items():
        bins[k] = np.digitize(np.ravel(df[k]), np.ravel(v))

    return bins


def labelsFromThresholds(thresholds: np.ndarray):
    labels = []
    t = np.asarray(thresholds, dtype=float).ravel()
    labels.append(f"(-∞, {t[0]:.2f}]")
    for i in range(1, len(t)):
        labels.append(f"({t[i-1]:.2f}, {t[i]:.2f}]")
    return labels


def vizHistogram(histograms: Dict[str, np.ndarray], thresholds: Dict[str, np.ndarray]):
    # these histograms are a little ugly, need to fix
    for k, v in histograms.items():
        t = thresholds[k]
        num_bins = len(t)
        counts = np.bincount(v, minlength=num_bins + 1)[1:]
        labels = labelsFromThresholds(t)
        plt.figure(figsize=(7, 4))
        plt.bar(range(1, num_bins + 1), counts, width=0.8)
        plt.xlabel("Bin index")
        plt.xticks(range(num_bins), labels, rotation=45, ha="right")
        plt.ylabel("Count")
        plt.title(f"Histogram for {k}")
        plt.xticks(range(1, num_bins + 1))
        plt.savefig(f"{k}.png")
        plt.close()


def partitionFullDf(df: pd.DataFrame) -> list[pd.DataFrame]:
    """
    Drop Command and Register fields, partition dataframe into seperate 300ms long signals, then vectorize into feature vector
    """
    bin_size = 60
    binned: list[pd.DataFrame] = [
        df.iloc[i : i + bin_size] for i in tqdm(range(0, len(df), bin_size))
    ]
    binned.pop()  # n % bin_size != 0 in most cases, so the last bin is removed so proper dimensionality is maintained
    return binned


def thresholdsToCenter(thresholds: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    centers: Dict[str, np.ndarray] = {}
    for k, v in thresholds.items():
        t = np.asarray(v, dtype=float)
        centers[k] = np.asarray([(t[i] + t[i + 1]) / 2 for i in range(len(t) - 1)])
        print(len(centers[k]))
    return centers


if __name__ == "__main__":
    # example usage
    imported_dfs = importCSVs(Path("./Data/unmoving_test/IMU/"))
    processed_dfs = [
        df.pipe(filterCSV)
        .pipe(packToDf)
        .pipe(timestampConversion)
        .pipe(getFeatureVector)
        for df in imported_dfs
    ]
    thresholds = createThresholds(processed_dfs[0])  # global thresholds
    print(thresholdsToCenter(thresholds))
    print(len(thresholdsToCenter(thresholds)))
    partitions = partitionFullDf(processed_dfs[0])  # list of 300 ms partitions
    digitizedPartitions = [
        binPartitions(p, thresholds) for p in tqdm(partitions)
    ]  # distributions
    print(thresholds)
    print(digitizedPartitions[0])
