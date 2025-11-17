import types
from pathlib import Path
import pandas as pd
from collections.abc import Iterator
from tqdm import tqdm
def importCSVs(data_path: Path) -> Iterator[pd.DataFrame]:
    """
    Import Ragged CSVs as dataframes
    """
    csvs = data_path.glob('**/*.csv')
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
    filtered = df[df['RegisterAddress'].isin([34,35,37])] 
    assert isinstance(filtered, pd.DataFrame), "filtered is not a dataframe"
    return filtered

def packToDf(reg_df: pd.DataFrame) -> pd.DataFrame:
    """
    Take the raw register dataframe and pack into a quantitatively meaningful physical dataframe. 


    Note: lots of magic numbers, I can't source what each field means outside of the matlab code, Also
    the data in registers 35 and 37 appears to be meaningful to only different experiments
    """
    reg34 = reg_df[reg_df['RegisterAddress'] == 34]
    reg34.columns = ["Command", "RegisterAddress", "Timestamp", 
                     "Acc_X", "Acc_Y", "Acc_Z",
                     "Gyro_X", "Gyro_Y", "Gyro_Z", 
                     "Mag_X", "Mag_Y", "Mag_Z", 
                     "MotionCounter"]

    reg35 = reg_df[reg_df['RegisterAddress'] == 35]
    reg37 = reg_df[reg_df['RegisterAddress'] == 37]
    assert isinstance(reg34, pd.DataFrame), "expected data frame return"
    return reg34

def timestampConversion(df: pd.DataFrame) -> pd.DataFrame: 
    """
    Center the time stamp column to start at 0
    """
    df = df.dropna()
    df["Timestamp"] = (df["Timestamp"] - df["Timestamp"].min())
    return df

def getFeatureVector(df: pd.DataFrame) -> pd.DataFrame:
    """
    From the 9 IMU values extract the following

    GAap : Gravitational Acceleration along the anterior posterior axis
    ACCdv: Raw Acceleration along the dorsal venetral axis 
    GYRdv: Gyro value along the dorsal venetral axis
    TotBA: total body acceleartion defined as the square root of the sum of squares of body acceleartion along the three axis

    The Z-axis is the anterior-posterior, and the X-axis is the dorsal-venetral axis, with the Y-axis being unused
    """


def binDataframes(df: pd.DataFrame) -> list[pd.DataFrame]:
    """
    Drop Command and Register fields, partition dataframe into seperate 300ms long signals, then vectorize into feature vector
    """
    bin_size = 60
    df = df.drop(["Command","MotionCounter", "RegisterAddress"], axis=1)
    binned: list[pd.DataFrame] = [df.iloc[i:i + bin_size].stack()
                                    for i in tqdm(range(0, len(df), bin_size))]
    print(binned[0].axes[0][0:12])
    return binned

if __name__ == "__main__": 
    #example usage
    imported_dfs = importCSVs(Path("./Data/IMU"))
    processed_dfs = [df
                     .pipe(filterCSV)
                     .pipe(packToDf)
                     .pipe(timestampConversion)
                     .pipe(binDataframes)
                     for df in imported_dfs]

    # times = processed_dfs[0][0][["Timestamp"]].diff().mean()
    # print(f"average incremement: {times}")
    # print(f"CSVs processed: {len(processed_dfs)}")
    # print("Head of the first bin: \n", processed_dfs[0][0].head())

