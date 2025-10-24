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

    Note: This doesn't look right, dividing by billion is a little absurd,
    there's a decent chance that I am dividing the wrong thing but I kind of doubt it as there
    is *no* other column in the CSV that woudl be even reasonable to divide by that number
    """
    df = df.dropna()
    # I'm going to make a descicion here and say move forward without dividing. The timesteps
    # in the raw files are ~ 0.005s apart, as expected if the units were seconds, further the final number
    # in the Timestamp column comes out to a little under 4 hours, which is almost exactly what we expect
    # df["Timestamp"] = (df["Timestamp"] - df["Timestamp"].min())/1e9

    df["Timestamp"] = (df["Timestamp"] - df["Timestamp"].min())
    return df
def binDataframes(df: pd.DataFrame) -> list[pd.DataFrame]:
    """
    partition dataframe into seperate 300ms long signals
    """
    bin_size = 60
    binned: list[pd.DataFrame] = [df.iloc[i:i + bin_size]
                                    for i in tqdm(range(0, len(df), bin_size))]
    return binned

if __name__ == "__main__": 
    #example usage
    imported_dfs = importCSVs(Path("./Data"))
    processed_dfs = [df
                     .pipe(filterCSV)
                     .pipe(packToDf)
                     .pipe(timestampConversion)
                     .pipe(binDataframes)
                     for df in imported_dfs]
    times = processed_dfs[0][0][["Timestamp"]].diff().mean()
    print(f"average incremement: {times}")
    print(f"CSVs processed: {len(processed_dfs)}")
    print("Head of the first bin: \n", processed_dfs[0][0].head())

