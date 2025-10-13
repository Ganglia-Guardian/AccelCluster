import types
from pathlib import Path
import pandas as pd
from collections.abc import Iterator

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
    return df[df['RegisterAddress'].isin([34,35,37])]

def packToDf(reg_df: pd.DataFrame) -> pd.DataFrame:
    """
    Take the raw register dataframe and pack into a quantitatively meaningful physical dataframe. 


    Note: lots of magic numbers, I can't source what each field means outside of the matlab code, Also
    the data in registers 35 and 37 appears to be meaningful to only different experiments
    """
    reg34 = reg_df[reg_df['RegisterAddress'] == 34]
    reg34.columns = ["Command", "RegisterAddress", "TimeStamp", 
                     "Acc_X", "Acc_Y", "Acc_Z",
                     "Gyro_X", "Gyro_Y", "Gyro_Z", 
                     "Mag_X", "Mag_Y", "Mag_Z", 
                     "MotionCounter"]

    reg35 = reg_df[reg_df['RegisterAddress'] == 35]
    reg37 = reg_df[reg_df['RegisterAddress'] == 37]

    return reg34


if __name__ == "__main__": 

    #example usage
    imported_dfs = importCSVs(Path("./Data"))
    processed_dfs = [df.pipe(filterCSV).pipe(packToDf) for df in imported_dfs]
    print(processed_dfs)