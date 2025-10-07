#Want to import the CSVs and process into meaningful struct data.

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
    Take the raw register dataframe and pack into a quantitatively meaningful physical dataframe

    Note: lots of magic numbers, I can't source what each field means outside of the matlab code
    """
    truncmotion_data = pd.DataFrame(columns=["truncmotion_data"])
    reg34 = reg_df[reg_df['RegisterAddress'] == 34]

    #suddenly rethinking my approach here, .copy() is probably just not that effecient, so I'll probably just label the columns in 
    #reg34, then return a tuple of reg34, reg35, and reg37
    acc_data = reg34.iloc[:, [4,5,6]].copy()
    acc_data.columns=["acc_x", "acc_y", "acc_z"]

    gyro_data = pd.DataFrame(columns=["gyro_x", "gyro_y", "gyro_z"])
    mag_data = pd.DataFrame(columns=["mag_x", "mag_y", "mag_z"])
    counter_time_data = pd.DataFrame(columns=["motion_time", "timestamp"])
    print(acc_data, gyro_data, mag_data, counter_time_data)
    return 
    #the other variables in the original matlab structg come from regs 35 and 37 I am unsure how they are indexed, leaving out for now


if __name__ == "__main__": 

    #example usage
    imported_dfs = importCSVs(Path("./Data"))
    processed_dfs = [df.pipe(filterCSV).pipe(packToDf) for df in imported_dfs]
    print(processed_dfs)