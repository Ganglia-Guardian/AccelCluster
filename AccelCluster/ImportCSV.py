#Want to import the CSVs and process into meaningful struct data.

import types
from pathlib import Path
import pandas as pd

def importCSVs(data: Path) -> list[pd.DataFrame]:
    csvs = data.glob('**/*.csv')
    imported_dfs = []
    for f in csvs:
       imported_dfs.append(pd.read_csv(f))
    return imported_dfs


if __name__ == "__main__": 
    print(importCSVs(Path("../")))


