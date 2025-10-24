import os
from pathlib import Path
import shlex
import subprocess
import types

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ImportCSV import *

def processForOverlay(video: Path):
    """
    Partition the video down to 30 minutes and downsample fps of video

    Note: maybe there's a better way to do it than to make a call to FFMPEG but its what i know and its what works :P
    """    
    path_str = str(video.resolve())
    output_str = f"copy_{path_str}"
    
    ffmpeg_command = f"ffmpeg -i {path_str} -ss 00:00:00 -to 00:10:00 -filter:v fps=10 -c copy {output_str}"
    subprocess.run(shlex.split(ffmpeg_command))

    #check that the file exists
    output_path = Path(output_str)
    assert output_path.exists()



def overlayOnVideo(df: pd.DataFrame, video: Path):
    """
    Want to verify that the IMU and video are on the same track, overlaying the arrows of the IMU on the video itself would do the trick I think
     
    """
    # The video is at 30fps for 4 hours, thats 432000 frames
    # the IMU is sampled at 200hz, so the frequency ratio rounds to 7 -> between every frame of the video there are 7 IMU entries 
    # down sample the video to 20fps, and the IMU to 100hz for faster processing and cleaner work 



if __name__ == "__main__": 
    #example usage
    imported_dfs = importCSVs(Path("./Data"))
    processed_dfs = [df
                     .pipe(filterCSV)
                     .pipe(packToDf)
                     .pipe(timestampConversion) 
                     .pipe(binDataframes)
                     for df in imported_dfs]

    print(processed_dfs) 
