import os
from pathlib import Path
import shlex
import subprocess
import types

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ImportCSV import *

def preprocessForOverlay(video: Path) -> Path:
    """
    Partition the video down to 30 minutes and downsample fps of video

    Note: maybe there's a better way to do it than to make a call to FFMPEG but its what i know and its what works :P
    """    
    path_str = str(video.resolve())
    output_path = video.with_name(f"test_copy_{video.name}")
    
    ffmpeg_command = f"ffmpeg -i {path_str} -ss 00:00:00 -to 00:30:00 -vf \"fps=10\" {str(output_path.resolve())}"
    subprocess.run(shlex.split(ffmpeg_command))

    #check that the file exists
    assert output_path.exists()

    return output_path

def splitToFrames(video: Path, output_path: Path = Path("./Data/")):
    """
    Split video into individual jpg frames to make processing easier

    time intensive, do not repeat if able
    """
    path_str = str(video.resolve())
    output_path /= f"{video.with_suffix("").name}_Frames"
    output_path.mkdir(parents=True, exist_ok=True)
    ffmpeg_command = f"ffmpeg -i {path_str} -r 1/1 {str(output_path.resolve())}/frame%03d.jpg"
    subprocess.run(shlex.split(ffmpeg_command))

def overlayOnFrames(df: pd.DataFrame, video: Path):
    """
    Want to verify that the IMU and video are on the same track, overlaying the arrows of the IMU on the video itself would do the trick I think
     
    """
    # The video is at 30fps for 4 hours, thats 432000 frames
    # the IMU is sampled at 200hz, so the frequency ratio rounds to 7 -> between every frame of the video there are 7 IMU entries 

    # when the video is downsampled to 10hz, the frequency ratio between the video and the IMU is 20 -> between every frame of the video tehre are 20 IMU entries
    


if __name__ == "__main__": 
    #example usage
    # imported_dfs = importCSVs(Path("./Data"))
    # processed_dfs = [df
    #                  .pipe(filterCSV)
    #                  .pipe(packToDf)
    #                  .pipe(timestampConversion) 
    #                  .pipe(binDataframes)
    #                  for df in imported_dfs]
    #preprocessForOverlay(Path("./Data/gh_2025-05-23T12_08_48.avi"))
    splitToFrames(Path("./Data/test_copy_gh_2025-05-23T12_08_48.avi"))


