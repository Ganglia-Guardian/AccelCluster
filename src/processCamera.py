import types
import os
import subprocess
import shlex
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path 
from ImportCSV import *

def processForOverlay(video: Path):
    """
    Partition the video down to 30 minutes and downsample frequency

    Note: maybe there's a better way to do it than to make a call to FFMPEG but its what i know and its what works :P
    """    


def overlayOnVideo(df: pd.DataFrame, video: Path):
    """
    Want to verify that the IMU and video are on the same track, overlaying the arrows of the IMU on the video itself would do the trick I think
     
    """
    cap = cv2.VideoCapture(video.absolute)
    # The video is at 30fps for 4 hours, thats 432000 frames
    # the IMU is sampled at 200hz, so the frequency ratio rounds to 7 -> between every frame of the video there are 7 IMU entries 
    # down sample the video to 20fps, and the IMU to 100hz for faster processing and cleaner work 
    frames = int(cap.get(cv2.cv.CV_CAP_PROP_FRAME_COUNT))



if __name__ == "__main__": 
    #example usage
    imported_dfs = importCSVs(Path("./Data"))
    processed_dfs = [df
                     .pipe(filterCSV)
                     .pipe(packToDf)
                     .pipe(timestampConversion) 
                     for df in imported_dfs]

    print(processed_dfs) 