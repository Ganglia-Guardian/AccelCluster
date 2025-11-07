import os
from pathlib import Path
import shlex
import subprocess
import types

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.animation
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
    Split video into individual jpg frames to make processing easier, I don't think this is strictly necessary

    time intensive, do not repeat if able
    """
    path_str = str(video.resolve())
    output_path /= f"{video.with_suffix("").name}_Frames"
    output_path.mkdir(parents=True, exist_ok=True)
    ffmpeg_command = f"ffmpeg -i {path_str} {str(output_path.resolve())}/frame%03d.jpg"
    subprocess.run(shlex.split(ffmpeg_command))

def overlayOnFrames(df: pd.DataFrame, frames: list[Path], out : Path):
    """ 
    Standard MatplotLib FuncAnimation to create graph and stitch together into video
    """
    img = plt.imread(frames[0])
    fig, ax = plt.subplots()
    im = ax.imshow(img) 
    ax.set_axis_off()
    
    width, height, margin = 0.50, 0.28, 0.03
    inset_bounds = (1 - width - margin, margin, width, height)

    inset = ax.inset_axes(inset_bounds, transform=ax.transAxes)
    inset.set_facecolor("none")
    inset.patch.set_alpha(0)   
    inset.set_xticks([]); inset.set_yticks([]) 
    inset.spines[:].set_visible(True)      
    (line, ) = inset.plot([],[])

    total = len(frames)
    pbar = tqdm(total=total, desc="Saving")
    def progress(frame, total_frames):
        pbar.n = frame + 1
        pbar.refresh()

    def init(): 
        line.set_data([],[])
        im.set_array(img)
        return im, line
    def update(i):
        img = mpimg.imread(frames[i])
        im.set_array(img)
        slice = df.iloc[max(0, (i-10)*20):((i+1)*20)]
        line.set_data(slice["Timestamp"], slice["Acc_X"])
        inset.relim()
        inset.autoscale_view()
        return im, line

    anim = matplotlib.animation.FuncAnimation(
        fig, update,
        init_func=init,
        frames=len(frames),
        interval=100, 
        blit=True
    )
    anim.save(out, 
              fps = 10,
              progress_callback=progress,
              dpi=200
              )


if __name__ == "__main__": 
    #example usage
    imported_dfs = importCSVs(Path("./Data"))
    processed_dfs = [df
                     .pipe(filterCSV)
                     .pipe(packToDf)
                     .pipe(timestampConversion) 
                     for df in imported_dfs]
    #preprocessForOverlay(Path("./Data/gh_2025-05-23T12_08_48.avi"))
    splitToFrames(Path("./Data/test_copy_gh_2025-05-23T12_08_48.avi"))
    frames = list(Path("./Data/test_copy_gh_2025-05-23T12_08_48_Frames").glob('**/*.jpg'))
    overlayOnFrames(processed_dfs[0], frames, Path("./Data/out.mp4"))


