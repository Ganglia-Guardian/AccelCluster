import subprocess
from pathlib import Path
from sklearn.cluster import AffinityPropagation
import numpy as np
import shlex
import pandas as pd
from typing import Dict


def getLabelsWithTimes(
    model: AffinityPropagation,
    digitizedPartitions: list[tuple[float, float, Dict[str, np.ndarray]]],
) -> pd.DataFrame:
    labels = model.labels_
    labelsWithTimes = pd.DataFrame(
        {
            "startTime": [x[0] for x in digitizedPartitions],
            "endTime": [x[1] for x in digitizedPartitions],
            "clusterLabel": labels,
        }
    )

    return labelsWithTimes


def cutToLabels(df: pd.DataFrame) -> list[pd.DataFrame]:
    """
    Take the list of the label, start and end time and return a list of dataframes, of unique clusters
    """
    splitDataFrames = []
    for label in df["clusterLabel"].unique():
        splitDataFrames.append(df["clusterLabel" == label])
    return splitDataFrames


def classToVideo(df: pd.DataFrame, fullVideo: Path, out_dir: Path = Path(".")) -> Path:
    """
    Cut the ranges in df (startTime/endTime) out of fullVideo, then concatenate
    them into one output video for the class label in df["clusterLabel"][0].

    Expects startTime/endTime strings like "HH:MM:SS" or "HH:MM:SS.mmm".
    """
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    fullVideo = fullVideo.resolve()
    label = df["clusterLabel"].iloc[0]

    seg_paths: list[Path] = []

    for i, (start, end) in enumerate(zip(df["startTime"], df["endTime"])):
        seg = out_dir / f"seg{label}_{i:04d}.mp4"
        seg_paths.append(seg)

        cmd = (
            f"ffmpeg -y "
            f"-ss {start} -to {end} "
            f"-i {shlex.quote(str(fullVideo))} "
            f"-c copy {shlex.quote(str(seg))}"
        )
        subprocess.run(cmd, shell=True, check=True)

    concat_list = out_dir / f"concat_{label}.txt"
    with concat_list.open("w", encoding="utf-8") as f:
        for p in seg_paths:
            f.write(f"file '{p.as_posix()}'\n")

    out_video = out_dir / f"cluster_{label}.mp4"
    cmd_concat = (
        f"ffmpeg -y -f concat -safe 0 "
        f"-i {shlex.quote(str(concat_list))} "
        f"-c copy {shlex.quote(str(out_video))}"
    )
    subprocess.run(cmd_concat, shell=True, check=True)

    return out_video
