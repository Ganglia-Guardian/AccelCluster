import subprocess
from pathlib import Path
from sklearn.cluster import AffinityPropagation
import numpy as np
import shlex
import pandas as pd
from typing import Dict
import argparse
import pickle

from importCSV import (
    importCSVs,
    filterCSV,
    packToDf,
    timestampConversion,
    getFeatureVector,
    createThresholds,
    partitionFullDf,
    binPartitions,
)


def getLabelsWithTimes(
    model: AffinityPropagation,
    digitizedPartitions: list[tuple[float, float, Dict[str, np.ndarray]]],
) -> pd.DataFrame:
    labels = model.labels_
    if len(labels) != len(digitizedPartitions):
        n = min(len(labels), len(digitizedPartitions))
        print(
            f"Label/partition length mismatch ({len(labels)} vs {len(digitizedPartitions)}); "
            f"truncating to {n}."
        )
        labels = labels[:n]
        digitizedPartitions = digitizedPartitions[:n]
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
        splitDataFrames.append(df[df["clusterLabel"] == label])
    return splitDataFrames


def classToVideo(df: pd.DataFrame, fullVideo: Path, out_dir: Path = Path(".")) -> Path:
    """
    Cut the ranges in df (startTime/endTime) out of fullVideo, then concatenate
    them into one output video for the class label in df["clusterLabel"][0].

    Expects startTime/endTime strings like "HH:MM:SS" or "HH:MM:SS.mmm".
    """
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    segments_dir = out_dir / "segments"
    segments_dir.mkdir(parents=True, exist_ok=True)

    fullVideo = fullVideo.resolve()
    label = df["clusterLabel"].iloc[0]

    seg_paths: list[Path] = []

    for i, (start, end) in enumerate(zip(df["startTime"], df["endTime"])):
        seg = segments_dir / f"seg{label}_{i:04d}.mp4"
        seg_paths.append(seg)

        cmd = (
            f"ffmpeg -y "
            f"-ss {start} -to {end} "
            f"-i {shlex.quote(str(fullVideo))} "
            f"-c copy {shlex.quote(str(seg))}"
        )
        subprocess.run(cmd, shell=True, check=True)

    concat_list = segments_dir / f"concat_{label}.txt"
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


def _format_seconds(value: float) -> str:
    hours = int(value // 3600)
    minutes = int((value % 3600) // 60)
    seconds = value % 60
    return f"{hours:02d}:{minutes:02d}:{seconds:06.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stitch cluster-based highlight videos from a saved model."
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("model.pkl"),
        help="Path to the saved AffinityPropagation model.",
    )
    parser.add_argument(
        "--imu-dir",
        type=Path,
        default=Path("./Data/IMU"),
        help="Directory containing IMU CSVs used for clustering.",
    )
    parser.add_argument(
        "--video",
        type=Path,
        required=True,
        help="Full input video to segment and stitch.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("./video_output"),
        help="Output directory for stitched videos and intermediate segments.",
    )
    args = parser.parse_args()

    with args.model_path.open("rb") as f:
        model = pickle.load(f)

    imu_iter = importCSVs(args.imu_dir)
    try:
        raw_df = next(imu_iter)
    except StopIteration as exc:
        raise FileNotFoundError(f"No CSV files found in {args.imu_dir}") from exc

    processed_df = (
        raw_df.pipe(filterCSV)
        .pipe(packToDf)
        .pipe(timestampConversion)
        .pipe(getFeatureVector)
    )
    thresholds = createThresholds(processed_df)
    partitions = partitionFullDf(processed_df)
    digitized_partitions = [binPartitions(p, thresholds) for p in partitions]

    labels_with_times = getLabelsWithTimes(model, digitized_partitions)
    labels_with_times = labels_with_times.copy()
    labels_with_times["startTime"] = labels_with_times["startTime"].apply(
        _format_seconds
    )
    labels_with_times["endTime"] = labels_with_times["endTime"].apply(_format_seconds)

    label_groups = cutToLabels(labels_with_times)
    for label_df in label_groups:
        classToVideo(label_df, args.video, out_dir=args.out_dir)

#uv run src/clusterToVideo.py --imu-dir=./Data/still_test/ --video=./Data/test_copy_gh_2025-09-15T08_33_43.avi
if __name__ == "__main__":
    main()
