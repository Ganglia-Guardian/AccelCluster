import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from importCSV import (  # noqa: E402
    importCSVsWithPaths,
    filterCSV,
    packToDf,
    timestampConversion,
    getFeatureVector,
    createThresholds,
    partitionFullDf,
    binPartitions,
)
from clustering import computeSimilarities, cluster  # noqa: E402
from clusterToVideo import (  # noqa: E402
    getLabelsWithTimes,
    cutToLabels,
    classToVideo,
    _format_seconds,
)


def _create_experiment_dir(base: Path) -> Path:
    base.mkdir(parents=True, exist_ok=True)

    existing_numbers: list[int] = []
    for child in base.iterdir():
        if not child.is_dir():
            continue
        name = child.name
        if not name.startswith("experiment_"):
            continue
        suffix = name.removeprefix("experiment_")
        if suffix.isdigit():
            existing_numbers.append(int(suffix))

    next_number = max(existing_numbers, default=0) + 1
    experiment_dir = base / f"experiment_{next_number:03d}"
    experiment_dir.mkdir(parents=True, exist_ok=False)
    return experiment_dir


def _ensure_output_dirs(base: Path) -> dict[str, Path]:
    experiment_dir = _create_experiment_dir(base)
    outputs = {
        "base": experiment_dir,
        "models": experiment_dir / "models",
        "similarities": experiment_dir / "similarities",
        "labels": experiment_dir / "labels",
        "videos": experiment_dir / "videos",
    }
    for path in outputs.values():
        path.mkdir(parents=True, exist_ok=True)
    return outputs

def _preprocess_csvs(imu_dir_generator: Path):
    for path, raw_df in imu_dir_generator:
        dataset_id = path.stem

        processed_df = (
            raw_df.pipe(filterCSV)
            .pipe(packToDf)
            .pipe(timestampConversion)
            .pipe(getFeatureVector)
        )
        # processed_df = processed_df[processed_df["Timestamp"] < 1800].pipe(getFeatureVector)
        thresholds = createThresholds(processed_df)
        partitions = partitionFullDf(processed_df)
        
        for p in partitions:
            yield binPartitions(p, thresholds)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the AccelCluster pipeline.")
    parser.add_argument(
        "--imu-dir",
        type=Path,
        default=Path("./Data"),
        help="Directory containing IMU CSVs used for clustering.",
    )
    parser.add_argument(
        "--imu-file",
        type=Path,
        default=None,
        help="Optional path to a single IMU CSV to process (overrides --imu-dir).",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Optional input video to segment and stitch by cluster.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("./outputs"),
        help="Base output directory for pipeline artifacts.",
    )
    parser.add_argument(
        "--similarity-matrix",
        type=Path,
        default=None,
        help="Optional path to a precomputed similarity matrix CSV to use instead of recomputing similarities.",
    )
    args = parser.parse_args()

    outputs = _ensure_output_dirs(args.out_dir.resolve())
    print(f"Writing outputs to {outputs['base']}")

    if args.imu_file is not None:
        csv_path = args.imu_file.resolve()
        if not csv_path.exists():
            raise FileNotFoundError(f"IMU file not found: {csv_path}")
        if csv_path.name.endswith(".metadata.csv"):
            raise ValueError(f"Refusing metadata CSV: {csv_path}")
        imu_dir = csv_path.parent
        imu_iter = importCSVsWithPaths(imu_dir)
        try:
            raw_df = next(df for path, df in imu_iter if path.resolve() == csv_path)
        except StopIteration as exc:
            raise FileNotFoundError(f"IMU file did not parse as a valid dataset: {csv_path}") from exc
    else:
        imu_iter = importCSVsWithPaths(args.imu_dir)
        digitized_partitions = list(_preprocess_csvs(imu_iter))
        if not digitized_partitions:
            raise FileNotFoundError(f"No CSV files found in {args.imu_dir}") from exc
        
    dataset_id = args.imu_file.stem if args.imu_file is not None else args.imu_dir.stem

    if args.similarity_matrix is not None:
        similarity_path = args.similarity_matrix.resolve()
        if not similarity_path.exists():
            raise FileNotFoundError(f"Similarity matrix not found: {similarity_path}")
        similarities = np.genfromtxt(similarity_path, delimiter=",")
        if similarities.ndim == 1:
            similarities = np.atleast_2d(similarities)
        if similarities.ndim != 2 or similarities.shape[0] != similarities.shape[1]:
            raise ValueError(
                f"Similarity matrix must be square, got shape {similarities.shape}"
            )
        expected_size = len(digitized_partitions)
        if similarities.shape[0] != expected_size:
            raise ValueError(
                "Similarity matrix shape does not match the number of partitions: "
                f"{similarities.shape[0]} != {expected_size}"
            )
        preference = None
    else:
        print(f"Partitions entering similarity calculation: {len(digitized_partitions)}")
        similarities, preference = computeSimilarities(
            digitized_partitions, return_preference=True
        )
        similarity_path = outputs["similarities"] / f"{dataset_id}_similarity.csv"
        similarity_path.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(similarity_path, similarities, delimiter=",")

    model_path = outputs["models"] / f"{dataset_id}_model.pkl"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model = cluster(similarities, model_path=model_path, preference=preference)

    labels_with_times = getLabelsWithTimes(model, digitized_partitions)
    labels_with_times = labels_with_times.copy()
    labels_with_times["startTimeFormatted"] = labels_with_times["startTime"].apply(
        _format_seconds
    )
    labels_with_times["endTimeFormatted"] = labels_with_times["endTime"].apply(
        _format_seconds
    )
    labels_path = outputs["labels"] / f"{dataset_id}_labels.csv"
    labels_with_times.to_csv(labels_path, index=False)

    if args.video is not None:
        video_path = args.video.resolve()
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        labels_for_video = labels_with_times.copy()
        labels_for_video["startTime"] = labels_for_video["startTimeFormatted"]
        labels_for_video["endTime"] = labels_for_video["endTimeFormatted"]

        video_out_dir = outputs["videos"] / dataset_id
        video_out_dir.mkdir(parents=True, exist_ok=True)
        label_groups = cutToLabels(labels_for_video)
        for label_df in label_groups:
            classToVideo(label_df, video_path, out_dir=video_out_dir)


if __name__ == "__main__":
    main()
