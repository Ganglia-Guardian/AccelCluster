"""Map cluster-labelled IMU bins onto source video frame ranges.

The timestamps in Cluster_detail_results.csv are NOT wall-clock seconds. stitched.py
(continue_timestamps) replaces every folder's real timestamps after the first with a
synthetic ramp `start + i*increment` over row index, so the clock runs at a different
rate per folder -- week10 spans 1799.6 "s" for a 1800 s video, week11 spans 2106.7.
Subtracting a t0 and multiplying by fps would drift by minutes.

So we never do clock arithmetic. Register 37 of the Harp stream is the camera pulse,
one per exposed frame, and it lives on the same distorted clock as the cluster
timestamps. Counting pulses at-or-before t yields the frame index directly, and
counting is invariant under any monotonic distortion of the clock, so the stretch
cancels exactly. This is also what the MATLAB did (Cluster2MotionJT2 cumulatively
counts pulses); we just do it without materialising 324k JPEGs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pathlib import Path

PULSE_REGISTER = 37
FOLDER_COLUMN = "13"

# The clustering pipeline bins 60 motion samples at 200 Hz (VPAPPAxes.m: winVectors = 60).
WIN_SAMPLES = 60
MOTION_HZ = 200.0
BIN_SECONDS = WIN_SAMPLES / MOTION_HZ  # 0.3 s of *real* time, regardless of clock stretch


@dataclass
class Segment:
    folder: str
    cluster: int
    start: int  # inclusive, 0-based source frame
    end: int  # exclusive

    @property
    def n_frames(self) -> int:
        return self.end - self.start


def load_pulses(harp_csv) -> dict[str, np.ndarray]:
    """Return sorted camera-pulse timestamps per folder, on the cluster CSV's clock."""
    df = pd.read_csv(
        harp_csv,
        usecols=["RegisterAddress", "Timestamp", FOLDER_COLUMN],
        low_memory=False,
    )
    pulses = df[df["RegisterAddress"] == PULSE_REGISTER]
    if pulses.empty:
        raise ValueError(f"No register-{PULSE_REGISTER} (camera pulse) rows in {harp_csv}")

    out: dict[str, np.ndarray] = {}
    for folder, group in pulses.groupby(FOLDER_COLUMN):
        out[str(folder)] = np.sort(group["Timestamp"].to_numpy(dtype=float))
    return out

def extract_timestamp(root_path, csv_pattern="blackfly*.csv") -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """
    Goes through each subfolder of root_path.

    If a folder contains a CSV matching csv_pattern:
        - Reads it with header=None.
        - Uses the first column as timestamps.
        - Takes every 4th timestamp.
        - For every folder after the first, shifts timestamps so they occur
          immediately after the previous folder's timestamps.

    Returns
    -------
    all_timestamps : np.ndarray
        Concatenated timestamps from every folder.

    folder_to_ts : dict[str, np.ndarray]
        Mapping from folder name to its shifted timestamps.
    """

    root = Path(root_path)

    folder_to_ts = {}
    all_ts = []
    folder_names = []

    previous_end = None

    # Iterate through subfolders in alphabetical order
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):

        matches = sorted(folder.glob(csv_pattern))
        if not matches:
            continue

        csv_file = matches[0]

        df = pd.read_csv(csv_file, header=None)

        if df.shape[1] < 1:
            continue

        timestamps = df.iloc[:, 0].to_numpy()[::4]

        if len(timestamps) == 0:
            continue

        # Shift timestamps after the first folder
        if previous_end is not None:
            if len(timestamps) > 1:
                dt = timestamps[1] - timestamps[0]
            else:
                dt = 0

            shift = previous_end + dt - timestamps[0]
            timestamps = timestamps + shift

        folder_to_ts[folder.name] = timestamps
        all_ts.append(timestamps)

        folder_names.extend([folder.name] * len(timestamps))

        previous_end = timestamps[-1]

    if all_ts:
        all_timestamps = np.concatenate(all_ts)
    else:
        all_timestamps = np.array([])

    folder_names = np.array(folder_names, dtype=object)
    return folder_names, all_timestamps, folder_to_ts

def load_bins(cluster_csv, cluster_col, folders_column, all_timestamps) -> pd.DataFrame:
    df = pd.read_csv(cluster_csv)

    if all_timestamps is not None:
        df["Timestamp"] = all_timestamps[:df.shape[0]]
    if folders_column is not None:
        df["Folder_Name"] = folders_column[:df.shape[0]]

    missing = {cluster_col, "Timestamp", "Folder_Name"} - set(df.columns)
    if missing:
        raise ValueError(f"{cluster_csv} is missing column(s): {sorted(missing)}")
    df["Folder_Name"] = df["Folder_Name"].astype(str)
    return df


def build_segments(
    bins: pd.DataFrame,
    pulses: dict[str, np.ndarray],
    src_fps: float,
    pad_frames: int = 0,
    clusters: set[int] | None = None,
    folders: set[str] | None = None,
    frame_counts: dict[str, int] | None = None,
    cluster_col: str = None
) -> tuple[list[Segment], dict]:
    """Convert cluster bins into per-folder source frame ranges.

    Each bin is one 0.3 s window and is emitted exactly once -- the MATLAB's
    `step = ceil(winsize/motionfreq*framerateori)` re-sampled every 9 motion samples
    (45 ms) inside a 300 ms bin, so each bin produced ~6.7 near-identical overlapping
    clips. That oversampling is dropped here.
    """
    nominal = max(1, int(round(BIN_SECONDS * src_fps)))  # 9 frames at 30 fps
    segments: list[Segment] = []
    stats: dict = {"folders": {}, "nominal_frames_per_bin": nominal}

    for folder, group in bins.groupby("Folder_Name"):
        folder = str(folder)
        if folders and folder not in folders:
            continue
        if folder not in pulses:
            raise KeyError(
                f"Folder {folder!r} appears in the cluster CSV but has no camera pulses "
                f"in the Harp data. Known folders: {sorted(pulses)}"
            )

        pulse_ts = pulses[folder]
        n_pulses = len(pulse_ts)
        limit = frame_counts.get(folder, n_pulses) if frame_counts else n_pulses

        group = group.sort_values("Timestamp")
        t = group["Timestamp"].to_numpy(dtype=float)
        cluster_ids = group[cluster_col].to_numpy(dtype=int)

        # Pulse k (0-based) is source frame k. Count pulses at-or-before the bin start.
        start = np.searchsorted(pulse_ts, t, side="right") - 1
        start = np.clip(start, 0, limit - 1)

        # A bin ends where the next one begins; bins tile the recording. Fall back to the
        # nominal 0.3 s width at the tail and across gaps (dropped/NA bins).
        end = np.empty_like(start)
        end[:-1] = start[1:]
        end[-1] = start[-1] + nominal
        span = end - start
        gap = (span <= 0) | (span > 2 * nominal)
        end = np.where(gap, start + nominal, end)

        stats["folders"][folder] = {
            "bins": int(len(t)),
            "pulses": int(n_pulses),
            "frames_used": int(limit),
            "span_median": float(np.median(span[~gap])) if (~gap).any() else float("nan"),
            "gaps": int(gap.sum()),
            "first_frame": int(start[0]),
            "last_frame": int(end[-1]),
        }

        if pad_frames:
            start = start - pad_frames
            end = end + pad_frames
        start = np.clip(start, 0, limit)
        end = np.clip(end, 0, limit)

        keep = end > start
        if clusters is not None:
            keep &= np.isin(cluster_ids, list(clusters))

        for s, e, c in zip(start[keep], end[keep], cluster_ids[keep]):
            segments.append(Segment(folder, int(c), int(s), int(e)))

    return merge_runs(segments), stats


def merge_runs(segments: list[Segment]) -> list[Segment]:
    """Collapse consecutive same-cluster bins into single runs.

    83% of runs are a single bin, but merging keeps the segment table honest and makes
    the dry-run report readable.
    """
    merged: list[Segment] = []
    for seg in sorted(segments, key=lambda s: (s.folder, s.start, s.cluster)):
        prev = merged[-1] if merged else None
        if (
            prev
            and prev.folder == seg.folder
            and prev.cluster == seg.cluster
            and seg.start <= prev.end
        ):
            prev.end = max(prev.end, seg.end)
        else:
            merged.append(Segment(seg.folder, seg.cluster, seg.start, seg.end))
    return merged


def build_masks(
    segments: list[Segment], folder: str, n_frames: int
) -> dict[int, np.ndarray]:
    """Per-cluster boolean frame masks for one folder, for the routing pass."""
    masks: dict[int, np.ndarray] = {}
    for seg in segments:
        if seg.folder != folder:
            continue
        mask = masks.get(seg.cluster)
        if mask is None:
            mask = masks[seg.cluster] = np.zeros(n_frames, dtype=bool)
        mask[seg.start : min(seg.end, n_frames)] = True
    return masks


def segments_to_frame(segments: list[Segment], src_fps: float) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "folder": s.folder,
                "cluster": s.cluster,
                "start_frame": s.start,
                "end_frame": s.end,
                "n_frames": s.n_frames,
                "start_sec": round(s.start / src_fps, 4),
                "duration_sec": round(s.n_frames / src_fps, 4),
            }
            for s in segments
        ]
    )
