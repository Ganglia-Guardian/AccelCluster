"""
frame_to_video.py
-----------------
GPU/HPC-ready replacement for frametovideoJan26th22.m

Key improvements over the MATLAB original:
  - Checkpoint file: tracks completed clips so restarts pick up where they left off
  - Scratch directory: image frames staged to fast local storage before processing
  - Parallel rendering: joblib renders multiple clips simultaneously
  - Hardware encoding: uses FFmpeg NVENC (GPU) if available, falls back to CPU
  - Progress bars: tqdm shows per-cluster and per-clip progress

Usage
-----
    # Basic (auto-detects available cores/GPU)
    python frame_to_video.py --origin /path/to/experiment

    # Specify scratch dir (recommended on HPC)
    python frame_to_video.py --origin /path/to/experiment \\
                              --scratch $TMPDIR \\
                              --n-jobs 16

    # Resume after interruption (checkpoint is loaded automatically)
    python frame_to_video.py --origin /path/to/experiment --resume

    # Specific clusters only
    python frame_to_video.py --origin /path/to/experiment --clusters 3 7 12

SLURM array example (one node per cluster):
    #SBATCH --array=1-48
    python frame_to_video.py --origin /path/to/experiment \\
                              --clusters $SLURM_ARRAY_TASK_ID \\
                              --scratch $TMPDIR \\
                              --n-jobs 16

Dependencies
------------
    pip install scipy h5py numpy tqdm joblib
    # Optional: mat73 for complex v7.3 files
    pip install mat73
    # FFmpeg must be on PATH (for hardware encoding path)
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    class tqdm:  # minimal no-op shim
        def __init__(self, iterable=None, **kw): self._it = iterable or []
        def __iter__(self): return iter(self._it)
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def set_postfix(self, **kw): pass

try:
    from joblib import Parallel, delayed
    HAS_JOBLIB = True
except ImportError:
    HAS_JOBLIB = False

import cv2

# Project-local loader
from mat_loader import load_acc_trunc, load_session, get_cluster_count


# ── Constants matching original MATLAB defaults ──────────────────────────────

WIN_SIZE     = 60     # data points per motion window
MOTION_FREQ  = 200    # Hz
FRAMERATE_ORI = 30    # original camera framerate (fps)
OUTPUT_FPS    = 5     # exported video framerate
BEFORE_FRAME  = 1     # window multiples before event
AFTER_FRAME   = 1     # window multiples after event


# ── Checkpoint helpers ────────────────────────────────────────────────────────

class Checkpoint:
    """
    Simple JSON-backed checkpoint.
    Stores which (cluster, occurrence_index) pairs have been completed
    so the pipeline can resume after an interruption.
    """

    def __init__(self, path: Path):
        self.path = path
        self._done: set = set()
        if path.exists():
            with open(path) as f:
                data = json.load(f)
            self._done = {tuple(x) for x in data.get("done", [])}
            print(f"  Checkpoint loaded: {len(self._done)} clips already done")

    def is_done(self, cluster_id: int, clip_idx: int) -> bool:
        return (cluster_id, clip_idx) in self._done

    def mark_done(self, cluster_id: int, clip_idx: int):
        self._done.add((cluster_id, clip_idx))
        self._flush()

    def mark_cluster_done(self, cluster_id: int, n_clips: int):
        for i in range(n_clips):
            self._done.add((cluster_id, i))
        self._flush()

    def _flush(self):
        with open(self.path, "w") as f:
            json.dump({"done": [list(x) for x in self._done]}, f)


# ── Encoder detection ─────────────────────────────────────────────────────────

def _has_nvenc() -> bool:
    """
    Return True only if FFmpeg can actually use NVENC (GPU present + driver loaded).
    Checks the encoder list AND does a 1-frame test encode — listing h264_nvenc
    in -encoders doesn't guarantee libcuda.so is available on the node.
    Result is cached after first call.
    """
    if hasattr(_has_nvenc, "_cached"):
        return _has_nvenc._cached
    try:
        # Quick 1-frame null encode — fails fast if no GPU/driver
        result = subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error",
             "-f", "lavfi", "-i", "color=black:s=64x64:d=0.1",
             "-c:v", "h264_nvenc", "-f", "null", "-"],
            capture_output=True, timeout=10
        )
        _has_nvenc._cached = (result.returncode == 0)
    except Exception:
        _has_nvenc._cached = False
    return _has_nvenc._cached


def _has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


# ── Frame staging to scratch ──────────────────────────────────────────────────

def stage_frames_to_scratch(src_dir: Path, scratch_dir: Path) -> Path:
    """
    Copy the image sequence from src_dir to scratch_dir for fast local I/O.
    Returns the scratch subdirectory path.
    Skips files that are already present (safe to re-run).
    """
    dest = scratch_dir / "aviimages"
    dest.mkdir(parents=True, exist_ok=True)

    src_files = sorted(src_dir.glob("*.jpg")) + sorted(src_dir.glob("*.png"))
    already = len(list(dest.glob("*")))
    if already == len(src_files):
        print(f"  Scratch already staged ({already} files). Skipping copy.")
        return dest

    print(f"  Staging {len(src_files)} frames to scratch: {dest}")
    t0 = time.time()
    for f in tqdm(src_files, desc="  Staging"):
        d = dest / f.name
        if not d.exists():
            shutil.copy2(f, d)
    print(f"  Staging done in {time.time()-t0:.1f}s")
    return dest


# ── Mat file loading + cluster/frame extraction ───────────────────────────────

def load_all_data(origin: Path):
    """
    Load AccTrunc34trunc.mat and session_1_out.mat.
    Returns (acc_data, clusters, library) as numpy arrays / dicts.
    """
    acc_path  = origin / "AccTrunc34trunc.mat"
    sess_path = origin / "Results" / "test1" / "session_1_out.mat"

    if not acc_path.exists():
        raise FileNotFoundError(f"Cannot find: {acc_path}")
    if not sess_path.exists():
        raise FileNotFoundError(f"Cannot find: {sess_path}")

    print("Loading AccTrunc34trunc.mat ...")
    paired, fileid = load_acc_trunc(str(acc_path))

    print("Loading session_1_out.mat ...")
    clusters_mat, library = load_session(str(sess_path))

    return paired, fileid, clusters_mat, library


def build_cluster_frames(acc_data: np.ndarray) -> dict[int, np.ndarray]:
    """
    Replicate the MATLAB clusteressence + clusterframestorage logic.

    acc_data columns (0-indexed):
        1 -> frame number
        3 -> cluster ID

    Returns dict: {cluster_id (1-indexed): array of frame numbers}
    """
    # Extract frame/cluster columns, drop rows where frame == 0
    if acc_data.ndim == 1:
        raise ValueError("acc_data has only 1 dimension — check mat loading.")

    cp = acc_data[:, [1, 3]].copy().astype(float)
    cp = cp[cp[:, 0] != 0]  # drop zero-frame rows

    # Downsample: one sample per motion window
    step = max(1, int(np.ceil(WIN_SIZE / MOTION_FREQ * FRAMERATE_ORI)))
    indices = np.arange(0, len(cp), step)
    essence = cp[indices]  # shape (N, 2): [frame, cluster]

    # Group by cluster
    cluster_ids = np.unique(essence[:, 1]).astype(int)
    cluster_frames: dict[int, np.ndarray] = {}
    for cid in cluster_ids:
        frames = essence[essence[:, 1] == cid, 0].astype(int)
        cluster_frames[cid] = frames

    return cluster_frames


# ── Per-clip rendering ────────────────────────────────────────────────────────

def _window_indices(frame: int, n_frames_total: int) -> range:
    """Return the range of frame indices for a clip window."""
    half_win_frames = int(np.ceil(
        BEFORE_FRAME * WIN_SIZE / MOTION_FREQ * OUTPUT_FPS
    ))
    start = max(0, frame - half_win_frames)
    end   = min(n_frames_total - 1, frame + half_win_frames)
    return range(start, end + 1)


def render_clip_opencv(
    frame_idx: int,
    image_names: list[str],
    out_path: Path,
    fps: int = OUTPUT_FPS,
) -> bool:
    """
    Write a single short clip using OpenCV VideoWriter.
    Returns True on success, False if clip would be empty.
    """
    indices = _window_indices(frame_idx, len(image_names))
    if len(indices) == 0:
        return False

    # Read first frame to get dimensions
    first = cv2.imread(image_names[indices[0]])
    if first is None:
        return False
    h, w = first.shape[:2]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
    if not writer.isOpened():
        return False

    for ii in indices:
        img = cv2.imread(image_names[ii])
        if img is not None:
            writer.write(img)
    writer.release()

    # Delete empty files
    if out_path.exists() and out_path.stat().st_size < 1024:
        out_path.unlink()
        return False
    return True


def render_clip_ffmpeg_nvenc(
    frame_idx: int,
    image_names: list[str],
    out_path: Path,
    fps: int = OUTPUT_FPS,
) -> bool:
    """
    Write a single clip using FFmpeg with NVENC GPU encoding.
    Falls back to libx264 if NVENC fails.
    Faster than OpenCV for large batches.
    """
    indices = list(_window_indices(frame_idx, len(image_names)))
    if not indices:
        return False

    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Write a temporary file list for FFmpeg concat demuxer
    list_path = out_path.with_suffix(".txt")
    with open(list_path, "w") as flist:
        for ii in indices:
            flist.write(f"file '{image_names[ii]}'\n")
            flist.write(f"duration {1/fps:.6f}\n")

    for encoder in ["h264_nvenc", "libx264"]:
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", str(list_path),
            "-c:v", encoder,
            "-pix_fmt", "yuv420p",
            "-r", str(fps),
            str(out_path),
        ]
        result = subprocess.run(cmd, capture_output=True)
        if result.returncode == 0:
            break

    list_path.unlink(missing_ok=True)

    if not out_path.exists() or out_path.stat().st_size < 1024:
        out_path.unlink(missing_ok=True)
        return False
    return True


# ── Concatenate clips into one cluster movie ──────────────────────────────────

def stitch_cluster_movie(
    clip_paths: list[Path],
    out_path: Path,
    fps: int = OUTPUT_FPS,
    use_ffmpeg: bool = True,
) -> bool:
    """
    Concatenate all per-occurrence clips into one ClusterMovie.mp4.
    Deletes individual clips after stitching.
    """
    valid = [p for p in clip_paths if p.exists() and p.stat().st_size > 1024]
    if not valid:
        print(f"  WARNING: No valid clips to stitch for {out_path.parent.name}")
        return False

    out_path.parent.mkdir(parents=True, exist_ok=True)

    if use_ffmpeg and _has_ffmpeg():
        list_path = out_path.with_suffix(".txt")
        with open(list_path, "w") as flist:
            for p in valid:
                flist.write(f"file '{p.resolve()}'\n")

        encoders = ["h264_nvenc", "libx264"] if _has_nvenc() else ["libx264"]
        success = False
        for encoder in encoders:
            cmd = [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "concat", "-safe", "0", "-i", str(list_path),
                "-c:v", encoder, "-pix_fmt", "yuv420p",
                str(out_path),
            ]
            result = subprocess.run(cmd, capture_output=True)
            if result.returncode == 0:
                success = True
                break
            print(f"  {encoder} failed, trying next encoder...")
        list_path.unlink(missing_ok=True)
        if not success:
            print(f"  FFmpeg stitch failed: {result.stderr.decode()[:200]}")
            return False
    else:
        # OpenCV fallback
        cap = cv2.VideoCapture(str(valid[0]))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
        for p in valid:
            cap = cv2.VideoCapture(str(p))
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                writer.write(frame)
            cap.release()
        writer.release()

    # Clean up individual clips
    for p in valid:
        p.unlink(missing_ok=True)

    return out_path.exists()


# ── Per-cluster orchestration ─────────────────────────────────────────────────

def process_cluster(
    cluster_id: int,
    frame_indices: np.ndarray,
    image_names: list[str],
    video_dir: Path,
    checkpoint: Checkpoint,
    n_jobs: int = -1,
    use_gpu: bool = False,
) -> int:
    """
    Render all clips for one cluster and stitch into ClusterMovie.mp4.
    Returns number of successfully written clips.
    """
    render_fn = render_clip_ffmpeg_nvenc if (use_gpu or _has_nvenc()) else render_clip_opencv

    clip_paths = []
    to_render = []

    for idx, frame in enumerate(frame_indices):
        clip_name = f"cluster{cluster_id}_frame{frame}_call{idx}.mp4"
        clip_path = video_dir / str(cluster_id) / clip_name
        clip_paths.append(clip_path)

        if checkpoint.is_done(cluster_id, idx):
            continue
        to_render.append((idx, int(frame), clip_path))

    if to_render:
        print(f"  Cluster {cluster_id}: rendering {len(to_render)} clips "
              f"({len(frame_indices)-len(to_render)} already done)")

        render = render_fn  # capture for closure

        def _render_one(idx, frame, path):
            ok = render(frame, image_names, path)
            if ok:
                checkpoint.mark_done(cluster_id, idx)
            return ok

        if HAS_JOBLIB and n_jobs != 1:
            results = Parallel(n_jobs=n_jobs, prefer="threads")(
                delayed(_render_one)(idx, frame, path)
                for idx, frame, path in tqdm(to_render, desc=f"  Cluster {cluster_id}")
            )
        else:
            results = [
                _render_one(idx, frame, path)
                for idx, frame, path in tqdm(to_render, desc=f"  Cluster {cluster_id}")
            ]

        n_ok = sum(bool(r) for r in results)
    else:
        print(f"  Cluster {cluster_id}: all clips already rendered, stitching only")
        n_ok = len(frame_indices)

    # Stitch
    movie_path = video_dir / str(cluster_id) / "ClusterMovie.mp4"
    if not movie_path.exists():
        print(f"  Stitching ClusterMovie for cluster {cluster_id} ...")
        stitch_cluster_movie(clip_paths, movie_path, use_ffmpeg=_has_ffmpeg())

    return n_ok


# ── Main entry point ──────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Frame-to-video pipeline")
    parser.add_argument("--origin",   required=True, help="Root experiment directory")
    parser.add_argument("--scratch",  default=None,  help="Scratch dir for fast I/O (e.g. $TMPDIR)")
    parser.add_argument("--n-jobs",   type=int, default=-1, help="Parallel workers (-1=all cores)")
    parser.add_argument("--clusters", type=int, nargs="*", default=None,
                        help="Specific cluster IDs to process (default: all)")
    parser.add_argument("--resume",   action="store_true", help="Resume from checkpoint")
    parser.add_argument("--no-gpu",   action="store_true", help="Force CPU encoding")
    args = parser.parse_args()

    origin    = Path(args.origin)
    video_dir = origin / "VideoAnalysis"
    img_dir   = origin / "aviimages"
    ckpt_path = origin / "pipeline_checkpoint.json"

    video_dir.mkdir(parents=True, exist_ok=True)

    # ── Checkpoint ────────────────────────────────────────────────────────────
    if not args.resume and ckpt_path.exists():
        print("NOTE: Checkpoint exists. Pass --resume to continue, or delete it to restart.")
    checkpoint = Checkpoint(ckpt_path)

    # ── Stage frames to scratch ───────────────────────────────────────────────
    if args.scratch:
        scratch = Path(args.scratch)
        print(f"Staging frames to scratch: {scratch}")
        active_img_dir = stage_frames_to_scratch(img_dir, scratch)
    else:
        active_img_dir = img_dir

    # ── Sorted image list ─────────────────────────────────────────────────────
    image_names = sorted([
        str(p) for p in active_img_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
    ])
    if not image_names:
        raise FileNotFoundError(f"No images found in {active_img_dir}")
    print(f"Found {len(image_names)} frames in image directory")

    # ── Load data ─────────────────────────────────────────────────────────────
    paired, fileid, clusters_mat, library = load_all_data(origin)
    n_clusters = get_cluster_count(library)
    print(f"Total clusters: {n_clusters}")

    # ── Build frame lookups ───────────────────────────────────────────────────
    cluster_frames = build_cluster_frames(paired)

    # ── Encoder check ─────────────────────────────────────────────────────────
    use_gpu = (not args.no_gpu) and (_has_nvenc() or _has_ffmpeg())
    encoder_str = "FFmpeg/NVENC (GPU)" if _has_nvenc() else \
                  "FFmpeg/libx264 (CPU)" if _has_ffmpeg() else \
                  "OpenCV/mp4v (CPU)"
    print(f"Encoder: {encoder_str}")

    # ── Select clusters to process ────────────────────────────────────────────
    target_clusters = args.clusters if args.clusters else list(range(1, n_clusters + 1))
    print(f"Processing {len(target_clusters)} cluster(s): {target_clusters[:10]}"
          f"{'...' if len(target_clusters)>10 else ''}")

    # ── Main loop ─────────────────────────────────────────────────────────────
    t_start = time.time()
    for cid in tqdm(target_clusters, desc="Clusters"):
        frames = cluster_frames.get(cid, np.array([]))
        if len(frames) == 0:
            print(f"  Cluster {cid}: no frames found, skipping")
            continue

        movie_path = video_dir / str(cid) / "ClusterMovie.mp4"
        if movie_path.exists() and not args.resume:
            print(f"  Cluster {cid}: ClusterMovie already exists, skipping")
            continue

        process_cluster(
            cluster_id=cid,
            frame_indices=frames,
            image_names=image_names,
            video_dir=video_dir,
            checkpoint=checkpoint,
            n_jobs=args.n_jobs,
            use_gpu=use_gpu,
        )

    elapsed = time.time() - t_start
    print(f"\nDone! Total time: {elapsed/60:.1f} min")
    print(f"Output: {video_dir}")


if __name__ == "__main__":
    main()