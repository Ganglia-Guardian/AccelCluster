"""Partition collected recordings to a fixed amount of data before clustering.

Given a mouse's collected folder (the output of ``collect_mouse_recordings.py``)::

    <data_path>/
        week8/  <timestamp>/  gh_<t>.avi  gh_trackcrop_<t>.avi
                              gh_timestamps_<t>.csv  Harp-Motion<t>.csv
        ...
        LDOPA_week24_hightier_saline/ <timestamp>/ ...

a total budget of ``hours`` (default 9.5) is split evenly across the top-level
groups (weeks + L-DOPA sets). Within each group that time is taken from the
*beginning* -- across multiple recordings of the same group if necessary -- and
the IMU CSV, the two videos, and the camera-timestamp CSV are all trimmed to the
same length and written into a ``partitions/`` subfolder of each recording.

ffmpeg/ffprobe are resolved from PATH if available, otherwise the venv-local
binaries vendored by the ``static-ffmpeg`` package are fetched on first use.
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT_HOURS = 9.5


# --------------------------------------------------------------------------- #
# ffmpeg/ffprobe resolution
# --------------------------------------------------------------------------- #
def ensure_ffmpeg() -> tuple[str, str]:
    """Return ``(ffmpeg, ffprobe)`` paths.

    Prefers binaries already on PATH; otherwise falls back to the venv-local
    static-ffmpeg binaries, downloading them on first use.
    """
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if ffmpeg and ffprobe:
        return ffmpeg, ffprobe

    try:
        import static_ffmpeg

        # weak=True appends, so a real system ffmpeg (if any) keeps priority.
        static_ffmpeg.add_paths(weak=True)
    except Exception as exc:  # pragma: no cover - only hit without the package
        raise RuntimeError(
            "ffmpeg/ffprobe not found on PATH and static-ffmpeg is unavailable. "
            "Install it with `uv add static-ffmpeg` (or put ffmpeg on PATH)."
        ) from exc

    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not (ffmpeg and ffprobe):
        raise RuntimeError("Could not locate ffmpeg/ffprobe after static-ffmpeg setup.")
    return ffmpeg, ffprobe


# --------------------------------------------------------------------------- #
# small ffprobe helpers
# --------------------------------------------------------------------------- #
def _video_duration(ffprobe: str, video: Path) -> float:
    cmd = [
        ffprobe, "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video.resolve()),
    ]
    out = subprocess.run(cmd, stdout=subprocess.PIPE, text=True).stdout.strip()
    m = re.search(r"[\d.]+", out)
    return float(m.group(0)) if m else 0.0


def _frame_count(ffprobe: str, video: Path) -> int:
    cmd = [
        ffprobe, "-v", "error", "-select_streams", "v:0",
        "-count_frames", "-show_entries", "stream=nb_read_frames",
        "-of", "csv=p=0", str(video.resolve()),
    ]
    out = subprocess.run(cmd, stdout=subprocess.PIPE, text=True).stdout
    m = re.search(r"\d+", out)
    return int(m.group(0)) if m else 0


def _ffmpeg_trim(ffmpeg: str, seconds: float, src: Path, dst: Path) -> None:
    cmd = [
        ffmpeg, "-v", "error", "-y",
        "-t", f"{seconds:.3f}",
        "-i", str(src.resolve()),
        "-c", "copy",
        str(dst.resolve()),
    ]
    subprocess.run(cmd, check=True)


# --------------------------------------------------------------------------- #
# per-recording / per-group cutting
# --------------------------------------------------------------------------- #
def _recording_files(folder: Path) -> tuple[Path, Path, Path, Path]:
    """Resolve (video, trackcrop_video, timestamps_csv, imu_csv) in a recording."""
    avis = sorted(folder.glob("*.avi"))
    csvs = sorted(folder.glob("*.csv"))
    tc = next((p for p in avis if "trackcrop" in p.stem), None)
    vid = next((p for p in avis if p is not tc), None)
    ts = next((p for p in csvs if "timestamps" in p.stem), None)
    imu = next((p for p in csvs if p is not ts), None)
    if vid is None or tc is None:
        raise FileNotFoundError(f"Missing gh/trackcrop video in {folder}")
    if ts is None:
        raise FileNotFoundError(f"Missing gh_timestamps CSV in {folder}")
    if imu is None:
        raise FileNotFoundError(
            f"No Harp IMU CSV in {folder} -- convert the .bin first (--convert-harp)."
        )
    return vid, tc, ts, imu


def _cut_recording(ffmpeg: str, ffprobe: str, folder: Path, seconds: float) -> float:
    """Trim one recording to ``seconds`` (bounded by its video duration).

    Writes the trimmed IMU CSV, both videos, and the camera-timestamp CSV into
    ``folder/partitions``. Returns the number of seconds actually consumed.
    """
    vid, tc, ts_csv, imu_csv = _recording_files(folder)
    duration = _video_duration(ffprobe, vid)
    cut = min(seconds, duration) if duration > 0 else seconds

    out_dir = folder / "partitions"
    out_dir.mkdir(exist_ok=True)

    # 1) Trim the IMU CSV by timestamp; record how much time was actually covered.
    consumed = cut
    with open(imu_csv, "r", newline="") as fin, \
         open(out_dir / "harp_motion_cut.csv", "w", newline="") as fout:
        reader, writer = csv.reader(fin), csv.writer(fout)
        header = next(reader)
        ts_loc = header.index("Timestamp")
        writer.writerow(header)

        first = next(reader)
        start_ts = float(first[ts_loc])
        end_ts = start_ts + cut

        row, curr_ts, hit_eof = first, start_ts, False
        while curr_ts < end_ts:
            writer.writerow(row)
            try:
                row = next(reader)
                curr_ts = float(row[ts_loc])
            except StopIteration:
                hit_eof = True
                break
        if hit_eof:
            consumed = curr_ts - start_ts
            short = cut - consumed
            if short > 1:
                print(
                    f"  ! {folder.name}: IMU ended {short:.0f}s short of the "
                    f"{cut:.0f}s request.",
                    file=sys.stderr,
                )

    # 2) Trim both videos to the same length.
    _ffmpeg_trim(ffmpeg, consumed, vid, out_dir / "gh.avi")
    _ffmpeg_trim(ffmpeg, consumed, tc, out_dir / "gh_trackcrop.avi")

    # 3) Trim the camera-timestamp CSV to the trimmed trackcrop frame count.
    frames = _frame_count(ffprobe, out_dir / "gh_trackcrop.avi")
    with open(ts_csv, "r", newline="") as fin, \
         open(out_dir / "gh_timestamps_cut.csv", "w", newline="") as fout:
        reader, writer = csv.reader(fin), csv.writer(fout)
        for i, row in enumerate(reader):
            if i >= frames:
                break
            writer.writerow(row)

    return consumed


def _cut_group(ffmpeg: str, ffprobe: str, seconds: float, group: Path) -> None:
    recordings = sorted(
        d for d in group.iterdir() if d.is_dir() and d.name != "partitions"
    )
    if not recordings:
        print(f"  ! empty group: {group.name}", file=sys.stderr)
        return

    remaining = seconds
    for folder in recordings:
        if remaining <= 0:
            break
        consumed = _cut_recording(ffmpeg, ffprobe, folder, remaining)
        remaining -= consumed


def partition(data_path: Path | str, hours: float = DEFAULT_HOURS) -> None:
    """Partition every group under ``data_path`` to a total of ``hours`` of data."""
    data_path = Path(data_path).resolve()
    groups = sorted(d for d in data_path.iterdir() if d.is_dir())
    if not groups:
        print(f"No group folders found under {data_path}", file=sys.stderr)
        return

    ffmpeg, ffprobe = ensure_ffmpeg()
    seconds_per_group = (hours * 3600.0) / len(groups)
    print(
        f"Partitioning {len(groups)} group(s) to {hours} h total "
        f"({seconds_per_group / 60:.1f} min each)."
    )
    for group in groups:
        print(f"[{group.name}]")
        _cut_group(ffmpeg, ffprobe, seconds_per_group, group)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Partition collected recordings into a fixed amount of data."
    )
    parser.add_argument(
        "--hours",
        type=float,
        default=DEFAULT_HOURS,
        help=f"Total hours of data to keep, split evenly across groups (default: {DEFAULT_HOURS}).",
    )
    parser.add_argument(
        "--path",
        default=Path.cwd(),
        help="Path to the collected mouse folder (defaults to the current directory).",
    )
    args = parser.parse_args()
    partition(args.path, args.hours)


if __name__ == "__main__":
    main()
