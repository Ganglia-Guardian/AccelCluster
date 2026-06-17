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


def _cut_recording(
    ffmpeg: str,
    ffprobe: str,
    vid: Path,
    tc: Path,
    ts_csv: Path,
    imu_csv: Path,
    out_dir: Path,
    seconds: float,
) -> float:
    """Trim one recording to ``seconds`` (bounded by its video duration).

    The four sources are passed explicitly so the videos may live on a remote
    share while the CSVs are local: ``-t`` is an *input* option in
    ``_ffmpeg_trim``, so ffmpeg reads only the leading ``consumed`` seconds of
    each video and never pulls the whole file across the network. The IMU CSV is
    the master clock -- ``consumed`` comes from its timestamps and both videos
    plus the camera-timestamp CSV are trimmed to match. Writes the four trimmed
    files into ``out_dir``; returns the number of seconds actually consumed.
    """
    label = out_dir.parent.name or out_dir.name
    duration = _video_duration(ffprobe, vid)
    cut = min(seconds, duration) if duration > 0 else seconds

    out_dir.mkdir(parents=True, exist_ok=True)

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
                    f"  ! {label}: IMU ended {short:.0f}s short of the "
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


def _cut_recording_in_folder(ffmpeg: str, ffprobe: str, folder: Path, seconds: float) -> float:
    """Trim a fully-copied local recording folder into ``folder/partitions``.

    Thin wrapper used by the copy-data flow: it discovers the four files already
    sitting in ``folder`` and hands them to :func:`_cut_recording`.
    """
    vid, tc, ts_csv, imu_csv = _recording_files(folder)
    return _cut_recording(
        ffmpeg, ffprobe, vid, tc, ts_csv, imu_csv, folder / "partitions", seconds
    )


# --------------------------------------------------------------------------- #
# finalize: collapse each group to exactly the 4 partitioned files
# --------------------------------------------------------------------------- #
# Standard output names placed directly in each group folder.
FINAL_NAMES = {
    "gh": "gh.avi",
    "trackcrop": "gh_trackcrop.avi",
    "timestamps": "gh_timestamps.csv",
    "imu": "harp_motion.csv",
}
# Source names inside each recording's partitions/ folder.
_PART_NAMES = {
    "gh": "gh.avi",
    "trackcrop": "gh_trackcrop.avi",
    "timestamps": "gh_timestamps_cut.csv",
    "imu": "harp_motion_cut.csv",
}


def _video_size(ffprobe: str, video: Path) -> tuple[int, int]:
    cmd = [
        ffprobe, "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x",
        str(video.resolve()),
    ]
    out = subprocess.run(cmd, stdout=subprocess.PIPE, text=True).stdout.strip()
    m = re.match(r"(\d+)x(\d+)", out)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def _reencode_concat(ffmpeg: str, ffprobe: str, segments: list[Path], out: Path) -> None:
    """Stitch heterogeneous segments by re-encoding through the concat filter.

    Each segment is scaled/padded to the first segment's dimensions, so segments
    that differ in resolution, codec, or timebase still join into one video.
    """
    w, h = _video_size(ffprobe, segments[0])
    inputs: list[str] = []
    for seg in segments:
        inputs += ["-i", str(seg.resolve())]
    scale = (
        "scale={w}:{h}:force_original_aspect_ratio=decrease,"
        "pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1"
    ).format(w=w or 2, h=h or 2)
    labels = "".join(f"[v{i}]" for i in range(len(segments)))
    fchain = ";".join(f"[{i}:v]{scale}[v{i}]" for i in range(len(segments)))
    fcomplex = f"{fchain};{labels}concat=n={len(segments)}:v=1[outv]"
    cmd = [ffmpeg, "-v", "error", "-y", *inputs,
           "-filter_complex", fcomplex, "-map", "[outv]",
           "-c:v", "mjpeg", "-q:v", "3", str(out.resolve())]
    subprocess.run(cmd, check=True)


def _concat_videos(ffmpeg: str, ffprobe: str, segments: list[Path], out: Path) -> None:
    """Concatenate video segments into a single continuous file.

    Tries a fast lossless stream copy first. Stream-copy concat only works when
    every segment shares the same codec/resolution/timebase; otherwise it
    silently drops or garbles segments. So we verify the stitched duration
    against the sum of the inputs and, if it came up short, fall back to a
    re-encode (via the concat filter) that normalises the segments into one
    clean video regardless of their parameters.
    """
    if len(segments) == 1:
        shutil.copy2(segments[0], out)
        return

    listfile = out.with_name(out.stem + "_concat.txt")
    with open(listfile, "w", encoding="utf-8") as fh:
        for seg in segments:
            fh.write(f"file '{seg.resolve().as_posix()}'\n")

    expected = sum(_video_duration(ffprobe, s) for s in segments)
    copy_cmd = [ffmpeg, "-v", "error", "-y", "-f", "concat", "-safe", "0",
                "-i", str(listfile), "-c", "copy", str(out.resolve())]
    subprocess.run(copy_cmd, check=False)
    listfile.unlink(missing_ok=True)

    got = _video_duration(ffprobe, out) if out.is_file() else 0.0
    if got + 0.5 < expected * 0.98:  # copy dropped/garbled segments
        print(
            f"  ! {out.parent.name}/{out.name}: stream-copy concat produced "
            f"{got:.1f}s of {expected:.1f}s; re-encoding to stitch cleanly.",
            file=sys.stderr,
        )
        _reencode_concat(ffmpeg, ffprobe, segments, out)


def _concat_csv(segments: list[Path], out: Path, header_rows: int) -> None:
    """Append CSV segments; keep the header from the first only."""
    with open(out, "w", newline="", encoding="utf-8") as fout:
        for i, seg in enumerate(segments):
            with open(seg, "r", newline="", encoding="utf-8") as fin:
                lines = fin.readlines()
            if i > 0 and header_rows:
                lines = lines[header_rows:]
            fout.writelines(lines)


def _finalize_group(ffmpeg: str, ffprobe: str, group: Path, keep_intermediate: bool = False) -> None:
    """Collapse a group to exactly the 4 files (combining multiple recordings)."""
    recordings = sorted(
        d for d in group.iterdir() if d.is_dir() and d.name != "partitions"
    )
    segs = [r / "partitions" for r in recordings if (r / "partitions").is_dir()]
    if not segs:
        return  # nothing partitioned (or already finalized)

    parts: dict[str, list[Path]] = {}
    for key, name in _PART_NAMES.items():
        files = [s / name for s in segs if (s / name).is_file()]
        if len(files) != len(segs):
            print(f"  ! {group.name}: missing {name} in some recordings; skipping finalize.",
                  file=sys.stderr)
            return
        parts[key] = files

    if len(segs) == 1:
        for key, files in parts.items():
            shutil.move(str(files[0]), str(group / FINAL_NAMES[key]))
    else:
        _concat_videos(ffmpeg, ffprobe, parts["gh"], group / FINAL_NAMES["gh"])
        _concat_videos(ffmpeg, ffprobe, parts["trackcrop"], group / FINAL_NAMES["trackcrop"])
        _concat_csv(parts["timestamps"], group / FINAL_NAMES["timestamps"], header_rows=0)
        _concat_csv(parts["imu"], group / FINAL_NAMES["imu"], header_rows=1)

    if not keep_intermediate:
        for rec in recordings:
            shutil.rmtree(rec, ignore_errors=True)


def seconds_per_group(hours: float, n_groups: int) -> float:
    """Split an ``hours`` budget evenly across ``n_groups`` (0 if no groups)."""
    return (hours * 3600.0) / n_groups if n_groups else 0.0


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
        consumed = _cut_recording_in_folder(ffmpeg, ffprobe, folder, remaining)
        remaining -= consumed


def partition(
    data_path: Path | str,
    hours: float = DEFAULT_HOURS,
    keep_intermediate: bool = False,
) -> None:
    """Partition every group under ``data_path`` to a total of ``hours`` of data.

    Each group folder is then collapsed (unless ``keep_intermediate``) to exactly
    the four partitioned files -- gh.avi, gh_trackcrop.avi, gh_timestamps.csv,
    harp_motion.csv -- with the recording subfolders and unpartitioned originals
    removed. Only the local tree under ``data_path`` is touched.
    """
    data_path = Path(data_path).resolve()
    groups = sorted(d for d in data_path.iterdir() if d.is_dir())
    if not groups:
        print(f"No group folders found under {data_path}", file=sys.stderr)
        return

    ffmpeg, ffprobe = ensure_ffmpeg()
    per_group = seconds_per_group(hours, len(groups))
    print(
        f"Partitioning {len(groups)} group(s) to {hours} h total "
        f"({per_group / 60:.1f} min each)."
    )
    for group in groups:
        print(f"[{group.name}]")
        _cut_group(ffmpeg, ffprobe, per_group, group)
        try:
            _finalize_group(ffmpeg, ffprobe, group, keep_intermediate=keep_intermediate)
        except Exception as exc:  # keep one bad group from aborting the rest
            print(f"  ! {group.name}: finalize failed: {exc}", file=sys.stderr)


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
    parser.add_argument(
        "--keep-intermediate",
        action="store_true",
        help="Keep recording subfolders and unpartitioned originals instead of "
        "collapsing each group to the 4 final files.",
    )
    args = parser.parse_args()
    partition(args.path, args.hours, keep_intermediate=args.keep_intermediate)


if __name__ == "__main__":
    main()
