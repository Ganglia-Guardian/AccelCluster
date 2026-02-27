import subprocess
from pathlib import Path

import pytest


def _ffprobe_available() -> bool:
    try:
        subprocess.run(
            ["ffprobe", "-version"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return False
    return True


def _probe_value(args: list[str]) -> str:
    result = subprocess.run(
        args,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _get_duration_seconds(video: Path) -> float:
    value = _probe_value(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video),
        ]
    )
    return float(value)


def _get_frame_count(video: Path) -> int | None:
    value = _probe_value(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video),
        ]
    )
    if not value or value == "N/A":
        value = _probe_value(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_frames",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(video),
            ]
        )
    if not value or value == "N/A":
        return None
    return int(value)


def test_cluster_videos_cover_runtime_and_frames(pytestconfig) -> None:
    if not _ffprobe_available():
        pytest.skip("ffprobe not available; skipping video integrity check.")

    video_path = pytestconfig.getoption("--video")
    outputs_dir = pytestconfig.getoption("--outputs-dir")
    if not video_path or not outputs_dir:
        pytest.skip(
            "Provide --video and --outputs-dir to enable this test."
        )

    video_path = Path(video_path)
    outputs_dir = Path(outputs_dir)
    assert video_path.exists(), f"Missing video: {video_path}"
    assert outputs_dir.exists(), f"Missing outputs dir: {outputs_dir}"

    cluster_videos = sorted(outputs_dir.glob("cluster_*.mp4"))
    assert cluster_videos, f"No cluster videos found in {outputs_dir}"

    original_duration = _get_duration_seconds(video_path)
    combined_duration = sum(_get_duration_seconds(v) for v in cluster_videos)

    assert combined_duration == pytest.approx(original_duration, abs=0.25)

    original_frames = _get_frame_count(video_path)
    combined_frames = sum(
        count
        for count in (_get_frame_count(v) for v in cluster_videos)
        if count is not None
    )
    if original_frames is None or combined_frames == 0:
        pytest.skip("Frame counts unavailable from ffprobe; skipping frame check.")

    assert combined_frames == pytest.approx(original_frames, abs=1)
