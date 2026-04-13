# Testing

## Requirements
- `pytest` installed in the project environment.
- `ffprobe` available on your PATH (usually provided by `ffmpeg`).

## Run the full suite
```bash
uv run pytest -q
```

## Video integrity test
This test verifies that the combined duration and frame count of all `cluster_*.mp4`
outputs matches the original video.

```bash
uv run pytest -q \
  --video ./Data/still_test/test_copy_gh_2025-09-15T08_33_43.avi \
  --outputs-dir ./outputs/experiment_001/videos/Harp-Motion2025-09-15T08_33_43
```

Notes:
- Running the pipeline now creates a new numbered experiment directory like
  `./outputs/experiment_001/` for each invocation.
- The test will be skipped if `ffprobe` is not available.
- The test will be skipped if `--video` or `--outputs-dir` is not provided.
