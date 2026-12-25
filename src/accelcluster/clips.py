"""Stage 7 (SPEC, optional): one video per cluster, cut from the tracking crops, for looking at what a cluster is.

    ac-clips --out <dataset or cohort dir> --name <run> [--column ClusterIdx | kinematic_group | transition_group]
             [--seconds 60] [--keep 3 7]

Reads ``<out>/results/<name>/cluster_detail_results.csv`` (``ac-results``) and writes
``<out>/results/<name>/clips/<column>/cluster_<id>.mp4`` plus ``segments.csv`` (which bout of which part is where in
each video). Each video is a random sample of the cluster's bouts, spread over parts, until ``--seconds`` is
reached (0 = every bout), with 0.2 s of black between bouts. Not blinded: for rating clusters use ``ac-review``.
Parts without a tracking video are left out and counted.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import numpy as np
import pandas as pd

from .dataset import FPS, CohortDataset, Dataset, open_dataset
from .review import Bout, find_bouts

SIZE = 200  # px; crops are 100 x 100 or 200 x 200 depending on the recording
GAP_FRAMES = 6


def track_videos(ds: Dataset) -> dict[str, Path]:
    """Tracking-crop video per part id (as used in ``ds.windows``), for the parts whose file exists."""
    out = {}
    for d in ds.members if isinstance(ds, CohortDataset) else [ds]:
        prefix = f"{d.out.name}/" if isinstance(ds, CohortDataset) and ds.prefixed else ""
        for p in json.loads((d.out / "decode.manifest.json").read_text())["parts"]:
            v = p.get("gh_trackcrop")
            if v not in (None, "None") and Path(v).exists():
                out[prefix + p["part_id"]] = Path(v)
    return out


def sample_bouts(bouts: list[Bout], max_frames: int, rng: np.random.Generator) -> list[Bout]:
    """Random bouts, round-robin over parts, until ``max_frames`` (0 = all). A bout longer than what's left is cut."""
    queues: dict[str, list[Bout]] = {}
    for i in rng.permutation(len(bouts)):
        queues.setdefault(bouts[i].part_id, []).append(bouts[i])
    order = [queues[p] for p in rng.permutation(sorted(queues))]
    out, n = [], 0
    while any(order):
        for q in order:
            if not q:
                continue
            b = q.pop()
            if max_frames:
                left = max_frames - n
                if left <= 0:
                    return out
                b = Bout(b.cluster, b.part_id, b.frame_start, min(b.frame_end, b.frame_start + left))
            out.append(b)
            n += b.n
    return out


def read_frames(container: Any, start: int, end: int) -> Iterator[av.VideoFrame]:
    """Frames start..end-1 (video frame k = camera pulse k)."""
    vs = container.streams.video[0]
    container.seek(int(Fraction(start, FPS) / vs.time_base), stream=vs, backward=True)
    for f in container.decode(vs):
        if f.pts is None:
            continue
        i = round(float(f.pts * vs.time_base) * FPS)
        if i >= end:
            return
        if i >= start:
            yield f


def write_video(dst: Path, bouts: list[Bout], videos: dict[str, Path]) -> list[dict]:
    """Bouts one after another in one H.264 file; returns their position in it."""
    rows, n = [], 0
    black = av.VideoFrame.from_ndarray(np.zeros((SIZE, SIZE, 3), dtype=np.uint8), format="rgb24")
    with av.open(str(dst), "w") as oc:
        st: Any = oc.add_stream("libx264", rate=FPS)
        st.width, st.height, st.pix_fmt = SIZE, SIZE, "yuv420p"
        st.options = {"crf": "20", "preset": "veryfast", "movflags": "+faststart"}

        def put(frame: av.VideoFrame) -> None:
            nonlocal n
            f = frame.reformat(width=SIZE, height=SIZE, format="yuv420p")
            f.pts, f.time_base = n, Fraction(1, FPS)
            for pkt in st.encode(f):
                oc.mux(pkt)
            n += 1

        for part in dict.fromkeys(b.part_id for b in bouts):  # one part at a time: each video is opened once
            with av.open(str(videos[part])) as ic:
                for b in sorted((b for b in bouts if b.part_id == part), key=lambda b: b.frame_start):
                    at = n
                    for f in read_frames(ic, b.frame_start, b.frame_end):
                        put(f)
                    rows.append({"cluster": b.cluster, "part_id": part, "frame_start": b.frame_start,
                                 "frame_end": b.frame_end, "video_start_s": round(at / FPS, 3), "frames": n - at})
                    for _ in range(GAP_FRAMES):
                        put(black)
        for pkt in st.encode():
            oc.mux(pkt)
    return rows


def make_clips(out: Path, name: str, column: str = "ClusterIdx", seconds: float = 60.0, keep: list[int] | None = None,
               seed: int = 0) -> dict:
    ds = open_dataset(out)
    res = out / "results" / name
    df = pd.read_csv(res / "cluster_detail_results.csv", usecols=["window", "part_id", column])
    w = ds.windows
    if len(df) != len(w) or not ((df["window"].to_numpy() == w["window"].to_numpy()).all()
                                 and (df["part_id"].to_numpy() == w["part_id"].to_numpy()).all()):
        raise SystemExit("results rows don't match the dataset's windows: rerun ac-results")
    videos = track_videos(ds)
    if not videos:
        raise SystemExit("no tracking videos (gh_trackcrop) found for this dataset; copy them next to the Harp logs")
    frames = ds.windows_to_frames(df[column].to_numpy().astype(np.int64))
    by: dict[int, list[Bout]] = {}
    for b in find_bouts({k: v for k, v in frames.items() if k in videos}):
        if not keep or b.cluster in keep:
            by.setdefault(b.cluster, []).append(b)
    dst = res / "clips" / column
    dst.mkdir(parents=True, exist_ok=True)
    rows = []
    for k in sorted(by):
        bouts = sample_bouts(by[k], int(seconds * FPS), np.random.default_rng([seed, k]))
        rows += write_video(dst / f"cluster_{k:03d}.mp4", bouts, videos)
    pd.DataFrame(rows).to_csv(dst / "segments.csv", index=False)
    return {"dir": str(dst), "clusters": len(by), "bouts": len(rows), "parts_without_video": len(frames) - len(videos)}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="One video per cluster from the tracking crops")
    p.add_argument("--out", type=Path, required=True, help="dataset dir, or a dir of per-animal outputs")
    p.add_argument("--name", required=True, help="results/<name>/ written by ac-results")
    p.add_argument("--column", choices=["ClusterIdx", "kinematic_group", "transition_group"], default="ClusterIdx")
    p.add_argument("--seconds", type=float, default=60.0, help="length of each video (0 = every bout)")
    p.add_argument("--keep", type=int, nargs="*", help="only these clusters")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    print(json.dumps(make_clips(a.out, a.name, a.column, a.seconds, a.keep, a.seed)))
