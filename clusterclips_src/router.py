"""Single-pass frame router.

One sequential decode per source video; each frame is handed to the encoder(s) for its
cluster as it streams by. Encoders stay open across folders so a cluster's video is the
concatenation of its frames from every week, in pipeline order.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from . import paths, video
from .framemap import Segment, build_masks


def _fmt_hms(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:d}:{m:02d}:{s:02d}"


class ClusterWriters:
    """Lazily-opened per-cluster encoders, kept open across folders."""

    def __init__(self, out_dir: Path, backend: str, fps: float, crf: int, preset: str, prefix: str):
        self._reader_cls, self._writer_cls, self._ext = video.get_backend(backend)
        self.out_dir = out_dir
        self.fps = fps
        self.crf = crf
        self.preset = preset
        self.prefix = prefix
        self._writers: dict[int, object] = {}

    def get(self, cluster: int, width: int, height: int):
        writer = self._writers.get(cluster)
        if writer is None:
            path = self.out_dir / f"{self.prefix}cluster{cluster:02d}{self._ext}"
            writer = self._writer_cls(path, width, height, self.fps, self.crf, self.preset)
            self._writers[cluster] = writer
        return writer

    def close(self) -> dict[int, int]:
        counts = {}
        for cluster, writer in sorted(self._writers.items()):
            counts[cluster] = writer.n_written
            writer.close()
        return counts


def route(
    root: Path,
    segments: list[Segment],
    folder_order: list[str],
    source: str,
    out_dir: Path,
    backend: str = "av",
    fps: float = 30.0,
    crf: int = 23,
    preset: str = "veryfast",
    max_frames: int | None = None,
    log=print,
) -> dict[int, int]:
    reader_cls, _, _ = video.get_backend(backend)
    prefix = "tc_" if source == "trackcrop" else ""
    writers = ClusterWriters(out_dir, backend, fps, crf, preset, prefix)
    started = time.monotonic()
    total_written = 0

    try:
        for folder in folder_order:
            path = paths.video_for(root, folder, source)
            reader = reader_cls(path)
            n_frames = reader.n_frames or 0
            masks = build_masks(segments, folder, max(n_frames, 1))
            if not masks:
                log(f"  {folder}: no segments, skipping")
                reader.close()
                continue

            # (n_clusters, n_frames) lookup so routing is one column probe per frame.
            cluster_ids = np.array(sorted(masks), dtype=int)
            table = np.stack([masks[c] for c in cluster_ids])
            last = int(np.flatnonzero(table.any(axis=0))[-1]) + 1
            if max_frames:
                last = min(last, max_frames)

            log(
                f"  {folder}: {reader.width}x{reader.height} @ {reader.fps:g} fps, "
                f"{n_frames} frames -> {len(cluster_ids)} clusters, routing {last} frames"
            )

            written_here = 0
            for i, frame in enumerate(reader.frames()):
                if i >= last:
                    break
                hits = cluster_ids[table[:, i]]
                for cluster in hits:
                    writers.get(int(cluster), reader.width, reader.height).write(frame)
                    written_here += 1

                if i and i % 5000 == 0:
                    rate = (i + 1) / (time.monotonic() - started)
                    log(f"    {i}/{last} frames ({rate:.0f} fps in)")

            reader.close()
            total_written += written_here
            log(f"  {folder}: wrote {written_here} frames")
    finally:
        counts = writers.close()

    elapsed = time.monotonic() - started
    log(f"\nWrote {total_written} frames across {len(counts)} clusters in {_fmt_hms(elapsed)}")
    return counts
