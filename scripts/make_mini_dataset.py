"""Build a small, structurally identical copy of a mouse folder for fast experiments.

For every part, keeps ``--minutes`` of recording centred at ``--position`` (0..1) of the part:

* ``Harp-Motion*.bin``: the exact byte range from camera pulse f0 up to (not incl.) pulse f0+F,
  so it is still a valid Harp log, with exactly F pulses.
* ``gh_timestamps``, ``mouse_centroid``: rows f0..f0+F-1 (one row per frame, measured 1:1).
* ``gh_trackcrop``: frames f0..f0+F-1, re-encoded H.264 (frame-exact). Full ``gh`` video is skipped.

    uv run scripts/make_mini_dataset.py --src <mouse dir> --dst <out mouse dir> --minutes 5
"""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

from accelcluster import harp
from accelcluster.discover import discover

FPS = 30


def slice_rows(src: Path, dst: Path, f0: int, n: int) -> int:
    with open(src) as fi, open(dst, "w") as fo:
        kept = 0
        for i, line in enumerate(fi):
            if i >= f0 + n:
                break
            if i >= f0:
                fo.write(line)
                kept += 1
    return kept


def slice_video(src: Path, dst: Path, f0: int, n: int) -> int:
    with av.open(str(src)) as ic:
        vs = ic.streams.video[0]
        tb = vs.time_base
        if tb is None:
            raise RuntimeError(f"{src.name}: video stream has no time base")
        ic.seek(int(Fraction(f0, FPS) / tb), stream=vs, backward=True, any_frame=False)
        with av.open(str(dst), "w") as oc:
            os_ = oc.add_stream("libx264", rate=FPS)
            os_.width, os_.height, os_.pix_fmt = vs.codec_context.width, vs.codec_context.height, "yuv420p"
            os_.options = {"crf": "18", "preset": "veryfast"}
            written = 0
            for frame in ic.decode(vs):
                if frame.pts is None:
                    raise RuntimeError(f"{src.name}: frame without pts")
                idx = round(float(frame.pts * tb) * FPS)
                if idx < f0:
                    continue
                if written == 0 and idx != f0:
                    raise RuntimeError(f"{src.name}: seek overshot, first frame {idx} != {f0}")
                if written == n:
                    break
                out = frame.reformat(format="yuv420p")
                out.pts = None
                for pkt in os_.encode(out):
                    oc.mux(pkt)
                written += 1
            for pkt in os_.encode():
                oc.mux(pkt)
    return written


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--minutes", type=float, default=5.0)
    ap.add_argument("--position", type=float, default=0.5, help="centre of the slice as a fraction of the part")
    a = ap.parse_args()

    F = int(a.minutes * 60 * FPS)
    report = {"src": str(a.src), "minutes": a.minutes, "position": a.position, "parts": []}
    for part in discover(a.src):
        out = a.dst / part.path.relative_to(a.src)
        out.mkdir(parents=True, exist_ok=True)
        buf = part.harp_bin.read_bytes()
        raw = np.frombuffer(buf, dtype=np.uint8)
        offs = harp.message_offsets(buf)
        is_pulse = (raw[offs] == harp.EVENT) & (raw[offs + 2] == harp.REG_CAM1)
        pulse_msgs = np.flatnonzero(is_pulse)
        n_frames = len(pulse_msgs)
        f0 = max(0, min(int(n_frames * a.position - F / 2), n_frames - F))
        n = min(F, n_frames - f0)
        b0 = offs[pulse_msgs[f0]]
        b1 = offs[pulse_msgs[f0 + n]] if f0 + n < n_frames else len(buf)
        (out / part.harp_bin.name).write_bytes(buf[b0:b1])

        entry = {"part": part.part_id, "frames_total": n_frames, "f0": f0, "frames": n, "harp_bytes": int(b1 - b0)}
        for key, src in (("gh_timestamps", part.gh_timestamps), ("centroid", part.centroid)):
            if src is not None:
                entry[key] = slice_rows(src, out / src.name, f0, n)
        if part.gh_trackcrop is not None:
            entry["trackcrop_frames"] = slice_video(part.gh_trackcrop, out / part.gh_trackcrop.name, f0, n)
        check = harp.decode((out / part.harp_bin.name).read_bytes())
        entry["harp_pulses"] = len(check[(harp.EVENT, harp.REG_CAM1)].timestamp)
        entry["harp_motion"] = len(check[(harp.EVENT, harp.REG_MOTION)].timestamp)
        entry["consistent"] = all(entry.get(k, n) == n for k in ("gh_timestamps", "centroid", "trackcrop_frames",
                                                                 "harp_pulses"))
        print(json.dumps(entry))
        report["parts"].append(entry)
    (a.dst / "mini_dataset.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
