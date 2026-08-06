"""Video backends.

PyAV is the default: its wheels bundle the FFmpeg libraries, so there is no ffmpeg.exe
to install and nothing needs to be on PATH. It also gives us libx264 instead of the
FMP4 the source is stored in.

The access pattern here is a sequential demultiplex, not a seek-and-cut: ~99% of frames
carry a cluster label, so every source frame is read once, in order, and routed to the
encoder for its cluster. No seeking, no keyframe alignment, no intermediate images.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import Iterator, Protocol


class Reader(Protocol):
    width: int
    height: int
    fps: float
    n_frames: int

    def frames(self) -> Iterator: ...
    def close(self) -> None: ...


class Writer(Protocol):
    def write(self, frame) -> None: ...
    def close(self) -> None: ...


# --------------------------------------------------------------------------- PyAV


class AvReader:
    def __init__(self, path: Path):
        import av

        self._container = av.open(str(path))
        self._stream = self._container.streams.video[0]
        self._stream.thread_type = "AUTO"
        self.width = self._stream.codec_context.width
        self.height = self._stream.codec_context.height
        rate = self._stream.average_rate or self._stream.guessed_rate
        self.fps = float(rate) if rate else 30.0
        self.n_frames = int(self._stream.frames or 0)

    def frames(self) -> Iterator:
        for frame in self._container.decode(self._stream):
            yield frame

    def close(self) -> None:
        self._container.close()


# class AvWriter:
#     def __init__(self, path: Path, width: int, height: int, fps: float, crf: int, preset: str):
#         import av

#         path.parent.mkdir(parents=True, exist_ok=True)
#         self._container = av.open(str(path), mode="w")
#         self._stream = self._container.add_stream("libx264", rate=Fraction(fps).limit_denominator(1000))
#         self._stream.width = width
#         self._stream.height = height
#         self._stream.pix_fmt = "yuv420p"
#         self._stream.options = {"crf": str(crf), "preset": preset}
#         self.n_written = 0

#     def write(self, frame) -> None:
#         # Let the encoder assign presentation timestamps: source frames arrive with the
#         # input's pts, but each cluster stream is a different, gap-free timeline.
#         frame.pts = None
#         for packet in self._stream.encode(frame):
#             self._container.mux(packet)
#         self.n_written += 1

#     def close(self) -> None:
#         for packet in self._stream.encode():
#             self._container.mux(packet)
#         self._container.close()
class AvWriter:
    def __init__(self, path: Path, width: int, height: int, fps: float, crf: int, preset: str):
        import av

        path.parent.mkdir(parents=True, exist_ok=True)
        self._container = av.open(str(path), mode="w")
        self._stream = self._container.add_stream("libx264", rate=Fraction(fps).limit_denominator(1000))
        self._stream.width = width
        self._stream.height = height
        self._stream.pix_fmt = "yuv420p"
        self._stream.options = {"crf": str(crf), "preset": preset}
        # Explicit encode-side time_base, independent of whatever the source frames carry.
        self._stream.codec_context.time_base = Fraction(1, 1) / Fraction(fps).limit_denominator(1000)
        self.n_written = 0

    def write(self, frame) -> None:
        # Ignore whatever pts/time_base the frame inherited from the (unreliable) source
        # container. Each cluster stream is its own gap-free timeline, so just count frames.
        frame.pts = self.n_written
        frame.time_base = self._stream.codec_context.time_base
        for packet in self._stream.encode(frame):
            self._container.mux(packet)
        self.n_written += 1
    def close(self) -> None:
        for packet in self._stream.encode():
            self._container.mux(packet)
        self._container.close()

# --------------------------------------------------------------------------- OpenCV


class Cv2Reader:
    def __init__(self, path: Path):
        import cv2

        self._cap = cv2.VideoCapture(str(path))
        if not self._cap.isOpened():
            raise IOError(f"Could not open {path}")
        self.width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = float(self._cap.get(cv2.CAP_PROP_FPS)) or 30.0
        self.n_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def frames(self) -> Iterator:
        while True:
            ok, frame = self._cap.read()
            if not ok:
                return
            yield frame

    def close(self) -> None:
        self._cap.release()


class Cv2Writer:
    def __init__(self, path: Path, width: int, height: int, fps: float, crf: int, preset: str):
        import cv2

        path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
        if not self._writer.isOpened():
            raise IOError(f"Could not open writer for {path}")
        self.n_written = 0

    def write(self, frame) -> None:
        self._writer.write(frame)
        self.n_written += 1

    def close(self) -> None:
        self._writer.release()


BACKENDS = {
    "av": (AvReader, AvWriter, ".mp4"),
    "cv2": (Cv2Reader, Cv2Writer, ".mp4"),
}


def get_backend(name: str):
    try:
        return BACKENDS[name]
    except KeyError:
        raise ValueError(f"Unknown backend {name!r}; choose from {sorted(BACKENDS)}")


def probe(path: Path, backend: str = "av") -> dict:
    reader_cls, _, _ = get_backend(backend)
    reader = reader_cls(path)
    try:
        return {
            "width": reader.width,
            "height": reader.height,
            "fps": reader.fps,
            "n_frames": reader.n_frames,
        }
    finally:
        reader.close()
