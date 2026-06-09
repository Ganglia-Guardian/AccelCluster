"""Convert combined Harp binary logs to CSV using the ``harp-python`` library.

Background
----------
The ``Harp-Motion*.bin`` files in this project are *combined* Harp protocol
streams: messages from several registers (the IMU register 34 plus assorted
core/device registers such as 37/43/44/55) are interleaved, and the messages
have different sizes. ``harp-python``'s reader (``harp.io.read``) decodes a
*single* register with a *fixed* message stride taken from the first message,
so it cannot parse a combined stream on its own.

This module adds the missing piece: a small demultiplexer that walks the
self-describing message framing and groups messages by ``(address, stride)``.
Each homogeneous group is then decoded by ``harp.io.read`` -- i.e. the library
does the real work (payload typing, timestamp reconstruction, message-type
extraction); this module only handles the multiplexing and CSV formatting.

The output reproduces the format previously produced by the "Harp Convert To
CSV" GUI, which the rest of the pipeline (``importCSV.py``) already consumes::

    Command,RegisterAddress,Timestamp,DataElement0
    3,37,68644.517500,1
    3,34,68644.541700,-8292,64,-1345,378,604,-182,-22,6,-107,70

Rows are ragged (one trailing value per payload element) and kept in original
acquisition order. Only the data CSV is written -- there is no README or
metadata sidecar to clean up.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from harp.io import read as harp_read  # the library does the per-register decode

# Registers consumed downstream by importCSV.filterCSV. ``None`` (the default)
# keeps every register, matching the old GUI output byte-for-byte.
PIPELINE_REGISTERS = (34, 35, 37)

# Match the GUI output, which used Windows CRLF line endings.
_EOL = "\r\n"
_HEADER = "Command,RegisterAddress,Timestamp,DataElement0" + _EOL


def _demux(raw: np.ndarray) -> tuple[list[tuple[int, int]], dict[tuple[int, int], bytearray], int]:
    """Walk the combined stream once.

    Returns the per-message ``(address, stride)`` sequence in acquisition order,
    a dict mapping each ``(address, stride)`` group to its concatenated raw
    message bytes, and the byte offset where parsing stopped (== len on success).
    """
    order: list[tuple[int, int]] = []
    buffers: dict[tuple[int, int], bytearray] = {}
    i = 0
    n = int(raw.shape[0])
    while i + 2 <= n:
        length = int(raw[i + 1])
        stride = length + 2  # message = type + length + (length bytes incl. checksum)
        if stride <= 2 or i + stride > n:
            break
        addr = int(raw[i + 2])
        key = (addr, stride)
        buf = buffers.get(key)
        if buf is None:
            buf = bytearray()
            buffers[key] = buf
        buf += raw[i : i + stride].tobytes()
        order.append(key)
        i += stride
    return order, buffers, i


def _decode_groups(buffers: dict[tuple[int, int], bytearray]) -> dict[tuple[int, int], tuple]:
    """Decode each homogeneous group with harp-python -> (times, codes, payload, is_float)."""
    decoded: dict[tuple[int, int], tuple] = {}
    for key, buf in buffers.items():
        df = harp_read(bytes(buf), keep_type=True)
        codes = df["MessageType"].cat.codes.to_numpy()
        payload_df = df.drop(columns="MessageType")
        payload = payload_df.to_numpy()
        times = df.index.to_numpy(dtype=np.float64)
        is_float = payload.dtype.kind == "f"
        decoded[key] = (times, codes, payload, is_float)
    return decoded


def convert_bin_to_csv(
    bin_path: Path | str,
    csv_path: Optional[Path | str] = None,
    *,
    registers: Optional[Iterable[int]] = None,
    delete_bin: bool = False,
) -> Path:
    """Convert one combined Harp ``.bin`` to the pipeline CSV format.

    Parameters
    ----------
    bin_path
        Source ``Harp-Motion*.bin`` file.
    csv_path
        Output path. Defaults to ``bin_path`` with a ``.csv`` suffix.
    registers
        Optional iterable of register addresses to keep. ``None`` keeps all
        registers (matches the old GUI output). Downstream only needs
        ``PIPELINE_REGISTERS`` (34, 35, 37).
    delete_bin
        If True, delete the source ``.bin`` after a successful conversion so
        only the data CSV remains.

    Returns
    -------
        The path to the written CSV.
    """
    bin_path = Path(bin_path)
    if csv_path is None:
        csv_path = bin_path.with_suffix(".csv")
    csv_path = Path(csv_path)

    raw = np.fromfile(bin_path, dtype=np.uint8)
    order, buffers, stop = _demux(raw)
    if stop != raw.shape[0]:
        # Truncated/garbled tail: parse what framed cleanly, but make it visible.
        print(f"  ! {bin_path.name}: stream framing stopped at byte {stop}/{raw.shape[0]}")

    decoded = _decode_groups(buffers)
    want = set(registers) if registers is not None else None
    counters: dict[tuple[int, int], int] = {key: 0 for key in buffers}

    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        fh.write(_HEADER)
        for key in order:
            j = counters[key]
            counters[key] = j + 1
            addr = key[0]
            if want is not None and addr not in want:
                continue
            times, codes, payload, is_float = decoded[key]
            row = payload[j]
            if row.shape[0] == 0:
                fh.write(f"{int(codes[j])},{addr},{times[j]:.6f}{_EOL}")
                continue
            if is_float:
                vals = ",".join(f"{v:.6f}" for v in row)
            else:
                vals = ",".join(str(int(v)) for v in row)
            fh.write(f"{int(codes[j])},{addr},{times[j]:.6f},{vals}{_EOL}")

    if delete_bin:
        bin_path.unlink()
    return csv_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Convert a combined Harp .bin to CSV.")
    parser.add_argument("bin", type=Path, help="Input Harp-Motion*.bin file.")
    parser.add_argument("csv", type=Path, nargs="?", default=None, help="Output CSV path.")
    parser.add_argument(
        "--registers",
        default=None,
        help="Comma-separated register addresses to keep (default: all).",
    )
    parser.add_argument("--delete-bin", action="store_true", help="Delete the .bin after converting.")
    args = parser.parse_args()

    regs = None
    if args.registers:
        regs = [int(r) for r in args.registers.split(",")]
    out = convert_bin_to_csv(args.bin, args.csv, registers=regs, delete_bin=args.delete_bin)
    print(f"Wrote {out}")
