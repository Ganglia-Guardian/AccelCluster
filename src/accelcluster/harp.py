"""Decode Harp binary logs (``Harp-Motion*.bin``).

Message layout (Harp protocol; harp-tech/csv_converter)::

    [msgType u8][length u8][address u8][port u8][payloadType u8]
    [seconds u32][micros/32 u16]          # present when payloadType & 0x10
    [payload ...][checksum u8]            # checksum = sum(all previous bytes) & 0xFF

``length`` counts every byte after itself, checksum included.

Parsing is two passes: a cheap sequential walk to find message offsets (lengths
vary, so this can't be vectorised), then vectorised gathering per
(length, payloadType) group with numpy.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

HAS_TIMESTAMP = 0x10

# payloadType & ~0x10 -> numpy dtype (little-endian)
PAYLOAD_DTYPES: dict[int, np.dtype] = {
    0x01: np.dtype("<u1"),
    0x02: np.dtype("<u2"),
    0x04: np.dtype("<u4"),
    0x08: np.dtype("<u8"),
    0x81: np.dtype("<i1"),
    0x82: np.dtype("<i2"),
    0x84: np.dtype("<i4"),
    0x88: np.dtype("<i8"),
    0x44: np.dtype("<f4"),
}

EVENT = 3

# Wear device registers (csv_converter Wear.DeviceRegisters.csv)
REG_MOTION = 34
REG_MISC = 35
REG_CAM0 = 36
REG_CAM1 = 37

MOTION_COLUMNS = (
    "acc_x", "acc_y", "acc_z",
    "gyr_x", "gyr_y", "gyr_z",
    "mag_x", "mag_y", "mag_z",
    "counter",
)


class HarpDecodeError(ValueError):
    pass


@dataclass
class RegisterData:
    """All messages of one (msg_type, address) pair, in file order."""

    msg_type: int
    address: int
    timestamp: np.ndarray  # float64 seconds on the Harp clock
    values: np.ndarray  # (n, n_elements), payload dtype
    file_index: np.ndarray  # message ordinal within the file, for stable ordering


def message_offsets(buf: bytes | np.ndarray) -> np.ndarray:
    """Byte offsets of every complete message. Raises if trailing bytes are truncated."""
    b = memoryview(buf) if isinstance(buf, bytes) else memoryview(np.ascontiguousarray(buf))
    n = len(b)
    offsets = []
    append = offsets.append
    i = 0
    while i + 2 <= n:
        append(i)
        i += b[i + 1] + 2
    if i != n:
        raise HarpDecodeError(f"truncated message at byte {offsets[-1]} (file length {n})")
    return np.asarray(offsets, dtype=np.int64)


def decode(buf: bytes, *, verify_checksum: bool = True) -> dict[tuple[int, int], RegisterData]:
    """Decode a whole Harp log into per-(msg_type, address) arrays."""
    raw = np.frombuffer(buf, dtype=np.uint8)
    offsets = message_offsets(buf)
    lengths = raw[offsets + 1].astype(np.int64)
    ptypes = raw[offsets + 4]

    parts: dict[tuple[int, int], list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    group_key = lengths * 256 + ptypes
    for key in np.unique(group_key):
        sel = np.flatnonzero(group_key == key)
        length, ptype = int(key // 256), int(key % 256)
        total = length + 2
        rows = raw[offsets[sel, None] + np.arange(total)]  # (m, total)

        if verify_checksum:
            chk = rows[:, :-1].sum(axis=1, dtype=np.uint64) & 0xFF
            bad = np.flatnonzero(chk != rows[:, -1])
            if bad.size:
                raise HarpDecodeError(
                    f"{bad.size} checksum failures, first at byte {offsets[sel[bad[0]]]}"
                )

        has_ts = bool(ptype & HAS_TIMESTAMP)
        base = ptype & ~HAS_TIMESTAMP
        dtype = PAYLOAD_DTYPES.get(base)
        if dtype is None:
            raise HarpDecodeError(f"unknown payload type 0x{ptype:02x}")
        start = 5
        if has_ts:
            sec = rows[:, 5:9].copy().view("<u4").ravel().astype(np.float64)
            sub = rows[:, 9:11].copy().view("<u2").ravel().astype(np.float64)
            ts = sec + sub * 32e-6
            start = 11
        else:
            ts = np.full(len(sel), np.nan)
        payload = rows[:, start:-1]
        if payload.shape[1] % dtype.itemsize:
            raise HarpDecodeError(f"payload size {payload.shape[1]} not a multiple of {dtype}")
        values = payload.copy().view(dtype)

        msg_types = rows[:, 0]
        addrs = rows[:, 2]
        for mt, ad in {(int(m), int(a)) for m, a in zip(msg_types, addrs, strict=True)}:
            m = (msg_types == mt) & (addrs == ad)
            parts.setdefault((mt, ad), []).append((sel[m], ts[m], values[m]))

    out: dict[tuple[int, int], RegisterData] = {}
    for (mt, ad), chunks in parts.items():
        widths = {c[2].shape[1] for c in chunks}
        if len(widths) > 1:
            raise HarpDecodeError(f"register {ad} has varying payload widths {widths}")
        order_idx = np.concatenate([c[0] for c in chunks])
        order = np.argsort(order_idx, kind="stable")
        out[(mt, ad)] = RegisterData(
            msg_type=mt,
            address=ad,
            timestamp=np.concatenate([c[1] for c in chunks])[order],
            values=np.concatenate([c[2] for c in chunks])[order],
            file_index=order_idx[order],
        )
    return out


def decode_file(path: str | Path, **kw) -> dict[tuple[int, int], RegisterData]:
    return decode(Path(path).read_bytes(), **kw)
