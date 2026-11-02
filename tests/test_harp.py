import struct

import numpy as np
import pytest

from accelcluster import harp


def msg(mtype: int, addr: int, ptype: int, sec: int, sub: int, payload: bytes) -> bytes:
    body = bytes([addr, 255, ptype]) + struct.pack("<IH", sec, sub) + payload
    head = bytes([mtype, len(body) + 1])
    raw = head + body
    return raw + bytes([sum(raw) & 0xFF])


def motion(sec, sub, vals):
    return msg(3, 34, 0x92, sec, sub, struct.pack("<10h", *vals))


def test_decodes_motion_and_pulses_in_file_order():
    buf = (
        msg(3, 37, 0x11, 10, 0, b"\x01")
        + motion(10, 100, range(10))
        + motion(10, 200, [-1] * 9 + [127])
        + msg(3, 37, 0x11, 11, 5, b"\x01")
    )
    d = harp.decode(buf)
    m = d[(3, 34)]
    assert m.values.dtype == np.int16
    np.testing.assert_array_equal(m.values[0], np.arange(10))
    np.testing.assert_array_equal(m.values[1], [-1] * 9 + [127])
    np.testing.assert_allclose(m.timestamp, [10 + 100 * 32e-6, 10 + 200 * 32e-6])
    np.testing.assert_allclose(d[(3, 37)].timestamp, [10.0, 11 + 5 * 32e-6])


def test_checksum_failure_raises():
    bad = bytearray(motion(1, 1, range(10)))
    bad[-1] ^= 0xFF
    with pytest.raises(harp.HarpDecodeError, match="checksum"):
        harp.decode(bytes(bad))


def test_truncated_file_raises():
    with pytest.raises(harp.HarpDecodeError, match="truncated"):
        harp.decode(motion(1, 1, range(10))[:-3])
