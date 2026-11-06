"""Device-to-body axis mapping per connection type (wired / wireless board).

The legacy features (``features.features``) hard-code the MATLAB findFeatures* choices per connection. The world
features (``features.world_features``) need only the device axis nearest the body's lateral axis, to split tilt rate
into pitch and roll. Everything mapping-related lives here, so a confirmed mounting changes one table.

Status (LABNOTES iteration 4c, 4f): wireless confirmed 2026-11-06 from the lab's annotated photos (10/6/2025 slides,
wireless 3D arena, board 1) together with the data: x = DV (+x ventral, into the head), z = AP (+z posterior),
y = lateral (+y right); right-handed. The MATLAB comments (x = AP, z = DV) are wrong for this board. Wired: from MATLAB
comments only, unconfirmed.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Connection = Literal["wired", "wireless"]


@dataclass(frozen=True)
class AxisMap:
    """Device axis index (0 = x, 1 = y, 2 = z) and sign of the positive body direction, per body axis."""

    ap: tuple[int, int]  # anterior-posterior, sign: +1 if +device axis points anterior
    dv: tuple[int, int]  # dorsal-ventral, sign: +1 if +device axis points dorsal
    lateral: tuple[int, int]  # sign: +1 if +device axis points to the animal's left
    source: str
    confirmed: bool = False


AXIS_MAPS: dict[str, AxisMap] = {
    # findFeaturesWiredTJT: x_GA "anterior-posterior", y (acc y negated in processData) "dorsal-ventral",
    # gyro y = rotation about DV. Signs not documented (all +1 placeholders).
    "wired": AxisMap(ap=(0, 1), dv=(1, 1), lateral=(2, 1),
                     source="MATLAB findFeaturesWiredTJT comments; signs undocumented"),
    # Lab photos (wireless, 3D arena, board 1; slide "10/6/2025"): board upright on the head, +x into the head and
    # forward-down, +z back-up, +y to the animal's right. Data (dev30, all parts): mean gravity on -x (-0.56...-0.83),
    # ~0 on y, tilt in the x-z plane, gyro y (pitch) largest -> agree. Board 5 annotations conflict between slide
    # versions (x+ up in the "corrected for fiber" version) and with the data; not used.
    "wireless": AxisMap(ap=(2, -1), dv=(0, -1), lateral=(1, -1),
                        source="lab photos 10/6/2025 (wireless 3D, board 1) + data; LABNOTES 4f", confirmed=True),
}


def load_connection_map(path: Path | None) -> dict[str, str]:
    """``{regex on recording name: "wired" | "wireless"}`` from a JSON file; first match wins."""
    if path is None:
        return {}
    m = json.loads(Path(path).read_text())
    bad = {k: v for k, v in m.items() if v not in AXIS_MAPS}
    if bad:
        raise ValueError(f"unknown connection types in {path}: {bad}")
    return m


def connection_of(recording: str, connection_map: dict[str, str], default: str) -> str:
    for pattern, conn in connection_map.items():
        if re.search(pattern, recording, flags=re.IGNORECASE):
            return conn
    return default
