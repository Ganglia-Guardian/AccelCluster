"""Device-to-body axis mapping per connection type (wired / wireless board).

The legacy features (``features.features``) hard-code the MATLAB findFeatures* choices per connection. The world
features (``features.world_features``) need only the device axis nearest the body's lateral axis, to split tilt rate
into pitch and roll. Everything mapping-related lives here, so a confirmed mounting changes one table.

Status (LABNOTES iteration 4c): from MATLAB code comments only, and the wireless entry is contradicted by the data
(gravity mostly on device x, ~0 on y): lateral = y agrees with the data, AP = x / DV = z do not. Awaiting lab
documentation of board orientation and mounting site.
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
    lateral: tuple[int, int]  # sign unknown on both boards (+1 placeholder)
    source: str
    confirmed: bool = False


AXIS_MAPS: dict[str, AxisMap] = {
    # findFeaturesWiredTJT: x_GA "anterior-posterior", y (acc y negated in processData) "dorsal-ventral",
    # gyro y = rotation about DV. Signs not documented.
    "wired": AxisMap(ap=(0, 1), dv=(1, 1), lateral=(2, 1),
                     source="MATLAB findFeaturesWiredTJT comments; signs undocumented"),
    # findFeaturesWirelessTJT: "-x_GA ... (positive is posterior)" -> +x anterior; "-z ... (positive is ventral)"
    # -> +z dorsal; gyro "transformed to z axis on wireless". Data: lateral = y holds; AP/DV assignment doesn't.
    "wireless": AxisMap(ap=(0, 1), dv=(2, 1), lateral=(1, 1),
                        source="MATLAB findFeaturesWirelessTJT comments; AP/DV contradicted by data (LABNOTES 4c)"),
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
