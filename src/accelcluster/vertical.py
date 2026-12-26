"""Vertical behaviour of a session without a clustering model: up, down, and vertical movement.

ON HOLD (2026-12-25): the walking reference and the fixed ``PITCH_DEG`` are conventions, not derived from the
data; not to be used for results (LABNOTES, "Where the tilt drift comes from").

Input: per-window kinematics (``ac-kinematics``). Two kinds of vertical behaviour, and their union:

**Pitch** (rearing, climbing, peering down, heading downhill): angle of the long axis above horizontal, from gravity
on the board. The board is on the head. In video (LABNOTES, "Vertical measure, second look") pitched up was mostly the
whole body rearing or climbing; pitched down was the head, with the body often level (peering, sniffing, grooming).

- ``pitched_up_time`` / ``pitched_down_time``: windows pitched more than ``PITCH_DEG`` up / down (closer to vertical
  than to horizontal) / all windows; ``pitched_time``: either.

Boards sit at a different angle on each animal (up to ~60 degrees apart), so pitch means nothing before levelling:
``level_rotation`` gives one rotation per animal that puts its walking posture on the flat floor at 0.

**Vertical movement**: a window is *moving* when its dynamic acceleration RMS is >= ``MOVE_G`` (exp(-3) g, the legacy
features' own move/rest edge), and moves *vertically* when more than ``SHARE`` of its dynamic power is along gravity
(1/3 would be isotropic; > 1/2 = mostly vertical). Independent of the mounting.

- ``vertical_move_time``: such windows / all windows; ``vertical_given_moving``: / moving windows;
- ``moving_time``: moving / all windows; ``vertical_energy``: sum a_v^2 / sum |BA|^2 (few vigorous windows dominate).

``vertical_time``: pitched up, pitched down or moving vertically / all windows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .axes import axis_map

MOVE_G = float(np.exp(-3.0))
SHARE = 0.5
PITCH_DEG = 45.0


def window_flags(kin: pd.DataFrame, share: float = SHARE, move_g: float = MOVE_G) -> tuple[np.ndarray, np.ndarray]:
    """(moving, moving vertically) per row of a kinematics table (columns av2, ah2)."""
    av2, tot = kin["av2"].to_numpy(), kin["av2"].to_numpy() + kin["ah2"].to_numpy()
    moving = tot >= move_g**2
    return moving, moving & (av2 > share * tot)


def gravity(kin: pd.DataFrame) -> np.ndarray:
    """(n, 3) unit up-vector in board axes (columns pitch = -g_x, g_y, g_z)."""
    return np.column_stack([-kin["pitch"], kin["g_y"], kin["g_z"]]).astype(float)


def _axis(spec: tuple[int, int]) -> np.ndarray:
    v = np.zeros(3)
    v[spec[0]] = spec[1]
    return v


def level_rotation(ref: pd.DataFrame, connection: str = "wireless", arena: str = "3d") -> np.ndarray:
    """Smallest rotation R that takes the median gravity of the reference windows (walking on a flat floor) onto the
    board's dorsal axis; levelled gravity is ``gravity(kin) @ R.T``."""
    if ref.empty:
        raise ValueError("no reference windows to level with")
    g = np.median(gravity(ref), axis=0)
    g /= np.linalg.norm(g)
    up = _axis(axis_map(connection, arena).dv)
    c = float(g @ up)
    if c < -0.99:
        raise ValueError("reference gravity points to the ventral side: wrong axis map?")
    x, y, z = np.cross(g, up)
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + k + k @ k / (1 + c)


def body_pitch(kin: pd.DataFrame, level: np.ndarray | None = None, connection: str = "wireless",
               arena: str = "3d") -> np.ndarray:
    """Degrees of the long axis above horizontal per window (+ up, - down); board angle not removed if no ``level``."""
    g = gravity(kin) if level is None else gravity(kin) @ level.T
    return np.degrees(np.arcsin(np.clip(g @ _axis(axis_map(connection, arena).ap), -1.0, 1.0)))


def vertical_readouts(kin: pd.DataFrame, level: np.ndarray | None, share: float = SHARE, move_g: float = MOVE_G,
                      pitch_deg: float = PITCH_DEG) -> dict[str, float]:
    moving, vert = window_flags(kin, share, move_g)
    p = body_pitch(kin, level)
    up, down = p > pitch_deg, p < -pitch_deg
    n, nm = len(kin), int(moving.sum())
    tot = float(kin["av2"].sum() + kin["ah2"].sum())

    def of(x: np.ndarray, m: int) -> float:
        return float(x.sum() / m) if m else np.nan

    return {"vertical_time": of(up | down | vert, n), "pitched_time": of(up | down, n),
            "pitched_up_time": of(up, n), "pitched_down_time": of(down, n),
            "vertical_move_time": of(vert, n), "vertical_given_moving": of(vert, nm), "moving_time": of(moving, n),
            "vertical_energy": float(kin["av2"].sum()) / tot if tot > 0 else np.nan}
