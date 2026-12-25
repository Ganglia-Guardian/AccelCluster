"""Vertical behaviour of a session without a clustering model: posture (nose up / down) and vertical movement.

Input: per-window kinematics (``ac-kinematics``).

A window is *moving* when its dynamic acceleration RMS is >= ``MOVE_G`` (exp(-3) g, the legacy features' own move/rest
edge), and *vertical* when it is moving and more than ``SHARE`` of its dynamic acceleration power is along gravity
(1/3 would be isotropic motion; > 1/2 = mostly vertical). Readouts over a set of windows:

- ``vertical_time``: vertical windows / all windows (how much of the time is spent in mostly vertical movement);
- ``vertical_given_moving``: vertical / moving windows (what the movement is like, independent of its amount);
- ``moving_time``: moving / all windows; ``vertical_energy``: Σ a_v² / Σ ‖BA‖² (dominated by the most vigorous windows).

Those describe movement. Rearing and climbing are postures: the head points up, which is in the gravity component. Nose
elevation = angle of the head's anterior axis above horizontal (from ĝ and the board's axis map):

- ``nose_up_time`` / ``nose_down_time``: windows with elevation above +``NOSE_DEG`` / below -``NOSE_DEG`` / all windows.
  Video (021626_2_mitop week 8): nose up = rearing or climbing at walls and columns, nose down = heading down.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .axes import axis_map

MOVE_G = float(np.exp(-3.0))
SHARE = 0.5
NOSE_DEG = 45.0


def window_flags(kin: pd.DataFrame, share: float = SHARE, move_g: float = MOVE_G) -> tuple[np.ndarray, np.ndarray]:
    """(moving, vertical) per row of a kinematics table (columns av2, ah2)."""
    av2, tot = kin["av2"].to_numpy(), kin["av2"].to_numpy() + kin["ah2"].to_numpy()
    moving = tot >= move_g**2
    return moving, moving & (av2 > share * tot)


def nose_elevation(kin: pd.DataFrame, connection: str = "wireless", arena: str = "3d") -> np.ndarray:
    """Degrees above horizontal of the head's anterior axis per window (ĝ points up; columns pitch = -g_x, g_y, g_z)."""
    axis, sign = axis_map(connection, arena).ap
    g = -kin["pitch"].to_numpy() if axis == 0 else kin["g_y" if axis == 1 else "g_z"].to_numpy()
    return np.degrees(np.arcsin(np.clip(sign * g, -1.0, 1.0)))


def vertical_readouts(kin: pd.DataFrame, share: float = SHARE, move_g: float = MOVE_G,
                      nose_deg: float = NOSE_DEG) -> dict[str, float]:
    moving, vertical = window_flags(kin, share, move_g)
    elev = nose_elevation(kin)
    n, nm = len(kin), int(moving.sum())
    tot = float(kin["av2"].sum() + kin["ah2"].sum())
    return {"vertical_time": float(vertical.sum() / n) if n else np.nan,
            "vertical_given_moving": float(vertical.sum() / nm) if nm else np.nan,
            "moving_time": nm / n if n else np.nan,
            "nose_up_time": float((elev > nose_deg).mean()) if n else np.nan,
            "nose_down_time": float((elev < -nose_deg).mean()) if n else np.nan,
            "vertical_energy": float(kin["av2"].sum()) / tot if tot > 0 else np.nan}
