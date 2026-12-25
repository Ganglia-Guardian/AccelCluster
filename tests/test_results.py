import json

import numpy as np
import pandas as pd

from accelcluster.results import COLUMNS, detail_table, group_labels, library_table


class _DS:
    def __init__(self, out):
        self.out = out
        n = 8
        self.windows = pd.DataFrame({
            "window": np.arange(n),
            "part_id": ["021125_20_open_arena_053025__1h45mins"] * 4 + ["021125_20_3D_arenaL"] * 4,
            "recording": ["021125_20_open_arena_053025"] * 4 + ["021125_20_3D_arenaL_061025"] * 4,
            "t_start": np.r_[100 + 0.3 * np.arange(4), 900 + 0.3 * np.arange(4)],
            "t_end": np.r_[100.295 + 0.3 * np.arange(4), 900.295 + 0.3 * np.arange(4)],
            "frame_start": np.arange(n) * 9, "frame_end": np.arange(n) * 9 + 9,
            "centroid_speed": np.arange(n, dtype=float)})

    def mouse_of(self, part_id):
        return part_id[:9]


def test_detail_table_keeps_the_matlab_columns_first_and_maps_groups(tmp_path):
    ds = _DS(tmp_path)
    ds.windows.to_parquet(tmp_path / "windows.parquet")
    parts = ds.windows.groupby(["part_id", "recording"]).size().reset_index()
    (tmp_path / "decode.manifest.json").write_text(json.dumps(
        {"parts": [{**p, "start": "2025-06-10T10:00:00"} for p in parts[["part_id", "recording"]].to_dict("records")]}))
    fine = np.array([1, 1, 2, 2, 3, 3, 3, 1])
    levels = {"labels": fine, "graphs": {"kinematic": {2: np.array([0, 0, 1])}, "transition": {2: np.array([1, 0, 0])}}}
    kin = group_labels(levels, "kinematic", 2, 8)
    df = detail_table(ds, fine, kin, group_labels(levels, "transition", 2, 8))
    assert list(df.columns) == COLUMNS and list(df.columns[:3]) == ["ClusterIdx", "Timestamp", "Folder_Name"]
    assert list(df["kinematic_group"]) == [1, 1, 1, 1, 2, 2, 2, 1]
    assert df["arena"].iloc[0] == "open" and df["arena"].iloc[-1] == "3d_low" and df["mouse"].iloc[0] == "021125_20"
    np.testing.assert_allclose(df["time_in_session_min"].iloc[:4], 0.3 * np.arange(4) / 60)
    lib = library_table(df).set_index("state")
    assert lib.loc[3, "windows"] == 3 and lib.loc[3, "kinematic_group"] == 2
    assert lib.loc[3, "kinematic_group_purity"] == 1
    assert abs(lib.loc[1, "median_bout_s"] - 0.45) < 1e-12  # bouts of state 1: 2 windows and 1 window
