import json
from pathlib import Path

import numpy as np
import pandas as pd

from accelcluster.dataset import CohortDataset, open_dataset


def _animal(root: Path, mouse: str, part_ids: list[str]) -> None:
    d = root / mouse
    parts = []
    rows = []
    for pid in part_ids:
        (d / "decoded" / pid).mkdir(parents=True)
        pd.DataFrame({"t": np.arange(30) / 30.0}).to_parquet(d / "decoded" / pid / "cam_pulses.parquet")
        parts.append({"part_id": pid, "recording": pid.split("__")[0], "centroid": None})
        for k in range(3):
            rows.append({"window": len(rows), "part_id": pid, "recording": pid.split("__")[0],
                         "t_start": 0.3 * k, "t_end": 0.3 * k + 0.29})
    (d / "decode.manifest.json").write_text(json.dumps({"parts": parts}))
    pd.DataFrame(rows).to_parquet(d / "windows.parquet")
    np.save(d / "hist.npy", np.ones((len(rows), 4)))
    (d / "windows.manifest.json").write_text(json.dumps({"bin_counts": [2, 2]}))


def test_cohort_prefixes_part_ids_only_when_they_repeat_across_animals(tmp_path):
    _animal(tmp_path / "a", "m1", ["3d_arena_h_wk6__1"])
    _animal(tmp_path / "a", "m2", ["3d_arena_h_wk6__1"])  # same folder names in two animals
    ds = open_dataset(tmp_path / "a")
    assert isinstance(ds, CohortDataset) and ds.prefixed
    assert [p.part_id for p in ds.parts] == ["m1/3d_arena_h_wk6__1", "m2/3d_arena_h_wk6__1"]
    assert set(ds.windows["part_id"]) == {p.part_id for p in ds.parts}
    assert all(p.decoded.exists() for p in ds.parts)
    frames = ds.windows_to_frames(np.arange(1, len(ds.windows) + 1))
    assert sorted(frames) == sorted(p.part_id for p in ds.parts) and frames["m2/3d_arena_h_wk6__1"][0] == 4

    _animal(tmp_path / "b", "m1", ["m1_open__1"])
    _animal(tmp_path / "b", "m2", ["m2_open__1"])
    ds = open_dataset(tmp_path / "b")
    assert not ds.prefixed and [p.part_id for p in ds.parts] == ["m1_open__1", "m2_open__1"]
