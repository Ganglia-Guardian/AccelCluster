"""End to end on synthetic raw recordings: Harp logs, tracking video, centroid -> results and clips."""

import json
import struct

import av
import numpy as np
import pandas as pd
import pytest

from accelcluster import pipeline
from accelcluster.pipeline import Stages, nearest_level, run_pipeline
from accelcluster.results import state_groups

CFG = {"method": "hmm_windows", "n_states": 3, "kappa": 10.0, "n_init": 1, "n_iter": 10}


def _msg(addr, ptype, t, payload):
    sec = int(t)
    body = bytes([addr, 255, ptype]) + struct.pack("<IH", sec, int((t - sec) / 32e-6)) + payload
    raw = bytes([3, len(body) + 1]) + body
    return raw + bytes([sum(raw) & 0xFF])


def _recording(folder, iso, seconds, off_from=None, seed=0):
    """Activity alternates every 10 s; the board lies level and silent from ``off_from`` on."""
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True)
    n = seconds * 200
    t = np.arange(n) / 200
    active = (t // 10).astype(int) % 2 == 1
    on = t < (off_from if off_from is not None else seconds)
    acc = np.where(on[:, None], [-0.9, 0.1, 0.4], [0.0, 0.05, 1.0])
    acc = acc + rng.normal(0, 1, (n, 3)) * np.where(on, np.where(active, 0.4, 0.02), 0.002)[:, None]
    gyr = rng.normal(0, 1, (n, 3)) * np.where(on, np.where(active, 80, 3), 0.06)[:, None]
    v = np.zeros((n, 10), dtype=np.int64)
    v[:, :3], v[:, 3:6] = np.round(acc * 8192), np.round(gyr * 32.768)
    v[:, 9] = np.arange(n) % 128
    v = np.clip(v, -32768, 32767)
    ev = [(100 + x, _msg(34, 0x92, 100 + x, struct.pack("<10h", *r))) for x, r in zip(t, v.tolist(), strict=True)]
    frames = seconds * 30
    ev += [(100 + k / 30, _msg(37, 0x11, 100 + k / 30, b"\x01")) for k in range(frames)]
    (folder / f"Harp-Motion{iso}.bin").write_bytes(b"".join(m for _, m in sorted(ev, key=lambda e: e[0])))
    xy = 100 + np.cumsum(rng.normal(0, 1, (frames, 2)), axis=0)
    track = pd.DataFrame(np.c_[np.zeros((frames, 4)), xy])
    track.to_csv(folder / f"mouse_centroid{iso}.csv", header=False, index=False)
    with av.open(str(folder / f"gh_trackcrop_{iso}.avi"), "w") as c:
        s = c.add_stream("mpeg4", rate=30)
        s.width, s.height, s.pix_fmt = 100, 100, "yuv420p"
        for k in range(frames):
            f = av.VideoFrame.from_ndarray(np.full((100, 100, 3), k % 250, dtype=np.uint8), format="rgb24")
            for p in s.encode(f):
                c.mux(p)
        for p in s.encode():
            c.mux(p)


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    root = tmp_path_factory.mktemp("raw")
    _recording(root / "011111_1" / "011111_1_open_arena_010126", "2026-01-01T10_00_00", 90, seed=1)
    _recording(root / "011111_2" / "011111_2_3d_arena_h_010126" / "1min_1", "2026-01-01T11_00_00", 90, seed=2)
    _recording(root / "011111_2" / "011111_2_3d_arena_h_010226", "2026-01-02T11_00_00", 70, off_from=0, seed=3)
    return root


@pytest.fixture(scope="module")
def cohort(raw, tmp_path_factory):
    out = tmp_path_factory.mktemp("out")
    run_pipeline(raw, out, "r", cohort=True, config=CFG, kinematic=2, clips_seconds=2, jobs=1)
    return out


def test_cohort_end_to_end(cohort):
    df = pd.read_csv(cohort / "results" / "r" / "cluster_detail_results.csv")
    assert len(df) == 600 and set(df["mouse"]) == {"011111_1", "011111_2"}  # 2 x 90 s; the board-off session is gone
    assert not df["recording"].str.contains("010226").any()
    assert set(df["kinematic_group"]) == {1, 2} and df["time_in_session_min"].max() < 1.5
    q = {p["part_id"]: p for p in json.loads((cohort / "results/r/qc_report.json").read_text())["parts"]}
    off = q["011111_2_3d_arena_h_010226"]
    assert off["windows_board_off"] == 233 and off["windows_dropped"] == 0 and off["windows_kept"] == 0
    seg = pd.read_csv(cohort / "results/r/clips/kinematic_group/segments.csv")
    with av.open(str(cohort / "results/r/clips/kinematic_group/cluster_001.mp4")) as c:
        n = sum(1 for _ in c.decode(video=0))
    own = seg[seg["cluster"] == 1]
    assert n == own["frames"].sum() + 6 * len(own) and own["frames"].sum() == 60


def test_second_run_skips_everything_and_a_new_model_only_reclusters(raw, cohort, capsys):
    capsys.readouterr()
    run_pipeline(raw, cohort, "r", cohort=True, config=CFG, kinematic=2, clips_seconds=2, jobs=1)
    assert ": done" not in capsys.readouterr().out
    run_pipeline(raw, cohort, "r", cohort=True, config={**CFG, "n_states": 4}, kinematic=2, jobs=1)
    text = capsys.readouterr().out
    assert "cluster:r: done; levels:r: done; results:r: done" in text and text.count(": done") == 3
    assert pd.read_csv(cohort / "results/r/cluster_library.csv")["state"].max() == 4


def test_frozen_model_labels_a_new_animal(raw, cohort, tmp_path):
    d = cohort / "clusters" / "r"
    res = run_pipeline(raw / "011111_1", tmp_path, "frozen", model=d / "model.pkl", levels=d / "model_levels.pkl",
                       kinematic=2, jobs=1)
    a = pd.read_csv(res / "cluster_detail_results.csv")
    assert len(a) == 300 and set(a["kinematic_group"]) <= {1, 2} and not (tmp_path / "clusters").exists()


def test_never_writes_into_the_raw_data(raw):
    with pytest.raises(SystemExit, match="inside the raw data"):
        run_pipeline(raw, raw / "out", "r", cohort=True)


def test_an_interrupted_stage_is_rerun(tmp_path, monkeypatch):
    monkeypatch.setitem(pipeline.CODE_FILES, "x", [])
    f = tmp_path / "f"
    f.write_text("stale")

    def fail():
        raise RuntimeError

    assert Stages(tmp_path, 1).run("x", 1, f, lambda: None)
    with pytest.raises(RuntimeError):
        Stages(tmp_path, 1).run("x", 2, f, fail)
    assert Stages(tmp_path, 1).run("x", 1, f, lambda: None)


def test_groups_follow_the_model_state():
    levels = {"graphs": {"kinematic": {2: np.array([0, 1, 1]), 5: np.arange(5)}}}
    assert nearest_level(levels, "kinematic", 3) == 2
    assert state_groups(levels, "kinematic", 2, np.array([0, 1, 3]), 3).tolist() == [0, 1, 2]
    with pytest.raises(ValueError, match="states"):
        state_groups(levels, "kinematic", 2, np.array([1]), 4)
