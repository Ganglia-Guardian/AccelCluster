from pathlib import Path

from accelcluster.discover import discover


def _touch(p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"")


def test_two_acquisitions_in_one_folder_become_two_parts_with_matching_files(tmp_path):
    f = tmp_path / "011625_2_open_arena_022525" / "2"
    for iso in ("2025-02-25T10_15_16", "2025-02-25T11_20_50"):
        for name in (f"Harp-Motion{iso}.bin", f"gh_{iso}.avi", f"gh_trackcrop_{iso}.avi",
                     f"gh_timestamps_{iso}.csv", f"mouse_centroid{iso}.csv"):
            _touch(f / name)
    parts = discover(tmp_path)
    assert [p.part_id for p in parts] == ["011625_2_open_arena_022525__2__2025-02-25T10_15_16",
                                          "011625_2_open_arena_022525__2__2025-02-25T11_20_50"]
    for p in parts:
        iso = p.part_id.rsplit("__", 1)[1]
        assert all(iso in q.name for q in (p.gh_video, p.gh_trackcrop, p.gh_timestamps, p.centroid))


def test_companions_named_a_second_later_match_and_an_aborted_log_gets_none(tmp_path):
    f = tmp_path / "012125_16_3D_arenaL_030725" / "3"
    _touch(f / "Harp-Motion2025-03-07T13_49_42.bin")  # aborted acquisition: no camera files
    _touch(f / "Harp-Motion2025-03-07T14_44_19.bin")
    for name in ("gh_timestamps_2025-03-07T14_44_20.csv", "gh_trackcrop_2025-03-07T14_44_20.avi",
                 "mouse_centroid2025-03-07T14_44_20.csv"):
        _touch(f / name)
    first, second = discover(tmp_path)
    assert first.centroid is None and first.gh_timestamps is None and first.gh_trackcrop is None
    assert second.centroid.name == "mouse_centroid2025-03-07T14_44_20.csv"
    assert second.gh_trackcrop is not None and second.gh_timestamps is not None


def test_single_acquisition_keeps_its_folder_part_id(tmp_path):
    f = tmp_path / "021125_20_3D_arenaL_061025"
    _touch(f / "Harp-Motion2025-06-10T08_39_11.bin")
    _touch(f / "mouse_centroid2025-06-10T08_39_11.csv")
    (p,) = discover(tmp_path)
    assert p.part_id == "021125_20_3D_arenaL_061025" and p.centroid is not None


def test_copies_of_a_log_are_skipped_and_the_recording_is_found_below_a_session_folder(tmp_path):
    rec = tmp_path / "Session 1" / "022825_22_restricted_arena_3_12_25"
    (rec / "1").mkdir(parents=True)
    (rec / "1" / "Harp-Motion2025-03-12T09_00_00.bin").write_bytes(b"x" * 10)
    copy = rec / "cluster_output" / "1"
    copy.mkdir(parents=True)
    (copy / "Harp-Motion2025-03-12T09_00_00.bin").write_bytes(b"x" * 10)
    excluded: list[dict] = []
    (p,) = discover(tmp_path, excluded=excluded)
    assert p.recording == "022825_22_restricted_arena_3_12_25"
    assert "cluster_output" not in str(p.harp_bin) and len(excluded) == 1
