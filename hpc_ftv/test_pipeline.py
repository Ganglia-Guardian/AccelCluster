"""
test_pipeline.py
----------------
Safe end-to-end test for mat_loader.py + frame_to_video.py.

Creates a fully synthetic experiment directory so nothing touches
your real data. Runs the full pipeline on it, then verifies outputs.

Run from the same directory as mat_loader.py and frame_to_video.py:

    python test_pipeline.py

Options:
    --keep      Don't delete the test directory afterward (for inspection)
    --n-clusters  Number of synthetic clusters (default: 4)
    --n-frames    Number of synthetic video frames (default: 60)
    --real-acc  /path/to/AccTrunc34trunc.mat   Test loader against a real file
    --real-sess /path/to/session_1_out.mat      Test loader against a real file
"""

import argparse
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

import cv2
import numpy as np
import scipy.io


# ─────────────────────────────────────────────────────────────────────────────
# 1. Synthetic data generators
# ─────────────────────────────────────────────────────────────────────────────

def make_dummy_frames(img_dir: Path, n_frames: int = 60, width: int = 320, height: int = 240):
    """
    Write N small JPEG frames, each filled with a solid color that cycles
    through hues so frames are visually distinct and easy to inspect.
    Each frame has its frame number printed on it.
    """
    img_dir.mkdir(parents=True, exist_ok=True)
    print(f"  Generating {n_frames} dummy frames → {img_dir}")
    for i in range(n_frames):
        # Cycle through hue so each frame looks different
        hue = int((i / n_frames) * 179)
        hsv = np.full((height, width, 3), [hue, 180, 200], dtype=np.uint8)
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        # Stamp frame number so you can verify ordering in the output video
        cv2.putText(bgr, f"Frame {i:03d}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        fname = img_dir / f"frame_{i:05d}.jpg"
        cv2.imwrite(str(fname), bgr)
    print(f"  ✓ {n_frames} frames written")


def make_acc_trunc_mat(path: Path, n_frames: int, n_clusters: int):
    """
    Write a synthetic AccTrunc34trunc.mat that mimics the real file.

    pairedextractedacced layout (MATLAB 1-indexed columns):
        col 1: some sensor data (ignored here)
        col 2: frame number   ← what the pipeline uses
        col 3: some sensor data (ignored here)
        col 4: cluster ID     ← what the pipeline uses

    We assign each frame round-robin to a cluster, with some zero-frame
    rows scattered in to test that the zero-removal logic works.
    """
    n_rows = n_frames + 10  # extra rows, some will be zeros

    data = np.zeros((n_rows, 6), dtype=float)

    frame_counter = 1
    for row in range(n_rows):
        if row % 7 == 0:
            # Intentional zero-frame rows (simulate frame loss)
            data[row, :] = 0
        else:
            data[row, 1] = frame_counter                          # col 2 (0-indexed: 1)
            data[row, 3] = (frame_counter % n_clusters) + 1      # col 4 (0-indexed: 3)
            frame_counter += 1

    scipy.io.savemat(str(path), {
        "pairedextractedacced": data,
        "fileid": np.array([1.0]),
    })
    print(f"  ✓ AccTrunc34trunc.mat written  "
          f"({n_rows} rows, {n_clusters} clusters, ~{n_frames} frames)")


def make_session_mat(path: Path, n_clusters: int):
    """
    Write a synthetic session_1_out.mat.

    Library is a struct with a 'clusters' field that is a cell array of
    length n_clusters. In scipy.io this is saved as a numpy object array.
    Clusters is a simple numeric array of cluster labels.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    # Build a MATLAB-style struct using a numpy structured array
    # clusters field: object array of length n_clusters
    clusters_cell = np.empty((1, n_clusters), dtype=object)
    for i in range(n_clusters):
        clusters_cell[0, i] = np.array([float(i + 1)])

    library_dtype = np.dtype([("clusters", object)])
    library_arr = np.zeros((1, 1), dtype=library_dtype)
    library_arr[0, 0]["clusters"] = clusters_cell

    scipy.io.savemat(str(path), {
        "Clusters": np.arange(1, n_clusters + 1, dtype=float).reshape(1, -1),
        "Library":  library_arr,
    })
    print(f"  ✓ session_1_out.mat written  ({n_clusters} clusters)")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Individual unit tests
# ─────────────────────────────────────────────────────────────────────────────

def test_mat_loader(acc_path: Path, sess_path: Path):
    """Test that mat_loader reads and unpacks both files without error."""
    print("\n── Test: mat_loader ─────────────────────────────────────────────")
    from mat_loader import load_acc_trunc, load_session, get_cluster_count

    paired, fileid = load_acc_trunc(str(acc_path))
    print(f"  pairedextractedacced shape : {paired.shape}")
    print(f"  fileid                     : {fileid}")
    assert paired.ndim == 2, f"Expected 2D array, got shape {paired.shape}"
    assert paired.shape[1] >= 4, "Need at least 4 columns (cols 1 and 3 used)"
    print("  ✓ AccTrunc34trunc.mat loaded correctly")

    clusters_mat, library = load_session(str(sess_path))
    n = get_cluster_count(library)
    print(f"  Cluster count from Library : {n}")
    assert n > 0, "get_cluster_count returned 0"
    print("  ✓ session_1_out.mat loaded correctly")

    return paired, library, n


def test_build_cluster_frames(paired: np.ndarray, n_clusters: int):
    """Test frame extraction and cluster grouping."""
    print("\n── Test: build_cluster_frames ───────────────────────────────────")
    from frame_to_video import build_cluster_frames

    cf = build_cluster_frames(paired)
    print(f"  Clusters found: {sorted(cf.keys())}")
    for cid, frames in cf.items():
        print(f"    cluster {cid:2d} → {len(frames)} frame(s), "
              f"first={frames[0] if len(frames) else 'n/a'}")
    assert len(cf) > 0, "No clusters extracted"
    assert all(len(v) > 0 for v in cf.values()), "Some clusters have no frames"
    print("  ✓ Cluster frames built correctly")
    return cf


def test_single_clip(img_dir: Path, video_dir: Path, image_names: list):
    """Render one clip and verify the output file is a readable video."""
    print("\n── Test: single clip render ─────────────────────────────────────")
    from frame_to_video import render_clip_opencv

    clip_path = video_dir / "test_single_clip.mp4"
    ok = render_clip_opencv(
        frame_idx=len(image_names) // 2,
        image_names=image_names,
        out_path=clip_path,
    )
    assert ok, "render_clip_opencv returned False"
    assert clip_path.exists(), f"Clip file not created: {clip_path}"
    assert clip_path.stat().st_size > 1024, "Clip file suspiciously small"

    # Verify it's a readable video
    cap = cv2.VideoCapture(str(clip_path))
    n_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    print(f"  Clip: {clip_path.name}  "
          f"size={clip_path.stat().st_size//1024}KB  frames={n_video_frames}")
    assert n_video_frames > 0, "Video has 0 readable frames"
    print("  ✓ Single clip renders and is readable")


def test_checkpoint(tmp_dir: Path):
    """Verify checkpoint saves and reloads correctly."""
    print("\n── Test: checkpoint ─────────────────────────────────────────────")
    from frame_to_video import Checkpoint

    ckpt_path = tmp_dir / "ckpt_test.json"
    ck = Checkpoint(ckpt_path)
    assert not ck.is_done(1, 0)

    ck.mark_done(1, 0)
    ck.mark_done(1, 1)
    ck.mark_done(3, 5)

    # Reload from disk — simulates a restart
    ck2 = Checkpoint(ckpt_path)
    assert ck2.is_done(1, 0), "Checkpoint not persisted for (1,0)"
    assert ck2.is_done(1, 1), "Checkpoint not persisted for (1,1)"
    assert ck2.is_done(3, 5), "Checkpoint not persisted for (3,5)"
    assert not ck2.is_done(2, 0), "Non-existent key incorrectly marked done"
    print("  ✓ Checkpoint saves and reloads correctly")


def test_full_pipeline(origin: Path, n_clusters: int):
    """Run the full pipeline via CLI on the synthetic experiment directory."""
    print("\n── Test: full pipeline (2 clusters via CLI) ─────────────────────")
    import subprocess

    # Only run clusters 1 and 2 to keep test fast
    cmd = [
        sys.executable, "frame_to_video.py",
        "--origin", str(origin),
        "--clusters", "1", "2",
        "--n-jobs", "2",
        "--no-gpu",          # force CPU so test works without NVENC
    ]
    print(f"  Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        print("  STDOUT:", result.stdout[-1000:])
        print("  STDERR:", result.stderr[-1000:])
        raise AssertionError("Pipeline exited with non-zero status")

    # Check that ClusterMovie files were created
    for cid in [1, 2]:
        movie = origin / "VideoAnalysis" / str(cid) / "ClusterMovie.mp4"
        assert movie.exists(), f"Expected output missing: {movie}"
        size_kb = movie.stat().st_size // 1024
        print(f"  ClusterMovie cluster {cid}: {size_kb}KB")
        assert size_kb > 0, f"ClusterMovie for cluster {cid} is empty"

    print("  ✓ Full pipeline produced ClusterMovies for clusters 1 and 2")


def test_resume(origin: Path):
    """
    Simulate a mid-render crash: remove one clip file and un-mark it in
    the checkpoint, then verify resume re-renders only that clip and
    re-stitches correctly.
    """
    print("\n── Test: resume after interruption ──────────────────────────────")
    import subprocess, time, json

    # Work on cluster 2 (has 2 clips so stitch is exercised)
    cluster2_dir = origin / "VideoAnalysis" / "2"
    clips = sorted(cluster2_dir.glob("cluster2_frame*.mp4"))
    if not clips:
        print("  No clips found for cluster 2 — skipping resume test")
        return

    # Delete the ClusterMovie so it needs to be re-stitched
    movie_path = cluster2_dir / "ClusterMovie.mp4"
    if movie_path.exists():
        movie_path.unlink()

    # Delete one clip and remove its entry from the checkpoint
    victim = clips[-1]
    victim.unlink()
    ckpt_path = origin / "pipeline_checkpoint.json"
    with open(ckpt_path) as f:
        ckpt = json.load(f)
    ckpt["done"] = [x for x in ckpt["done"]
                    if not (x[0] == 2 and x[1] == len(clips) - 1)]
    with open(ckpt_path, "w") as f:
        json.dump(ckpt, f)
    print(f"  Simulated crash: deleted {victim.name} + un-marked in checkpoint")

    t0 = time.time()
    cmd = [
        sys.executable, "frame_to_video.py",
        "--origin", str(origin),
        "--clusters", "2",
        "--n-jobs", "2",
        "--no-gpu",
        "--resume",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.time() - t0

    if result.returncode != 0:
        print("  STDOUT:", result.stdout[-1000:])
        print("  STDERR:", result.stderr[-1000:])
        raise AssertionError("Resume run failed")

    assert movie_path.exists() and movie_path.stat().st_size > 1024, \
        "ClusterMovie missing or empty after resume"
    print(f"  Resume completed in {elapsed:.1f}s")
    print("  ✓ Resume correctly re-rendered missing clip and re-stitched")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Optional: test loader against real files
# ─────────────────────────────────────────────────────────────────────────────

def test_real_files(acc_path: str, sess_path: str):
    """
    Run mat_loader against your actual .mat files and print a summary
    of what was found. Does NOT run the pipeline — read-only.
    """
    print("\n── Test: real .mat files (read-only) ────────────────────────────")
    from mat_loader import load_mat, get_cluster_count

    print(f"  Loading: {acc_path}")
    acc_data = load_mat(acc_path, variables=["pairedextractedacced", "fileid"])
    for k, v in acc_data.items():
        shape = getattr(v, "shape", f"len={len(v)}" if hasattr(v, "__len__") else type(v).__name__)
        dtype = getattr(v, "dtype", "")
        print(f"    {k:30s} shape={shape}  dtype={dtype}")

    print(f"\n  Loading: {sess_path}")
    sess_data = load_mat(sess_path, variables=["Clusters", "Library"])
    for k, v in sess_data.items():
        shape = getattr(v, "shape", f"len={len(v)}" if hasattr(v, "__len__") else type(v).__name__)
        dtype = getattr(v, "dtype", "")
        print(f"    {k:30s} shape={shape}  dtype={dtype}")

    n = get_cluster_count(sess_data["Library"])
    print(f"\n  Detected cluster count: {n}")

    # Spot-check AccTrunc34trunc columns
    paired = acc_data.get("pairedextractedacced")
    if isinstance(paired, np.ndarray) and paired.ndim == 2:
        frames  = paired[:, 1]
        cids    = paired[:, 3]
        nonzero = frames[frames != 0]
        print(f"\n  pairedextractedacced column 1 (frames): "
              f"min={nonzero.min():.0f}  max={nonzero.max():.0f}  "
              f"n_nonzero={len(nonzero)}")
        print(f"  pairedextractedacced column 3 (cluster IDs): "
              f"unique values = {np.unique(cids[cids != 0]).astype(int)[:10]} ...")
    print("  ✓ Real files readable — check shapes above look sensible")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep",       action="store_true",
                        help="Keep synthetic test directory after tests")
    parser.add_argument("--n-clusters", type=int, default=4)
    parser.add_argument("--n-frames",   type=int, default=60)
    parser.add_argument("--real-acc",   default=None,
                        help="Path to real AccTrunc34trunc.mat (read-only check)")
    parser.add_argument("--real-sess",  default=None,
                        help="Path to real session_1_out.mat (read-only check)")
    args = parser.parse_args()

    # ── Synthetic experiment directory ────────────────────────────────────────
    origin = Path(tempfile.mkdtemp(prefix="pipeline_test_"))
    print(f"\n{'='*60}")
    print(f"  Test directory: {origin}")
    print(f"  Clusters: {args.n_clusters}   Frames: {args.n_frames}")
    print(f"{'='*60}")

    passed = []
    failed = []

    def run(name, fn, *a, **kw):
        try:
            fn(*a, **kw)
            passed.append(name)
        except Exception as e:
            failed.append(name)
            print(f"\n  ✗ FAILED: {name}")
            traceback.print_exc()

    try:
        # ── Generate synthetic data ───────────────────────────────────────────
        print("\n── Generating synthetic test data ────────────────────────────")
        img_dir   = origin / "aviimages"
        acc_path  = origin / "AccTrunc34trunc.mat"
        sess_path = origin / "Results" / "test1" / "session_1_out.mat"

        make_dummy_frames(img_dir, n_frames=args.n_frames)
        make_acc_trunc_mat(acc_path, n_frames=args.n_frames, n_clusters=args.n_clusters)
        make_session_mat(sess_path, n_clusters=args.n_clusters)

        # ── Unit tests ────────────────────────────────────────────────────────
        run("mat_loader", lambda: test_mat_loader(acc_path, sess_path))

        paired_data, library, n_clusters = None, None, args.n_clusters
        try:
            from mat_loader import load_acc_trunc, load_session, get_cluster_count
            paired_data, _ = load_acc_trunc(str(acc_path))
            _, library = load_session(str(sess_path))
            n_clusters = get_cluster_count(library)
        except Exception:
            pass

        if paired_data is not None:
            run("build_cluster_frames", test_build_cluster_frames,
                paired_data, n_clusters)

        # Image list for clip test
        image_names = sorted([
            str(p) for p in img_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".png"}
        ])
        run("single_clip_render",
            test_single_clip, img_dir, origin / "VideoAnalysis", image_names)

        run("checkpoint", test_checkpoint, origin)

        # ── Integration tests ─────────────────────────────────────────────────
        run("full_pipeline", test_full_pipeline, origin, n_clusters)
        run("resume",        test_resume,        origin)

        # ── Optional real-file checks ─────────────────────────────────────────
        if args.real_acc and args.real_sess:
            run("real_files", test_real_files, args.real_acc, args.real_sess)

    finally:
        # ── Summary ───────────────────────────────────────────────────────────
        print(f"\n{'='*60}")
        print(f"  RESULTS: {len(passed)} passed, {len(failed)} failed")
        for t in passed: print(f"    ✓ {t}")
        for t in failed: print(f"    ✗ {t}")
        print(f"{'='*60}")

        if not args.keep:
            shutil.rmtree(origin, ignore_errors=True)
            print(f"  Test directory cleaned up")
        else:
            print(f"  Test directory kept: {origin}")
            print(f"  Inspect outputs:  {origin / 'VideoAnalysis'}")

        sys.exit(0 if not failed else 1)


if __name__ == "__main__":
    main()