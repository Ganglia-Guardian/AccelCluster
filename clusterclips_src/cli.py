"""Command line interface for clusterclips."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import framemap, paths, router, video


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="clusterclips",
        description=(
            "Demultiplex behavior video into one video per IMU cluster. Replaces "
            "frametovideoJan26th22.m / tc_frametovideoFeb11th25.m without writing "
            "individual frames to disk."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data-root", type=Path, required=True,
                   help="Collection root, e.g. D:\\collected_half\\042025_3mp")
    p.add_argument("--out", type=Path, default=None,
                   help="Output directory [default: <data-root>/ClusterVideos]")
    p.add_argument("--source", choices=["full", "trackcrop", "both", "blackfly"], default="trackcrop",
                   help="Which video to cut. trackcrop is ~52x smaller; start there.")

    p.add_argument("--fps", type=float, default=30.0,
                   help="Output frame rate. Source is 30; lower values give slow motion "
                        "(the MATLAB wrote 5 fps, i.e. 1/6 speed).")
    p.add_argument("--pad", type=int, default=0, metavar="FRAMES",
                   help="Extra source frames to include on each side of every bin. "
                        "With ~99%% frame coverage this mostly duplicates frames into "
                        "neighbouring clusters.")

    p.add_argument("--clusters", default=None, metavar="SPEC",
                   help='Subset of clusters, e.g. "1,5,9" or "1-10" or "1-4,20"')
    p.add_argument("--folders", default=None, metavar="SPEC",
                   help='Subset of week folders, e.g. "week8,week9"')

    p.add_argument("--cluster-csv", type=Path, default=None,
                   help="Override path to Cluster_detail_results.csv")
    p.add_argument("--cluster-col", type=str, default="ClusterIdx",
                   help="Column name of the cluster-csv")
    p.add_argument("--keypoint-moseq", action="store_true",
                   help="Running using keypoint moseq data. (this may require override of source, cluster-csv, cluster-col; as well as inclusion of bf.csv's in each folder)")
    
    p.add_argument("--harp-csv", type=Path, default=None,
                   help="Override path to combined_harp_motion_data.csv")

    p.add_argument("--backend", choices=["av", "cv2"], default="av",
                   help="av bundles its own FFmpeg; nothing needs to be on PATH.")
    p.add_argument("--crf", type=int, default=23, help="libx264 quality (lower = better)")
    p.add_argument("--preset", default="veryfast", help="libx264 speed preset")

    p.add_argument("--dry-run", action="store_true",
                   help="Build and report the frame map, write segments.csv, touch no video")
    p.add_argument("--max-frames", type=int, default=None, metavar="N",
                   help="Stop after N frames per folder (smoke test)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    root: Path = args.data_root
    if not root.exists():
        print(f"error: --data-root does not exist: {root}", file=sys.stderr)
        return 2

    cluster_csv = args.cluster_csv or paths.cluster_csv(root)
    out_dir = args.out or root / "ClusterVideos"
    cluster_col = args.cluster_col
    keypoint_moseq = args.keypoint_moseq

    folders_column, all_timestamps, folder_to_ts = (None, None, None)
    if keypoint_moseq:
        harp_csv = None
        args.source = "blackfly"

        folders_column, all_timestamps, folder_to_ts = framemap.extract_timestamp(root)
    else: 
        
        harp_csv = args.harp_csv or paths.harp_csv(root)

    clusters = paths.parse_int_list(args.clusters)
    folders = paths.parse_str_list(args.folders)

    print(f"cluster bins : {cluster_csv}")
    print(f"camera pulses: {harp_csv}")

    bins = framemap.load_bins(cluster_csv, cluster_col, folders_column, all_timestamps)
    pulses = folder_to_ts or framemap.load_pulses(harp_csv)

    # Reproduce the pipeline's own concatenation order (stitched.py chains each folder's
    # synthetic clock onto the previous one), so cluster videos run weeks in the same
    # order the clustering saw them. NB: for 042025_3mp that is week10..week13, week8,
    # week9 -- lexicographic, not chronological.
    order = (
        bins.groupby("Folder_Name")["Timestamp"].min().sort_values().index.tolist()
    )
    if folders:
        order = [f for f in order if f in folders]
    if not order:
        print("error: no folders selected", file=sys.stderr)
        return 2

    sources = ["full", "trackcrop"] if args.source == "both" else [args.source]

    for source in sources:
        print(f"\n=== source: {source} ===")

        frame_counts, src_fps = {}, None
        for folder in order:
            info = video.probe(paths.video_for(root, folder, source), args.backend)
            frame_counts[folder] = info["n_frames"]
            src_fps = src_fps or info["fps"]

        segments, stats = framemap.build_segments(
            bins,
            pulses,
            src_fps=src_fps,
            pad_frames=args.pad,
            clusters=clusters,
            folders=set(order),
            frame_counts=frame_counts,
            cluster_col=cluster_col
        )

        print(f"source fps {src_fps:g}, {stats['nominal_frames_per_bin']} frames per 0.3 s bin\n")
        print(f"{'folder':<10}{'bins':>7}{'pulses':>9}{'frames':>9}{'span':>7}{'gaps':>7}")
        for folder in order:
            s = stats["folders"][folder]
            print(
                f"{folder:<10}{s['bins']:>7}{s['pulses']:>9}{s['frames_used']:>9}"
                f"{s['span_median']:>7.1f}{s['gaps']:>7}"
            )

        table = framemap.segments_to_frame(segments, src_fps)
        total_frames = int(table["n_frames"].sum())
        print(
            f"\n{len(segments)} merged segments, {total_frames} frames "
            f"({total_frames / src_fps:.0f}s of source -> {total_frames / args.fps:.0f}s "
            f"of output at {args.fps:g} fps)"
        )

        if args.dry_run:
            out_dir.mkdir(parents=True, exist_ok=True)
            prefix = "tc_" if source == "trackcrop" else ""
            dest = out_dir / f"{prefix}segments.csv"
            table.to_csv(dest, index=False)
            print(f"\nper-cluster output duration (source seconds):")
            by_cluster = table.groupby("cluster")["n_frames"].sum() / src_fps
            for cluster, secs in by_cluster.items():
                print(f"  cluster {cluster:>3}: {secs:8.1f}s")
            print(f"\ndry run: wrote {dest}, no video touched")
            continue

        counts = router.route(
            root=root,
            segments=segments,
            folder_order=order,
            source=source,
            out_dir=out_dir,
            backend=args.backend,
            fps=args.fps,
            crf=args.crf,
            preset=args.preset,
            max_frames=args.max_frames,
        )
        for cluster, n in counts.items():
            print(f"  cluster {cluster:>3}: {n:>7} frames ({n / args.fps:7.1f}s)")
        print(f"\noutput: {out_dir}")

    return 0
