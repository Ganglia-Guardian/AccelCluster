#!/usr/bin/env -S uv run --project /home/gangliaguardian/unsupervised/AccelCluster/src --
# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "pandas",
#     "requests",
#     "rich",
# ]
# ///


from pathlib import Path
import shlex
import argparse
import subprocess
import pandas as pd
import csv
import re

"""
Structure:
 - Begin in data folder
 - Data will be in subfolders organized by weeks
 - Determine how much time data to take from each week by reading video metadata
 - Iterate over week folders, cutting and combining files as neccessary
 - Delete unnecessary data and move necessary data into the correct folders
"""

def cutVideo(time: int, group: Path) -> list:
    """
    Cuts the video at the appropriate time and returns a list of what fractions 
    of the originals remain to be able to cut the motion data and timestamps
    """

    # subgroups will contain directories within the group
    subgroups = [folder for folder in group.iterdir() if folder.is_dir()]

    # If there are multiple recordings in a group (e.g. two one-hour recordings of the same week/arena):
    if len(subgroups) > 1:
        time_left = time # Will track how much time is left to read
        for folder in subgroups:
            video_path = list(folder.glob("*.avi"))
            data_path = list(folder.glob("*.csv"))

            tc_video_path = [path for path in video_path if "trackcrop" in path.stem][0]
            video_path = [path for path in video_path if path != tc_video_path][0]

            ts_data_path = [path for path in data_path if "timestamps" in path.stem][0]
            imu_data_path = [path for path in data_path if path != ts_data_path][0]
            
            ffprobe_cmd = f'ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1 "{str(video_path.resolve())}"'
            proc = subprocess.run(shlex.split(ffprobe_cmd), stdout=subprocess.PIPE)
            duration = proc.stdout.decode()
            duration = int(re.findall(r'\d+', duration)[0])

            (folder / 'partitions').mkdir(exist_ok=True)

            with open(imu_data_path, "r") as in_file, open(folder / "partitions" / "harp_data_cut.csv", "w", newline="") as out_file:
                file_reader = csv.reader(in_file)
                file_writer = csv.writer(out_file)

                # Gets the header and finds which column has the timestamps
                header = next(file_reader)
                ts_loc = header.index("Timestamp")
                file_writer.writerow(header)

                # Extracts the first timestamp from the first row
                first_row = next(file_reader)
                start_ts = float(first_row[ts_loc])

                # Computes end timestamp. The end ts will be restricted by the duration of the video or to how much time is left -- whichever is smaller
                # The end ts should only be restricted by the time left on the final iteration.
                end_ts = start_ts + min(duration, time_left)

                # Tracks current ts and row
                curr_ts = start_ts
                curr_row = first_row
                end_file = False

                while curr_ts < end_ts and end_file == False:
                    # Writes row that was just checked for timestamp in range by the while statement
                    file_writer.writerow(curr_row)

                    try:
                        # Loads next row and next timestamp
                        curr_row = next(file_reader)
                        curr_ts = float(curr_row[ts_loc])
                        if curr_ts >= end_ts:
                            time_left -= curr_ts - start_ts

                    except StopIteration:
                        # Until we reach the end of the file
                        end_file = True
                        time_read = curr_ts - start_ts
                        time_left -= time_read

            # Cuts the video to the specified number of seconds minus the amount of time left (if any) there was to read after the csv
            test_outpath = folder / "partitions" / "gh.avi" # temporary name -- change later
            ffmpeg_cmd = [
                "ffmpeg",
                "-v", "error",
                "-t", str(time),
                "-i", str(video_path.resolve()),
                "-c", "copy",
                str(test_outpath.resolve())
            ]
            subprocess.run(ffmpeg_cmd)

            tc_test_outpath = folder / "partitions" / "gh_trackcrop.avi" # temporary name -- change later
            ffmpeg_cmd = [
                "ffmpeg",
                "-v", "error",
                "-t", str(time),
                "-i", str(tc_video_path.resolve()),
                "-c", "copy",
                str(tc_test_outpath.resolve())
            ]
            subprocess.run(ffmpeg_cmd)

            # Gets the frame count of the cut video to be able to cut the trackcrop video to the same length (gh.avi and gh_trackcrop.avi should be the same length)
            ffprobe_cmd = f'ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=nb_read_frames -of csv=p=0 "{tc_test_outpath}"'
            proc = subprocess.run(shlex.split(ffprobe_cmd), stdout=subprocess.PIPE)
            frame_count = proc.stdout.decode()
            frame_count = int(re.findall(r'\d+', frame_count)[0])

            with open(ts_data_path, "r") as in_file, open(folder / "partitions" / "gh_timestamps_cut.csv", "w", newline="") as out_file:
                file_reader = csv.reader(in_file)
                file_writer = csv.writer(out_file)

                frame_no = 0
                curr_row = next(file_reader)
                end_file = False

                while frame_no < frame_count and end_file == False:
                    file_writer.writerow(curr_row)

                    # In principle should never fail becuase the number of frames in the cut video should always be less than or equal to 
                    # the number of rows in the timestamp csv, but just in case:
                    try:
                        curr_row = next(file_reader)
                        frame_no += 1

                    except StopIteration:
                        # Until we reach the end of the file
                        end_file = True
                        print(f"Warning: end of timestamp CSV file reached. {frame_count - frame_no} frames left to read.\n")

            if time_left <= 0:
                break

    # If there is only one recording for that week/arena:
    elif len(subgroups) == 1:
        folder = subgroups[0]
        # Gets the video and data paths for use later
        video_path = list(folder.glob("*.avi"))
        data_path = list(folder.glob("*.csv"))

        tc_video_path = [path for path in video_path if "trackcrop" in path.stem][0]
        video_path = [path for path in video_path if path != tc_video_path][0]

        ts_data_path = [path for path in data_path if "timestamps" in path.stem][0]
        imu_data_path = [path for path in data_path if path != ts_data_path][0]

        # Gets the video duration and converts it to an int
        ffprobe_cmd = f'ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1 "{str(video_path.resolve())}"'
        proc = subprocess.run(shlex.split(ffprobe_cmd), stdout=subprocess.PIPE)
        duration = proc.stdout.decode()
        duration = int(re.findall(r'\d+', duration)[0])

        (folder / 'partitions').mkdir(exist_ok=True)
        
        # Finding the starting timestamp to calculate where the last timestamp should be in the data
        with open(imu_data_path, "r") as in_file, open(subgroups[0] / "partitions" / "harp_motion_data_cut.csv", "w", newline="") as out_file:
            file_reader = csv.reader(in_file)
            file_writer = csv.writer(out_file)

            # Gets the header and finds which column has the timestamps
            header = next(file_reader)

            ts_loc = header.index("Timestamp")
            file_writer.writerow(header)

            # Extracts the first timestamp from the first row
            first_row = next(file_reader)
            start_ts = float(first_row[ts_loc])

            # Computes end timestamp, restricted by the duration of the video, in case it is shorter (it should in general not be)
            end_ts = start_ts + min(time, duration)

            # Tracks current ts and row
            curr_ts = start_ts
            curr_row = first_row
            end_file = False

            while curr_ts < end_ts and end_file == False:
                # Writes row that was just checked for timestamp in range by the while statement
                file_writer.writerow(curr_row)

                try:
                    # Loads next row and next timestamp
                    curr_row = next(file_reader)
                    curr_ts = float(curr_row[ts_loc])

                except StopIteration:
                    # Unless we reach the end of the file
                    end_file = True
                    time_diff = end_ts - curr_ts
                    time -= time_diff
                    print(f"Warning: end of CSV file reached. {int(time_diff)} seconds left to read.\n" +
                           "If this number is large, check the total length of the data provided against the 'hours' argument for partitioning.\n")
        
        # Cuts the video to the specified number of seconds minus the amount of time left (if any) there was to read after the csv
        test_outpath = folder / "partitions" / "gh.avi" # temporary name -- change later
        ffmpeg_cmd = [
            "ffmpeg",
            "-v", "error",
            "-t", str(time),
            "-i", str(video_path.resolve()),
            "-c", "copy",
            str(test_outpath.resolve())
        ]
        subprocess.run(ffmpeg_cmd)

        tc_test_outpath = folder / "partitions" / "gh_trackcrop.avi" # temporary name -- change later
        ffmpeg_cmd = [
            "ffmpeg",
            "-v", "error",
            "-t", str(time),
            "-i", str(tc_video_path.resolve()),
            "-c", "copy",
            str(tc_test_outpath.resolve())
        ]
        subprocess.run(ffmpeg_cmd)
        

        # Gets the frame count of the cut video to be able to cut the trackcrop video to the same length (gh.avi and gh_trackcrop.avi should be the same length)
        ffprobe_cmd = f'ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=nb_read_frames -of csv=p=0 "{tc_test_outpath}"'
        proc = subprocess.run(shlex.split(ffprobe_cmd), stdout=subprocess.PIPE)
        frame_count = proc.stdout.decode()
        frame_count = int(re.findall(r'\d+', frame_count)[0])

        with open(ts_data_path, "r") as in_file, open(folder / "partitions" / "gh_timestamps_cut.csv", "w", newline="") as out_file:
            file_reader = csv.reader(in_file)
            file_writer = csv.writer(out_file)

            frame_no = 0
            curr_row = next(file_reader)
            end_file = False

            while frame_no < frame_count and end_file == False:
                file_writer.writerow(curr_row)

                # In principle should never fail becuase the number of frames in the cut video should always be less than or equal to 
                # the number of rows in the timestamp csv, but just in case:
                try:
                    curr_row = next(file_reader)
                    frame_no += 1

                except StopIteration:
                    # Until we reach the end of the file
                    time_diff = end_ts - curr_ts
                    time -= time_diff
                    print(f"Warning: end of timestamp file reached. {int(time_diff)} seconds left to read.\n" +
                           "If this number is large, check the total length of the data provided against the 'hours' argument for partitioning.\n")

    else:
        print(f"Empty group: {group}\n")

def _hoursToSeconds(time: int) -> int:
    return time * 60 * 60

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Partition data into specified length before processing."
    )
    parser.add_argument(
        "--hours",
        type=float,
        required=True,
        help="How much data to process (in hours)"
    )
    parser.add_argument(
        "--path",
        default=Path.cwd(),
        help="Path to the data folder (defaults to current working directory)"
    )
    args = parser.parse_args()

    # separates the data into the respective weeks/arenas (depends on if testing wildtype or mitopark)
    data_path = Path(args.path)
    data_path = data_path.resolve()
    data_groups = list(data_path.iterdir())
    data_groups = [group for group in data_groups if group.is_dir()]

    hours_per_group = args.hours / len(data_groups)
    seconds_per_group = _hoursToSeconds(hours_per_group)

    # cuts the video in each group
    for group in data_groups:
        cutVideo(seconds_per_group, group)

if __name__ == "__main__":
    main()