
import os
import pandas as pd
import numpy as np
import csv
import cv2
import time
from pathlib import Path
import re
import traceback
import shutil
import sys
import stat

def natural_sort_key(s):
    """
    Sort strings containing numbers in natural order
    Example: ['folder1', 'folder2', 'folder10'] instead of ['folder1', 'folder10', 'folder2']
    """
    return [int(text) if text.isdigit() else text.lower()
            for text in re.split('([0-9]+)', str(s))]

# =============== HARP MOTION PROCESSING FUNCTIONS ===============

def process_edge_cases(root_dir):
    """
    Searches for folder names in the immediate subdirectories of a given directory.

    Args:
        root_dir: The path to the directory to search within.

    Returns:
        A list of strings, where each string is the name of a subfolder.
        Returns an empty list if no subfolders are found or if the root directory does not exist.
    """
    edge_case_subdirs = []
    if os.path.exists(root_dir):
        for subdir in os.listdir(root_dir):
            subdir_path = os.path.join(root_dir, subdir)

            if os.path.isdir(subdir_path):
                # Check sub-subdirectories (target directories) inside this subdir
                for item in os.listdir(subdir_path):
                    item_path = os.path.join(subdir_path, item)
    
                    if os.path.isdir(item_path) and "min" in item:
                        edge_case_subdirs.append(subdir_path)
                        break
    for subdir_path in edge_case_subdirs:
        sub_root_dir = Path(subdir_path)
        combined_edge_case_dir = sub_root_dir / "combined_edge_cases"
        if combined_edge_case_dir.exists():
            print(f"combined_edge_cases directory already exists: {sub_root_dir}. Will reprocess the files and append existing images.")
        else:
            combined_edge_case_dir.mkdir(exist_ok=True)
        
        #STEP 1: COMBINED TS FILE
        output_path = combined_edge_case_dir / "combined_edge_timestamps.csv"
        if output_path.exists():
            os.remove(output_path)
        timestamp_data, ts_subdirs = process_timestamp_files(sub_root_dir, True)
        if timestamp_data is not None:
            timestamp_data.to_csv(output_path, sep=',', index=False, header=False)
            print(f"\nSaved combined timestamp data to: {output_path}")
        ts_subdirs = [f.parent for f in ts_subdirs] #stores chronologically ordered subdirectories
        
        #STEP 2: COMBINED MOTION FILE
        output_path = combined_edge_case_dir / "combined_edge_harp_motion_data.csv"
        if output_path.exists():
            os.remove(output_path)
        harp_motion_data = process_harp_motion_files(sub_root_dir, ts_subdirs)
        if harp_motion_data is not None:
            output_path = combined_edge_case_dir / "combined_harp_motion_data.csv"
            harp_motion_data.to_csv(output_path, index=False)
            print(f"\nSaved combined Harp motion data to: {output_path}")
            
        #STEP 3: GENERATE AVI JPGS
        combined_output_dir = combined_edge_case_dir / "aviimages"
        if combined_output_dir.exists():
            shutil.rmtree(combined_output_dir, onerror=remove_readonly)
        combined_output_dir.mkdir(exist_ok=True)
        tc_combined_output_dir = combined_edge_case_dir / "tc_aviimages"
        if tc_combined_output_dir.exists():
            shutil.rmtree(tc_combined_output_dir, onerror=remove_readonly)
        tc_combined_output_dir.mkdir(exist_ok=True)
        
        print(f"Found {len(ts_subdirs)} folders to process")
        total_frames = 0
        tc_total_frames = 0
        global_frame_count = 1
        tc_global_frame_count = 1
        
        for folder_index, folder in enumerate(ts_subdirs, 1):
            print(f"\nProcessing folder {folder_index} of {len(ts_subdirs)}: {ts_subdirs[folder_index-1].name}")
            
            tc_avi_files = list(folder.glob("*trackcrop*.avi"))
            print(tc_avi_files)
            avi_files = [f for f in folder.glob("**/*.avi") if "trackcrop" not in f.name]
            print(avi_files)
            
            output_dir = folder / "aviimages"
            tc_output_dir = folder / "tc_aviimages"
            
            if (not output_dir.exists() or not os.listdir(str(output_dir))) and len(avi_files) > 0:
                output_dir.mkdir(exist_ok=True)
                for video_path in avi_files:
                    string = os.path.basename(video_path)
                    frames_processed, global_frame_count = process_video(
                        video_path, 
                        output_dir, 
                        combined_output_dir, 
                        folder_index,
                        global_frame_count,
                        False
                    )
                    total_frames += frames_processed
            elif output_dir.exists():
                for file in output_dir.iterdir():
                    if file.is_file():  # Only count files, not directories
                        shutil.copy(file, combined_output_dir/f'img{global_frame_count:08d}.jpg')
                        total_frames += 1
                        global_frame_count += 1
                #shutil.copytree(output_dir, combined_output_dir, dirs_exist_ok=True)
            else:
                print("No original avi content found.")
            
            if (not tc_output_dir.exists() or not os.listdir(str(tc_output_dir))) and len(tc_avi_files) > 0:
                tc_output_dir.mkdir(exist_ok=True)
                for video_path in tc_avi_files:
                    string = os.path.basename(video_path)
                    tc_frames_processed, tc_global_frame_count = process_video(
                        video_path,
                        tc_output_dir, 
                        tc_combined_output_dir, 
                        folder_index,
                        tc_global_frame_count,
                        True
                    )
                    tc_total_frames += tc_frames_processed
            elif tc_output_dir.exists():
                for file in tc_output_dir.iterdir():
                    if file.is_file():  # Only count files, not directories
                        shutil.copy(file, tc_combined_output_dir/f'img{tc_global_frame_count:08d}.jpg')
                        tc_total_frames += 1
                        tc_global_frame_count += 1
                #shutil.copytree(tc_output_dir, tc_combined_output_dir, dirs_exist_ok=True)
            else:
                print("No trackcrop content found.")
        
        return
        


def find_harp_motion_files(root_dir, subdir_order):
    """Find all files containing 'Harp-motion' in their name in any subfolder."""
    harp_files = []
    
    for directory in subdir_order:
        for file in directory.iterdir():
            # motion in name & is csv file & metadata is not in the name
            if (
                file.is_file() 
                and (
                    'harp' in file.name.lower() 
                    or 'motion' in file.name.lower()
                )
                and file.suffix.lower() == ".csv" 
                and "metadata" not in file.name.lower()
            ):
                harp_pair = [file, directory.name]
                harp_files.append(harp_pair)

    
    print(harp_files)
    #print(sorted(harp_files))
    return (harp_files)

def read_variable_length_csv(file_path):
    """Read CSV file handling variable row lengths."""
    max_cols = 0
    rows = []

    with open(file_path, 'r') as f:
        reader = csv.reader(f)
        header = next(reader)  # Skip header row
        
        for row in reader:
            max_cols = max(max_cols, len(row))
            rows.append(row)
    
    print(f"  Raw rows read: {len(rows)}")
    
    col_names = ['Command', 'RegisterAddress', 'Timestamp']
    col_names.extend([f'DataElement{i}' for i in range(max_cols - 3)])
    
    padded_rows = []
    for row in rows:
        padded_row = row + [None] * (max_cols - len(row))
        padded_rows.append(padded_row)
    
    df = pd.DataFrame(padded_rows, columns=col_names)
    
    for col in df.columns:
        try:
            if col == 'Timestamp':
                df[col] = pd.to_numeric(df[col]).round(4)
            else:
                df[col] = pd.to_numeric(df[col]).astype('Int64')
        except ValueError:
            pass
    
    return df

def get_timestamp_increment(df):
    """Calculate the median timestamp increment from the data."""
    timestamps = df['Timestamp'].astype(float)
    increments = timestamps.diff().dropna()
    
    print(f"\nTimestamp increment analysis:")
    print(f"  Min increment: {increments.min():.4f}")
    print(f"  Max increment: {increments.max():.4f}")
    print(f"  Mean increment: {increments.mean():.4f}")
    print(f"  Median increment: {increments.median():.4f}")
    
    increment_counts = increments.value_counts().head()
    print("\nMost common increments:")
    for inc, count in increment_counts.items():
        print(f"  {inc:.4f}: {count} times")
    
    return round(increments.median(), 4)

def continue_timestamps(df, start_timestamp, increment):
    """Continue timestamps from a given start point with specified increment."""
    num_rows = len(df)
    new_timestamps = np.array([start_timestamp + (i * increment) for i in range(num_rows)])
    df['Timestamp'] = np.round(new_timestamps, 4)
    return df

DATA_LOSS_COUNT_MAX = 128 # the counters for data loss has a bottom range of 0 and top range at 127
INDEX_OF_COUNT_COLUMN = 12 # column where the counter for dataloss starts
def continue_data_loss_count(df, start_index):
    """Continue dataloss indices for RegisterAddress == 34 for motion starting from a given start point."""

    # Filter rows where RegisterAddress is 34
    target_rows = df[df["RegisterAddress"] == 34]

    if target_rows.empty:
        print("No rows with RegisterAddress == 34 found.")
        return df

    # Get the index of the first matching row
    first_match_index = target_rows.index[0]

    # Get the original count value from the 12th column (index 11) of the first matching row
    first_index = df.iloc[first_match_index, INDEX_OF_COUNT_COLUMN] 

    # Apply the formula only to rows where RegisterAddress == 34
    def update_row(row):
        if row["RegisterAddress"] == 34:
            return (row.iloc[INDEX_OF_COUNT_COLUMN] - (first_index - start_index)) % DATA_LOSS_COUNT_MAX
        else:
            return row.iloc[INDEX_OF_COUNT_COLUMN]

    df.iloc[:, INDEX_OF_COUNT_COLUMN] = df.apply(update_row, axis=1)

    return df


def process_harp_motion_files(root_dir, subdir_order, win_size=60):
    """Process all Harp-motion files."""
    print("\n=== Starting Harp Motion Processing ===")
    harp_files = find_harp_motion_files(root_dir, subdir_order)
    
    if not harp_files:
        print("No Harp-motion files found")
        return None
    
    print(f"\nFound {len(harp_files)} Harp-motion files")
    
    all_data = []
    total_rows = 0
    first_file_increment = None
    last_timestamp = None
    last_counter = None
    
    for idx, pair in enumerate(harp_files):
        print(f"\nProcessing file {idx + 1}/{len(harp_files)}: {pair[0]}")
        
        df = read_variable_length_csv(pair[0])
        df = df.iloc[:len(df) - len(df) % win_size ] # added by Hadent 8/26/2025 -> make sure each folder is a multiple of 60 so each cluster never overlaps between two different runs
        # If df has fewer than 14 columns, add empty columns first
        while df.shape[1] < 14:
            df[df.shape[1]] = 0  # add new column filled with zeros
        df[13] = df[13].astype(object) # convert to Int64 to allow for NaN values if needed
        df[13] = pair[1] # add name of folders to know where each datapoint comes from

        if idx == 0:
            first_file_increment = get_timestamp_increment(df)
        else:
            df = continue_timestamps(df, last_timestamp + first_file_increment, first_file_increment)
            df = continue_data_loss_count(df, last_counter + 1)
        
        last_timestamp = df['Timestamp'].iloc[-1]

        # Filter rows where RegisterAddress is 34
        target_rows = df[df["RegisterAddress"] == 34]

        if not target_rows.empty:
            last_counter = target_rows.iloc[-1, INDEX_OF_COUNT_COLUMN]
        else:
            print("No motion data points with Register Address 34 in some Harp-Motion File")
            return 
        
        all_data.append(df)
        total_rows += len(df)
    
    print("\nCombining files...")
    combined_df = pd.concat(all_data, ignore_index=True)
    combined_df = combined_df.sort_values('Timestamp').reset_index(drop=True)
    
    return combined_df

def add_na_rows(df):
    def wrap_diff(a, b, mod=128):
        return (b - a) % mod
    df.iloc[:, 2] = df.iloc[:, 2].astype(float)
    # Step 1: Extract rows where column 2 == 34
    subset_34 = df[df.iloc[:, 1] == 34].copy()
    other_rows = df[df.iloc[:, 1] != 34].copy()

    new_rows = []
    subset_34 = subset_34.reset_index(drop=True)

    for i in range(len(subset_34) - 1):
        curr_row = subset_34.iloc[i]
        next_row = subset_34.iloc[i + 1]

        new_rows.append(curr_row)

        curr_val = curr_row.iloc[12]
        next_val = next_row.iloc[12]

        if pd.notna(curr_val) and pd.notna(next_val):
            diff = int(wrap_diff(curr_val, next_val))

            if diff > 1:
                time_start = curr_row.iloc[2]
                time_end = next_row.iloc[2]
                time_step = (time_end - time_start) / diff

                for j in range(1, diff):
                    nan_row = [np.nan] * len(curr_row)
                    nan_row[0] = 3
                    nan_row[1] = 34
                    nan_row[2] = time_start + j * time_step
                    nan_row[12] = (curr_val + j) % 128
                    new_rows.append(pd.Series(nan_row, index=df.columns))

    # Add the final row
    new_rows.append(subset_34.iloc[-1])

    # Step 2: Combine updated rows with original rows not equal to 34
    filled_34 = pd.DataFrame(new_rows, columns=df.columns)
    na_timestamps, cleaned_34 = clean_trunc_motion_data(filled_34, window_size=60, percentage_cutoff=10.0)
    return na_timestamps, pd.concat([other_rows, cleaned_34], ignore_index=True).sort_values(by=df.columns[2]).reset_index(drop=True)

def clean_trunc_motion_data(motion_data: pd.DataFrame, window_size: int = 60, percentage_cutoff: float = 10.0):
    """
    Clean motion data by removing windows with high loss percentages and interpolate NaNs.
    
    Parameters:
    - motion_data: pd.DataFrame, raw motion data (numeric values, 13 columns)
    - window_size: int, number of rows per group (typically 60)
    - percentage_cutoff: float, threshold for acceptable NaN percentage per group

    Returns:
    - cleaned_data: pd.DataFrame, with bad windows removed and missing values interpolated
    """

    num_rows = len(motion_data)
    num_groups = num_rows // window_size
    loss_percentages = []

    # Step 1: Compute loss percentages
    for i in range(num_groups):
        start_idx = i * window_size
        end_idx = start_idx + window_size
        group = motion_data.iloc[start_idx:end_idx]
        rows_with_nan = group.isna().any(axis=1)
        num_real = (~rows_with_nan).sum()
        loss_pct = 100 * (1 - num_real / window_size)
        loss_percentages.append(loss_pct)

    # Step 2: Filter windows by loss percentage
    cleaned_rows = []
    na_timestamps = []
 
    for i in range(num_groups):
        start_idx = i * window_size
        end_idx = start_idx + window_size
        group = motion_data.iloc[start_idx:end_idx]

        # Step 1: compute loss %
        rows_with_nan = group.isna().any(axis=1)
        num_real = (~rows_with_nan).sum()
        loss_pct = 100 * (1 - num_real / window_size)
        loss_percentages.append(loss_pct)

        # Step 2: filter
        if loss_pct <= percentage_cutoff:
            cleaned_rows.append(group)
        else:
            timestamps = group.iloc[:, 2].tolist()  # all 60 timestamps from column 3 (index 2)
            na_timestamps.extend(timestamps)

    if not cleaned_rows:
        return pd.DataFrame(columns=motion_data.columns)  # return empty frame if all removed

    cleaned_data = pd.concat(cleaned_rows).reset_index(drop=True)

    # Step 3: Interpolate and round columns 4-12 (index 3 to 11)
    cleaned_data.iloc[:, 3:12] = cleaned_data.iloc[:, 3:12].interpolate(method='linear', axis=0)
    cleaned_data.iloc[:, 3:12] = cleaned_data.iloc[:, 3:12].round()

    return pd.DataFrame(na_timestamps, columns=["timestamp"]), cleaned_data

# =============== TIMESTAMP PROCESSING FUNCTIONS ===============
def extract_leading_number(name):
    match = re.match(r'^(\d+)', name)
    return int(match.group(1)) if match else float('inf')

def find_timestamp_files(root_dir, edgecase):
    """Find all timestamp files in any subfolder."""
    timestamp_files = []
    timestamp_patterns = [
        r'video_timestamps.*\.csv',
        r'Video_Timestamps.*\.csv',
        r'gh_timestamps.*\.csv',
        r'GH_Timestamps.*\.csv',
        r'.*Timestamps.*\.csv',
        r'.*ts.*\.csv',
        r'.*TS.*\.csv'

    ]

    if edgecase:
        for subdir in root_dir.iterdir():
            if subdir.is_dir():
                for file in subdir.iterdir():
                    if file.is_file() and any(re.match(pattern, file.name, re.IGNORECASE) for pattern in timestamp_patterns):
                        timestamp_files.append(file)
                        print(f"Found timestamp file: {file.name}")
        sorted_files = sort_timestamp_files(timestamp_files)
        
    else:    
        sorted_subdirs = sorted(
            [d for d in root_dir.iterdir() if d.is_dir()],
            key=lambda d: extract_leading_number(d.name)
        )
    
        for subdir in sorted_subdirs:
            # Check for 'combined_edge_cases' subfolder
            edge_case_folder = None
            for folder in subdir.iterdir():
                if folder.is_dir() and "combined_edge_cases" in folder.name:
                    edge_case_folder = folder
                    break
    
            if edge_case_folder:
                for file in edge_case_folder.iterdir():
                    if file.is_file() and "edge_timestamps" in file.name:
                        timestamp_files.append(file)
                        print(f"Found edge timestamp file: {file.name}")
            else:
                for file in subdir.iterdir():
                    if file.is_file() and any(re.match(pattern, file.name, re.IGNORECASE) for pattern in timestamp_patterns):
                        timestamp_files.append(file)
                        print(f"Found timestamp file: {file.name}")
        sorted_files = timestamp_files
        print(f"Sorted File Order: {sorted_files}")
    
    return sorted_files

def sort_timestamp_files(ts_files):
    first_tss = []
    for ts_file in ts_files:
        with open(ts_file, newline='') as file:
            reader = csv.reader(file)
            a = next(reader, [])
            first_tss.append(a[0])
            
    print(first_tss)
    sorted_ts_files=[]
    sorted_tss = first_tss
    sorted_tss = sorted(sorted_tss, key=natural_sort_key)
    for i in range(len(sorted_tss)):
        for j in range(len(first_tss)):
            if sorted_tss[i] == first_tss[j]:
                sorted_ts_files.append(ts_files[j])
    print(f"Original order: {ts_files}")
    print(f"Sorted: {sorted_ts_files}")    
    return sorted_ts_files

def read_timestamp_file(file_path):
    """Read timestamp CSV file with integer values."""
    try:
        # First try comma delimiter
        df = pd.read_csv(file_path, 
                        delimiter=',',
                        header=None,
                        names=['Frame', 'Timestamp'],
                        dtype={'Frame': 'int64', 'Timestamp': 'int64'},
                        skipinitialspace=True)
        
        if df['Timestamp'].notna().all():
            return df
            
        # Try space delimiter if comma fails
        df = pd.read_csv(file_path, 
                        delimiter=' ',
                        header=None,
                        names=['Frame', 'Timestamp'],
                        dtype={'Frame': 'int64', 'Timestamp': 'int64'},
                        skipinitialspace=True)
        
        print(f"Successfully read file: {file_path.name}")
        print(f"First few rows:")
        print(df.head())
        return df
        
    except Exception as e:
        print(f"Error reading {file_path}: {str(e)}")
        return None

def calculate_timestamp_increment(df):
    """Calculate increment from last two rows of first file."""
    if df['Frame'].mean() > df['Timestamp'].mean():
        df = df.rename(columns={'Frame': 'Timestamp', 'Timestamp': 'Frame'})
        
    last_row = df.iloc[-1].astype('int64')
    second_last_row = df.iloc[-2].astype('int64')
    increment = last_row['Timestamp'] - second_last_row['Timestamp']
    
    print(f"Last timestamp: {last_row['Timestamp']}")
    print(f"Second last timestamp: {second_last_row['Timestamp']}")
    print(f"Calculated increment: {increment}")
    
    return int(increment)

def continue_ts_timestamps(previous_timestamp, increment, num_rows, start_frame):
    """Generate continued timestamps."""
    timestamps = []
    current_timestamp = int(previous_timestamp)
    
    for i in range(num_rows):
        current_timestamp += increment
        timestamps.append([start_frame + i, current_timestamp])
    
    return pd.DataFrame(timestamps, columns=['Frame', 'Timestamp'])

def process_timestamp_files(root_dir, edgecase):
    """Process timestamp files with proper continuity."""
    timestamp_files = find_timestamp_files(root_dir, edgecase)
    if not timestamp_files:
        return None
        
    # Process first file to get increment
    first_df = read_timestamp_file(timestamp_files[0])
    if first_df is None:
        print("no first_df")
        return None
        
    # Ensure correct column order
    if first_df['Frame'].mean() > first_df['Timestamp'].mean():
        first_df = first_df.rename(columns={'Frame': 'Timestamp', 'Timestamp': 'Frame'})
    
    increment = calculate_timestamp_increment(first_df)
    all_data = [first_df]
    last_timestamp = int(first_df['Timestamp'].iloc[-1])
    last_frame = int(first_df['Frame'].iloc[-1])
    
    # Process remaining files
    for idx, file_path in enumerate(timestamp_files[1:], 1):
        print(f"\nProcessing file {idx + 1}/{len(timestamp_files)}: {file_path.name}")
        current_df = read_timestamp_file(file_path)
        if current_df is None:
            continue
        
        continued_df = continue_ts_timestamps(
            last_timestamp,
            increment,
            len(current_df),
            last_frame + 1
        )
        
        print(f"Continuing from timestamp: {last_timestamp}")
        print(f"First new timestamp: {continued_df['Timestamp'].iloc[0]}")
        
        all_data.append(continued_df)
        last_timestamp = int(continued_df['Timestamp'].iloc[-1])
        last_frame = int(continued_df['Frame'].iloc[-1])
    
    return pd.concat(all_data, ignore_index=True).astype('int64'), timestamp_files


# =============== VIDEO PROCESSING FUNCTIONS ===============

def process_video(video_path, output_dir, output_combined_dir, folder_index, global_frame_count, tc):
    """Process a single video file and save frames as images."""
    print(f"\nProcessing video: {video_path.name}")
    print(f"\noutput directory: {output_dir.name}, combined directory: {output_combined_dir.name}, folder: {folder_index}, tc: {tc}")
    
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        print(f"Error opening video: {video_path}")
        return 0, global_frame_count
        
    myWidth = int(capture.get(3))
    myHeight = int(capture.get(4))
    fps = capture.get(5)
    nFrames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print('Frame width = ', myWidth)
    print('Frame height = ', myHeight)
    print('Frame Rate = ', fps, ' frames per sec')
    print('Num. Frames = ', nFrames)
    
    t = time.time()
    local_count = 1
    
    print(f"Folder {folder_index}, Local Frame {local_count}, Global Frame {global_frame_count}, Trackcrop: {tc}")
    
    while True:
        ret, frame = capture.read()
        
        if ret and frame is not None:
            #print(f"Folder {folder_index}, Local Frame {local_count}, Global Frame {global_frame_count}, Trackcrop: {tc}")
            smallImg = cv2.resize(frame, (0,0), fx=0.5, fy=0.5)
            
            # height, width = smallImg.shape[:2]
            # text = f"{folder_index}"
            # font = cv2.FONT_HERSHEY_SIMPLEX
            # font_scale = width/500
            # font_thickness = 1
            # font_color = (255, 0, 0)
            
            # (text_width, text_height), _ = cv2.getTextSize(text, font, font_scale, font_thickness)
            # text_x = width - text_width - 10
            # text_y = height - 10
            
            # cv2.putText(smallImg, text, (text_x, text_y), font, font_scale, (0, 0, 0), font_thickness + 1)
            # cv2.putText(smallImg, text, (text_x, text_y), font, font_scale, font_color, font_thickness)
            
            output_path = output_dir / f'img{local_count:08d}.jpg'
            cv2.imwrite(str(output_path), smallImg, [cv2.IMWRITE_JPEG_QUALITY, 80])
            
            output_combined_path = output_combined_dir / f'img{global_frame_count:08d}.jpg'
            cv2.imwrite(str(output_combined_path), smallImg, [cv2.IMWRITE_JPEG_QUALITY, 80])
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            
            local_count += 1
            global_frame_count += 1
        else:
            break
    
    print(f"Folder {folder_index}, Local Frame {local_count}, Global Frame {global_frame_count}, Trackcrop: {tc}")
    
    elapsed = time.time() - t
    print(f'Processing time = {elapsed:.2f} seconds')
    
    capture.release()
    return local_count - 1, global_frame_count

#never used??
def process_videos(root_dir):
    """Process all videos in numbered folders."""
    print("\n=== Starting Video Processing ===")
    base_path = Path(root_dir)
    
    folders = [f for f in base_path.iterdir() if f.is_dir() and any(c.isdigit() for c in f.name)]
    folders.sort(key=natural_sort_key)
    
    if not folders:
        print("No numbered folders found in the specified directory.")
        return
    
    print(f"Found {len(folders)} folders to process")
    
    combined_output_dir = base_path / "stitched_video" / "aviimages"
    combined_output_dir.parent.mkdir(exist_ok=True)
    combined_output_dir.mkdir(exist_ok=True)
    
    tc_combined_output_dir = base_path / "stitched_video" / "tc_aviimages"
    tc_combined_output_dir.parent.mkdir(exist_ok=True)
    tc_combined_output_dir.mkdir(exist_ok=True)
        
    total_frames = 0
    tc_total_frames = 0
    global_frame_count = 1
    tc_global_frame_count = 1
    
    for folder_index, folder in enumerate(folders, 1):
        print(f"\nProcessing folder {folder_index} of {len(folders)}: {folder.name}")
        
        output_dir = folder / "aviimages"
        if not output_dir.exists():
            output_dir.mkdir(exist_ok=True)
        
        tc_output_dir = folder / "tc_aviimages"
        if not tc_output_dir.exists():
            tc_output_dir.mkdir(exist_ok=True)
        
        avi_files = sorted(folder.glob("**/*.avi"))
        
        if not avi_files:
            print(f"No AVI files found in folder: {folder}")
            continue
        
        
        for video_path in avi_files:
            str = os.path.basename(video_path)
            if str.__contains__("trackcrop"):
                tc_frames_processed, tc_global_frame_count = process_video(
                    video_path,
                    tc_output_dir, 
                    tc_combined_output_dir, 
                    folder_index,
                    tc_global_frame_count,
                    True
                )
                tc_total_frames += tc_frames_processed
            else:
                frames_processed, global_frame_count = process_video(
                    video_path, 
                    output_dir, 
                    combined_output_dir, 
                    folder_index,
                    global_frame_count,
                    False
                )
                total_frames += frames_processed
                
            
    
    cv2.destroyAllWindows()
    print("\nAll folders processed successfully!")
    print(f"Total frames processed across all videos: {total_frames}")
    print(f"Final global frame count: {global_frame_count - 1}")

def remove_readonly(func, path, _):
    #Clear read-only flag and retry deletion
    os.chmod(path, stat.S_IWRITE)
    func(path)

def main():
    #change this if switching between stitched and manual running
    # root_directory = input("Enter the base directory path: ")
    # root_directory = Path(root_directory)
    root_directory = Path(os.getcwd())
    
    combined_results_dir = root_directory / "Combined_Results"
    
    #check if combined directory already exists
    if combined_results_dir.exists():
        print(f"Combined_Results directory already exists: {combined_results_dir}. Will reprocess the files and append existing images.")
    else:
        combined_results_dir.mkdir(exist_ok=True)

    try:
        
        # Step 1: Process timestamp files
        print("\n========== STEP 0: PROCESSING EDGE CASES ===========")
        process_edge_cases(root_directory)
        
        print("\n========== STEP 1: PROCESSING TIMESTAMP FILES ==========")
        output_path = combined_results_dir / "combined_timestamps.csv"
        if output_path.exists():
            os.remove(output_path)
        timestamp_data, ts_subdirs = process_timestamp_files(root_directory, False)
        if timestamp_data is not None:
            output_path = combined_results_dir / "combined_timestamps.csv"
            timestamp_data.to_csv(output_path, sep=',', index=False, header=False)
            print(f"\nSaved combined timestamp data to: {output_path}")
        ts_subdirs = [f.parent for f in ts_subdirs]
            
        # Step 2: Process Harp motion files
        print("\n========== STEP 2: PROCESSING HARP MOTION FILES ==========")
        output_path = combined_results_dir / "combined_harp_motion_data.csv"
        if output_path.exists():
            os.remove(output_path)
        harp_motion_data = process_harp_motion_files(root_directory, ts_subdirs)
        if harp_motion_data is not None:
            output_path = combined_results_dir / "combined_harp_motion_data.csv"
            harp_motion_data.to_csv(output_path, index=False)
            print(f"\nSaved combined Harp motion data to: {output_path}")
            
            na_timestamps, na_harp_motion_data = add_na_rows(harp_motion_data)
            output_path = combined_results_dir / "combined_na_times.csv"
            na_timestamps.to_csv(output_path, index=False, header=False)
            print(f"\nSaved combined Harp motion data with cleaned rows to: {output_path}")

            output_path = combined_results_dir / "combined_harp_data_cleaned.csv"
            na_harp_motion_data.to_csv(output_path, index=False)
            print(f"\nSaved combined Harp motion data with cleaned rows to: {output_path}")
        
        # Step 3: Process video files
        print("\n========== STEP 3: PROCESSING VIDEO FILES ==========")
        # Modify video processing to save directly to Combined_Results
            
        combined_output_dir = combined_results_dir / "aviimages"
        if combined_output_dir.exists():
            #shutil.rmtree(combined_output_dir)
            shutil.rmtree(combined_output_dir, onerror=remove_readonly)
        combined_output_dir.mkdir(exist_ok=True)
        tc_combined_output_dir = combined_results_dir / "tc_aviimages"
        if tc_combined_output_dir.exists():
            #shutil.rmtree(tc_combined_output_dir)
            shutil.rmtree(tc_combined_output_dir, onerror=remove_readonly)
        tc_combined_output_dir.mkdir(exist_ok=True)
        
            
        print(f"Found {len(ts_subdirs)} folders to process")
        total_frames = 0
        tc_total_frames = 0
        global_frame_count = 1
        tc_global_frame_count = 1
        
        for folder_index, folder in enumerate(ts_subdirs, 1):
            print(f"\nProcessing folder {folder_index} of {len(ts_subdirs)}: {ts_subdirs[folder_index-1].name}")
            
            tc_avi_files = list(folder.glob("*trackcrop*.avi"))
            print(tc_avi_files)
            avi_files = [f for f in folder.glob("**/*.avi") if "trackcrop" not in f.name]
            print(avi_files)
            
            output_dir = folder / "aviimages"
            tc_output_dir = folder / "tc_aviimages"
            
            if (not output_dir.exists() or not os.listdir(str(output_dir))) and len(avi_files) > 0:
                output_dir.mkdir(exist_ok=True)
                for video_path in avi_files:
                    string = os.path.basename(video_path)
                    frames_processed, global_frame_count = process_video(
                        video_path, 
                        output_dir, 
                        combined_output_dir, 
                        folder_index,
                        global_frame_count,
                        False
                    )
                    total_frames += frames_processed
            elif output_dir.exists():
                for file in output_dir.iterdir():
                    if file.is_file():  # Only count files, not directories
                        shutil.copy(file, combined_output_dir/f'img{global_frame_count:08d}.jpg')
                        total_frames += 1
                        global_frame_count += 1
                #shutil.copytree(output_dir, combined_output_dir, dirs_exist_ok=True)
            else:
                print("No original avi content found.")
            
            if (not tc_output_dir.exists() or not os.listdir(str(tc_output_dir))) and len(tc_avi_files) > 0:
                tc_output_dir.mkdir(exist_ok=True)
                for video_path in tc_avi_files:
                    string = os.path.basename(video_path)
                    tc_frames_processed, tc_global_frame_count = process_video(
                        video_path,
                        tc_output_dir, 
                        tc_combined_output_dir, 
                        folder_index,
                        tc_global_frame_count,
                        True
                    )
                    tc_total_frames += tc_frames_processed
            elif tc_output_dir.exists():
                for file in tc_output_dir.iterdir():
                    if file.is_file():  # Only count files, not directories
                        shutil.copy(file, tc_combined_output_dir/f'img{tc_global_frame_count:08d}.jpg')
                        tc_total_frames += 1
                        tc_global_frame_count += 1
                #shutil.copytree(tc_output_dir, tc_combined_output_dir, dirs_exist_ok=True)
            else:
                print("No trackcrop content found.")
            
        #return ts_subdirs       #would implement if arenas recording axes changed, not the case for current AccelCluster configuration     
            
                    
        '''
        combined_output_dir = combined_results_dir / "aviimages"
        combined_output_dir.mkdir(exist_ok=True)
        tc_combined_output_dir = combined_results_dir / "tc_aviimages"
        tc_combined_output_dir.mkdir(exist_ok=True)
        
        # Update process_video function call to use new combined_output_dir
        folders = [f for f in root_directory.iterdir() if f.is_dir() and any(c.isdigit() for c in f.name)]
        folders.sort(key=natural_sort_key)
        
        if folders:
            print(f"Found {len(folders)} folders to process")
            total_frames = 0
            tc_total_frames = 0
            global_frame_count = 1
            tc_global_frame_count = 1
            
            for folder_index, folder in enumerate(folders, 1):
                print(f"\nProcessing folder {folder_index} of {len(folders)}: {folder.name}")
                ##add the nested avi stuff 
                output_dir = folder / "aviimages"
                output_dir.mkdir(exist_ok=True)
                
                tc_output_dir = folder / "tc_aviimages"
                tc_output_dir.mkdir(exist_ok=True)
                
                avi_files = sorted(folder.glob("**/*.avi"))
                
                if not avi_files:
                    print(f"No AVI files found in folder: {folder}")
                    continue
                
                for video_path in avi_files:
                    str = os.path.basename(video_path)
                    if str.__contains__("trackcrop"):
                        tc_frames_processed, tc_global_frame_count = process_video(
                            video_path,
                            tc_output_dir, 
                            tc_combined_output_dir, 
                            folder_index,
                            tc_global_frame_count,
                            True
                        )
                        tc_total_frames += tc_frames_processed
                    else:
                        frames_processed, global_frame_count = process_video(
                            video_path, 
                            output_dir, 
                            combined_output_dir, 
                            folder_index,
                            global_frame_count,
                            False
                        )
                        total_frames += frames_processed
            '''
        cv2.destroyAllWindows()
        print(f"\nAll folders processed successfully!")
        print(f"Total frames processed across all videos: {total_frames}")
        print(f"Final global frame count: {global_frame_count - 1}")
        
        # Clean up stitched_video folder if it exists
        stitched_video_dir = root_directory / "stitched_video"
        if stitched_video_dir.exists():
            shutil.rmtree(stitched_video_dir)
        
        print("\n========== ALL PROCESSING COMPLETED SUCCESSFULLY ==========")
        print(f"All combined results are saved in: {combined_results_dir}")
        
    except Exception as e:
        print(f"\nError occurred during processing: {str(e)}")
        print("\nFull traceback:")
        traceback.print_exc()

if __name__ == "__main__":
    main()