from pathlib import Path
from tqdm import tqdm
import shlex
import argparse
import subprocess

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
    




def main() -> None:
    parser = argparse.ArgumentParser(
        description="Partition data into specified length before processing."
    )
    parser.add_argument(
        "--hours",
        type=int,
        required=True,
        help="How much data to process (in hours)"
    )
    args = parser.parse_args()

    data_path = Path("./Data")
    data_groups = list(data_path.iterdir())
    print(data_groups)

    hours_per_group = args.hours / len(data_groups)

    cutVideo(hours_per_group, data_groups[0])



if __name__ == "__main__":
    main()