"""Method-agnostic view of one processed output directory.

Every method receives a ``Dataset`` and must return labels on the **video frame grid**
(frame k <-> camera pulse k), one int per frame, 0 = unlabelled. Evaluation runs on that grid,
subsampled to ``GRID_FRAMES`` (0.3 s), so methods with different native time steps compare fairly.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from . import harp
from .distance import cdf_transform
from .features import BIN_COUNTS, clean_motion
from .tracking import clean_track

FPS = 30
GRID_FRAMES = 9  # 0.3 s evaluation grid = one MATLAB window

ARENA_PATTERNS = [  # recording-name pattern -> arena label (first match wins; names lower-cased)
    (r"restric", "restricted"),  # also the "restriced" typo in some folder names
    (r"large[_ ]?open[_ ]?field|(?<![a-z])lof(?![a-z])", "large_open_field"),
    (r"open[_ ]?(arena|field)", "open"),
    (r"3d[_ ]?arena[_ ]?l(?![a-z])|low[_ ]?tier", "3d_low"),
    (r"(3d[_ ]?)?arena[_ ]?m(?![a-z])|mid[_ ]?tier", "3d_mid"),
    # MitoPark spellings: 3d_arena_h, arenah, 3d_arena_high, high_tier, high_arena, 3d_arena_high_tier
    (r"(3d[_ ]?)?arena[_ ]?h(?![a-z])|arena[_ ]?high|high[_ ]?(tier|arena)", "3d_high"),
]


def arena_of(recording: str) -> str:
    low = recording.lower()
    for pat, name in ARENA_PATTERNS:
        if re.search(pat, low):
            return name
    return recording


@dataclass
class Part:
    part_id: str
    recording: str
    arena: str
    frame_t: np.ndarray  # sorted camera pulse times (Harp clock), one per video frame
    centroid_csv: Path | None
    decoded: Path

    def motion(self) -> tuple[np.ndarray, np.ndarray]:
        """Cleaned motion: (t, raw[n, 9]) as used by the window features."""
        m = pd.read_parquet(self.decoded / "motion.parquet")
        cm = clean_motion(m["t"].to_numpy(), m[list(harp.MOTION_COLUMNS)].to_numpy(np.int64))
        return cm.t, cm.raw

    @cached_property
    def centroid_raw(self) -> np.ndarray | None:
        """Video-tracked centroid (x, y px) per frame, as the tracker wrote it."""
        if self.centroid_csv is None:
            return None
        return pd.read_csv(self.centroid_csv, header=None, usecols=[4, 5]).to_numpy(float)

    @cached_property
    def centroid(self) -> np.ndarray | None:
        """Centroid with tracker jumps removed (``tracking.clean_track``); NaN where the position is unknown."""
        raw = self.centroid_raw
        return None if raw is None else clean_track(raw)[0]


class Dataset:
    def __init__(self, out: Path):
        self.out = Path(out)
        dec = json.loads((self.out / "decode.manifest.json").read_text())
        self.parts: list[Part] = []
        for p in dec["parts"]:
            d = self.out / "decoded" / p["part_id"]
            c = p.get("centroid")
            self.parts.append(Part(
                part_id=p["part_id"], recording=p["recording"], arena=arena_of(p["recording"]),
                frame_t=np.sort(pd.read_parquet(d / "cam_pulses.parquet")["t"].to_numpy()),
                centroid_csv=Path(c) if c and c != "None" else None, decoded=d,
            ))

    @cached_property
    def windows(self) -> pd.DataFrame:
        return pd.read_parquet(self.out / "windows.parquet")

    @cached_property
    def bin_counts(self) -> list[int]:
        """Bins per feature of ``hist.npy`` (windows manifest; MATLAB layout for older outputs)."""
        m = self.out / "windows.manifest.json"
        counts = json.loads(m.read_text()).get("bin_counts") if m.exists() else None
        return list(counts) if counts else list(BIN_COUNTS)

    @cached_property
    def window_cdf(self) -> np.ndarray:
        """Window histograms in emd (cumulative) space, rows aligned with ``windows``."""
        return cdf_transform(np.load(self.out / "hist.npy"), self.bin_counts)

    @cached_property
    def window_features(self) -> np.ndarray:
        """``features.parquet`` (optional, for ``hmm_features``), rows aligned with ``windows``."""
        f = pd.read_parquet(self.out / "features.parquet")
        if not np.array_equal(f["window"].to_numpy(), self.windows["window"].to_numpy()):
            raise ValueError(f"{self.out}: features.parquet doesn't match windows.parquet")
        return f.drop(columns="window").to_numpy(np.float32)

    def mouse_of(self, part_id: str) -> str:
        """Animal of a part: the leading ``<6 digits>_<n>`` of its recording name (e.g. 021125_20, 030926_f6)."""
        m = re.match(r"\d{6}_[a-z]?\d+", part_id)
        return m.group(0) if m else part_id

    def windows_to_frames(self, window_labels: np.ndarray) -> dict[str, np.ndarray]:
        """Expand per-window labels to frames: frame k gets the label of the window covering pulse time t_k."""
        w = self.windows
        out = {}
        for p in self.parts:
            m = (w["part_id"] == p.part_id).to_numpy()
            ts, te, lab = w["t_start"].to_numpy()[m], w["t_end"].to_numpy()[m], window_labels[m]
            fl = np.zeros(len(p.frame_t), dtype=np.int64)
            if not len(ts):  # every window dropped (data loss, board off)
                out[p.part_id] = fl
                continue
            i = np.searchsorted(ts, p.frame_t, side="right") - 1
            ok = (i >= 0) & (p.frame_t <= te[np.clip(i, 0, None)] + 1 / 200)  # within window (one sample of slack)
            fl[ok] = lab[i[ok]]
            out[p.part_id] = fl
        return out


def session_time(ds: Dataset) -> np.ndarray:
    """Seconds since the start of each window's session (recording): the parts' start times (Harp file names) plus the
    time since the part's first sample (``part_s``; outputs before 2026-12-25 don't have it: since the part's first
    window, which is off when the start of a part was dropped). Rows aligned with ``ds.windows``."""
    members = ds.members if isinstance(ds, CohortDataset) else [ds]
    out = []
    for d in members:
        dec = json.loads((d.out / "decode.manifest.json").read_text())
        start = {p["part_id"]: pd.Timestamp(p["start"]) for p in dec["parts"]}
        parts = pd.DataFrame(dec["parts"])  # the session starts with its first part, also if that has no windows
        s0 = pd.to_datetime(parts["start"]).groupby(parts["recording"]).min()
        w = pd.read_parquet(d.out / "windows.parquet")
        within = w["part_s"] if "part_s" in w else w["t_start"] - w.groupby("part_id")["t_start"].transform("min")
        out.append(((w["part_id"].map(start) - w["recording"].map(s0)).dt.total_seconds() + within).to_numpy())
    return np.concatenate(out)


def open_dataset(path: Path | str) -> Dataset:
    """A ``Dataset`` for one output directory, or a ``CohortDataset`` for a directory whose subdirectories are
    per-animal outputs (e.g. ``ac-out/wt1/legacy/<mouse>/``)."""
    path = Path(path)
    if (path / "windows.parquet").exists():
        return Dataset(path)
    members = sorted(p for p in path.iterdir() if (p / "windows.parquet").exists())
    if not members:
        raise FileNotFoundError(f"{path}: no windows.parquet in it or in its subdirectories")
    return CohortDataset(members)


class CohortDataset(Dataset):
    """Several per-animal output directories (one ``ac-decode``/``ac-windows`` run per mouse) as one dataset.

    Parts and windows are concatenated in the given order; ``windows["mouse"]`` names each window's animal. All
    directories must share the feature layout (``bin_counts``). Part ids are usually unique because recording names
    carry the mouse id; where they repeat across directories (e.g. cohort 2's ``021626`` mice, whose recording folders
    are named only by arena and date), every part id is prefixed with its directory name (``<mouse>/<part id>``), in
    ``parts`` and ``windows`` alike. Works wherever a ``Dataset`` does: methods, evaluation, ``windows_to_frames``.
    """

    def __init__(self, outs: list[Path] | list[str]):  # no super().__init__: per-animal Datasets hold the files
        self.members = [Dataset(Path(o)) for o in outs]
        self.out = Path(outs[0]).parent
        ids = [p.part_id for d in self.members for p in d.parts]
        self.prefixed = len(set(ids)) != len(ids)
        if self.prefixed:
            for d in self.members:
                for p in d.parts:
                    p.part_id = f"{d.out.name}/{p.part_id}"  # Part.decoded keeps the on-disk path
        self.parts = [p for d in self.members for p in d.parts]
        counts = {tuple(d.bin_counts) for d in self.members}
        if len(counts) != 1:
            raise ValueError(f"directories have different feature layouts: {counts}")

    @cached_property
    def windows(self) -> pd.DataFrame:
        frames = []
        for d in self.members:
            w = d.windows.assign(mouse=d.out.name)
            if self.prefixed:
                w["part_id"] = d.out.name + "/" + w["part_id"].astype(str)
            frames.append(w)
        return pd.concat(frames, ignore_index=True)

    @cached_property
    def bin_counts(self) -> list[int]:
        return self.members[0].bin_counts

    @cached_property
    def window_cdf(self) -> np.ndarray:
        return np.vstack([d.window_cdf for d in self.members])

    @cached_property
    def window_features(self) -> np.ndarray:
        return np.vstack([d.window_features for d in self.members])
