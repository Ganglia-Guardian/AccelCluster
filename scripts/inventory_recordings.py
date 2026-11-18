"""Inventory Harp IMU recordings: what exists, where, which companion files are present, and which board recorded it.

Read-only: lists folders and reads three ``--head-mb`` slices (start, middle, end) of each ``Harp-Motion*.bin``;
nothing is written next to the data. Run natively on the host (fastest SMB path), from a list of paths (e.g. a
previous ``find``) or a root:

    uv run scripts/inventory_recordings.py --paths-from bins.txt --out inventory.tsv
    uv run scripts/inventory_recordings.py --roots Y:/3darena_behavior --out inventory.tsv

Per file: size, recording timestamp (from the name), companion files in the same folder (gh_timestamps,
mouse_centroid, gh_trackcrop), parsed mouse / week / arena / treatment hints, a duplicate key (file name + size;
the first path in sort order is the primary copy), and the board from the mean specific-force direction (unit
vector, device axes) over 8 slices across the file. Posture rotates gravity within the sagittal plane, so the
lateral axis is the one gravity least points along (``board_axes``), and "up" is the sagittal axis nearest the mean:
  lateral y, up -x -> wireless (confirmed, LABNOTES 4f); lateral y, up +z -> wired OF/SB;
  lateral x, up +y -> wired 3D arena (both wired maps from photos/datasheet, unconfirmed against data, 4f/4g).
A label is the mapping the axes are consistent with, not proof of the board; ``tilt_deg`` shows the mounting angle.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from accelcluster import harp

COMPANIONS = {"gh_timestamps": "gh_timestamps_20", "centroid": "mouse_centroid", "trackcrop": "gh_trackcrop"}
MOUSE_RE = re.compile(r"\b(\d{6}_(?:[a-z]+)?\d+[a-z]*)", re.I)
WEEK_RE = re.compile(r"(?:week|wk|w)(\d{1,2})(?![0-9])", re.I)
ARENAS = [  # (pattern on the recording path, label); first match wins
    (r"3d[_ ]?arena[_ ]?h|arenah|hightier|high[_ ]?tier", "3d_high"),
    (r"3d[_ ]?arena[_ ]?m|arenam", "3d_mid"),
    (r"3d[_ ]?arena[_ ]?l|arenal", "3d_low"),
    (r"large[_ ]?open[_ ]?field|\blof", "large_open_field"),
    (r"open[_ ]?(arena|field)", "open"),
    (r"restricted", "restricted"),
    (r"3d", "3d_unspecified"),
]
COPY_HINT = re.compile(r"copy|compare|comp_video|comp\b|clustering|cluster_output|temp|stitch", re.I)


def _valid_at(buf: bytes, i: int) -> bool:
    """A complete, checksum-valid Harp message starts at ``i``."""
    if i + 6 > len(buf) or buf[i] not in (1, 2, 3):
        return False
    end = i + buf[i + 1] + 2
    if end > len(buf) or (buf[i + 4] & ~harp.HAS_TIMESTAMP) not in harp.PAYLOAD_DTYPES:
        return False
    return sum(buf[i:end - 1]) & 0xFF == buf[end - 1]


def complete_messages(buf: bytes, resync: bool) -> bytes:
    """The run of complete messages in ``buf``: from byte 0, or (``resync``) from the first offset where 20
    consecutive checksum-valid messages start (a slice taken mid-file begins inside a message)."""
    start = 0
    if resync:
        start = -1
        for i in range(min(len(buf), 4096)):
            j, ok = i, 0
            while ok < 20 and _valid_at(buf, j):
                j += buf[j + 1] + 2
                ok += 1
            if ok == 20:
                start = i
                break
        if start < 0:
            return b""
    i = start
    while _valid_at(buf, i):  # stop at the slice end or at the first invalid (corrupt) message
        i += buf[i + 1] + 2
    return buf[start:i]


AXIS_LABELS = {  # (lateral axis, up axis and sign) -> board whose mapping predicts it (LABNOTES 4f/4g)
    (1, "-x"): "wireless", (1, "+z"): "wired_ofsb?", (0, "+y"): "wired_3d?",
}


def board_axes(g_sec: np.ndarray) -> dict:
    """Body axes from per-second unit gravity vectors (device frame). Posture rotates gravity mostly within the
    sagittal plane, so the lateral axis is the direction gravity least points along: the eigenvector of the
    smallest eigenvalue of the gravity second-moment matrix. ``lateral_purity`` = |its largest component| (1 = a
    device axis). ``up`` = the sagittal device axis (with sign) nearest the mean gravity; ``tilt_deg`` = angle of the
    mean gravity from that axis within the sagittal plane."""
    w, v = np.linalg.eigh(g_sec.T @ g_sec / len(g_sec))
    lat_vec = v[:, 0]
    lat = int(np.argmax(np.abs(lat_vec)))
    g = g_sec.mean(0)
    g /= max(np.linalg.norm(g), 1e-9)
    rest = [k for k in range(3) if k != lat]
    up = max(rest, key=lambda k: abs(g[k]))
    other = next(k for k in rest if k != up)
    up_s = f"{'+' if g[up] > 0 else '-'}{'xyz'[up]}"
    tilt = float(np.degrees(np.arctan2(g[other], abs(g[up]))))
    return {"board": AXIS_LABELS.get((lat, up_s), f"other(lat {'xyz'[lat]}, up {up_s})"),
            "lateral_axis": "xyz"[lat], "lateral_purity": round(float(abs(lat_vec[lat])), 2), "up": up_s,
            "tilt_deg": round(tilt, 1), "g_x": round(g[0], 3), "g_y": round(g[1], 3), "g_z": round(g[2], 3)}


def board_hint(path: Path, slice_bytes: int, n_slices: int = 8) -> dict:
    size = path.stat().st_size
    offsets = sorted({int(o) for o in np.linspace(0, max(0, size - slice_bytes), n_slices)})
    blank = {"lateral_axis": "", "lateral_purity": "", "up": "", "tilt_deg": "", "g_x": "", "g_y": "", "g_z": ""}
    g_sec, span, n = [], 0.0, 0
    try:
        with open(path, "rb") as f:
            for off in offsets:
                f.seek(off)
                regs = harp.decode(complete_messages(f.read(slice_bytes), resync=off > 0))
                m = regs.get((harp.EVENT, harp.REG_MOTION))
                if m is None or len(m.timestamp) < 200:
                    continue
                a = m.values[: len(m.timestamp) // 200 * 200, :3].astype(float).reshape(-1, 200, 3).mean(1)
                g_sec.append(a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9))
                span += float(m.timestamp[-1] - m.timestamp[0])
                n += len(m.timestamp) - 1
    except (harp.HarpDecodeError, OSError, IndexError, ValueError) as e:
        return {"board": "unreadable", **blank, "sampled_s": "", "hz": "", "note": f"{type(e).__name__}: {e}"[:80]}
    if sum(len(x) for x in g_sec) < 10:
        return {"board": "no_motion", **blank, "sampled_s": "", "hz": "", "note": ""}
    return {**board_axes(np.vstack(g_sec)), "sampled_s": round(span, 1), "hz": round(n / span, 1) if span > 0 else "",
            "note": ""}


def parse_hints(path: Path) -> dict:
    s = str(path).replace("\\", "/")
    parts = s.split("/")
    mouse = next((mm.group(1) for p in parts[:-1] if (mm := MOUSE_RE.search(p))), "")  # mouse folder, not recording
    weeks = [int(w) for p in parts[:-1] for w in WEEK_RE.findall(p)]
    low = s.lower()
    arena = next((lab for pat, lab in ARENAS if re.search(pat, low)), "")
    treat = ";".join(t for t in ("ldopa", "saline", "dcz", "hm4di", "pre", "post") if re.search(rf"\b{t}|_{t}", low))
    below = [q.lower() for q in parts[3:-1]]  # below drive/project/cohort: cohort names like lc_mitop_* say nothing
    if "lc" in below:
        genotype = "control"
    elif "mitopark" in below:
        genotype = "mitopark"
    elif re.search(r"(?<![a-z])mp(?![a-z])|mitop", "/".join(below)):
        genotype = "mitopark"
    elif re.search(r"(?<![a-z])lc(?![a-z])|ctrl|control", "/".join(below)):
        genotype = "control"
    else:
        genotype = ""
    return {"mouse": mouse, "week": weeks[-1] if weeks else "", "arena": arena, "treatment": treat,
            "genotype_hint": genotype, "copy_hint": "yes" if COPY_HINT.search("/".join(parts[:-1])) else ""}


def inspect(path: Path, head_bytes: int) -> dict:
    st = path.stat()
    names = os.listdir(path.parent)
    comp = {k: "yes" if any(n.startswith(v) and not n.startswith("._") for n in names) else "" for k, v in
            COMPANIONS.items()}
    ts = re.search(r"Harp-Motion(.+)\.bin$", path.name)
    return {"path": str(path), "bytes": st.st_size, "recording_time": ts.group(1) if ts else "", **comp,
            **parse_hints(path), **board_hint(path, head_bytes)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--paths-from", type=Path, help="text file, one .bin path per line (POSIX /x/... is mapped to X:/)")
    ap.add_argument("--roots", type=Path, nargs="*", default=[], help="folders to search for Harp-Motion*.bin")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--head-mb", type=float, default=0.5, help="size of each of the 8 slices read per file")
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args(argv)
    paths: list[Path] = []
    if a.paths_from:
        for line in a.paths_from.read_text().splitlines():
            line = line.strip()
            if line.endswith(".bin"):
                if re.match(r"^/[a-z]/", line) and os.name == "nt":
                    line = f"{line[1].upper()}:{line[2:]}"
                paths.append(Path(line))
    for r in a.roots:
        paths += sorted(r.rglob("Harp-Motion*.bin"))
    paths = sorted(set(paths), key=str)
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        rows = list(ex.map(lambda p: inspect(p, int(a.head_mb * 2**20)), paths))
    first: dict[tuple[str, int], str] = {}
    # duplicates: same file name and size; the primary copy is the first path not in a copy/archive/deletion folder
    for r in sorted(rows, key=lambda r: (bool(re.search(r"delet|archive|backup|old ?versions", r["path"], re.I))
                                         or r["copy_hint"] == "yes", r["path"])):
        key = (Path(r["path"]).name, r["bytes"])
        r["duplicate_of"] = first.get(key, "")
        first.setdefault(key, r["path"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} recordings -> {a.out}")


if __name__ == "__main__":
    main()
