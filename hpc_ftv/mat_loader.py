"""
mat_loader.py
-------------
Handles loading of MATLAB .mat files (v5 and v7.3/HDF5) into Python-native
types. Unpacks MATLAB structs, cell arrays, and char arrays automatically.

MATLAB version detection:
  - v5  (MATLAB <7.3): saved with scipy.io.loadmat
  - v7.3 (MATLAB >=7.3): saved as HDF5, loaded with h5py

Install dependencies:
    pip install scipy h5py mat73 numpy

mat73 is optional but provides the cleanest v7.3 loading experience.
"""

import numpy as np
from pathlib import Path


# ── Version detection ────────────────────────────────────────────────────────

def _is_hdf5(filepath: str) -> bool:
    """Check magic bytes to detect HDF5 (MATLAB v7.3) format."""
    with open(filepath, "rb") as f:
        return f.read(4) == b"\x89HDF"


# ── Recursive struct/cell unpacker for scipy.io.loadmat output ───────────────

def _unpack_scipy(val):
    """
    Recursively convert the awkward numpy types that scipy.io.loadmat
    produces into plain Python dicts, lists, and scalars.

    MATLAB type      -> Python type
    ──────────────────────────────
    struct (np.void) -> dict
    cell array       -> list
    char array       -> str
    numeric array    -> np.ndarray (kept as-is for speed)
    scalar           -> Python scalar
    """
    if isinstance(val, np.ndarray):
        # Squeeze out MATLAB's singleton dimensions (everything is at least 2D)
        val = val.squeeze()

        # Structured array = MATLAB struct
        if val.dtype.names:
            return {name: _unpack_scipy(val[name]) for name in val.dtype.names}

        # Object array = MATLAB cell array or array of structs
        if val.dtype == object:
            # Single item — unwrap it
            if val.shape == ():
                return _unpack_scipy(val.item())
            return [_unpack_scipy(v) for v in val.flat]

        # Character array -> string
        if val.dtype.kind == "U" or val.dtype.kind == "S":
            return str(val)

        # Scalar numeric
        if val.ndim == 0:
            return val.item()

        return val  # plain numeric array — keep as numpy

    # numpy scalar types
    if isinstance(val, (np.generic,)):
        return val.item()

    return val


def _load_scipy(filepath: str, variables: list = None) -> dict:
    """Load a v5 .mat file via scipy, unpacking all variables."""
    import scipy.io
    raw = scipy.io.loadmat(
        filepath,
        squeeze_me=True,           # removes singleton dims
        struct_as_record=False,    # gives cleaner struct access
        variable_names=variables,  # load only what you need
    )
    # Filter out MATLAB metadata keys (start with __)
    return {
        k: _unpack_scipy(v)
        for k, v in raw.items()
        if not k.startswith("__")
    }


# ── HDF5 / v7.3 loader ───────────────────────────────────────────────────────

def _unpack_h5(item, f):
    """
    Recursively unpack h5py Groups/Datasets into Python-native types.

    HDF5 datasets that are MATLAB object references need the root file
    handle `f` to dereference them.
    """
    import h5py

    if isinstance(item, h5py.Group):
        return {k: _unpack_h5(item[k], f) for k in item.keys()}

    if isinstance(item, h5py.Dataset):
        data = item[()]  # read into numpy

        # MATLAB stores strings as uint16 arrays
        if data.dtype.kind == "u" and item.attrs.get("MATLAB_class") == b"char":
            try:
                return "".join(chr(c) for c in data.flat)
            except Exception:
                pass

        # Object reference arrays (cell arrays, struct arrays stored as refs)
        if data.dtype == object or str(data.dtype).startswith("|O"):
            try:
                if data.ndim == 0:
                    return _unpack_h5(f[data.item()], f)
                out = np.empty(data.shape, dtype=object)
                for idx in np.ndindex(data.shape):
                    out[idx] = _unpack_h5(f[data[idx]], f)
                return out.squeeze().tolist()
            except Exception:
                return data

        # Numeric: MATLAB stores in column-major order, transpose to row-major
        arr = np.array(data)
        if arr.ndim >= 2:
            arr = arr.T  # MATLAB column-major -> Python row-major
        return arr.squeeze()

    return item


def _load_h5(filepath: str, variables: list = None) -> dict:
    """Load a v7.3 .mat file (HDF5) via h5py."""
    try:
        import h5py
    except ImportError:
        raise ImportError(
            "h5py is required for MATLAB v7.3 files.\n"
            "Install with: pip install h5py"
        )

    result = {}
    with h5py.File(filepath, "r") as f:
        keys = variables if variables else [k for k in f.keys() if not k.startswith("#")]
        for k in keys:
            if k in f:
                result[k] = _unpack_h5(f[k], f)
            else:
                raise KeyError(f"Variable '{k}' not found in {filepath}")
    return result


# ── Public API ───────────────────────────────────────────────────────────────

def load_mat(filepath: str, variables: list = None) -> dict:
    """
    Load a .mat file regardless of MATLAB version.

    Parameters
    ----------
    filepath  : path to .mat file
    variables : list of variable names to load (None = load all).
                Recommended — only load what you need for speed.

    Returns
    -------
    dict of {variable_name: Python/numpy object}

    Examples
    --------
    >>> acc = load_mat("AccTrunc34trunc.mat",
    ...                variables=["pairedextractedacced", "fileid"])
    >>> sess = load_mat("./Results/test1/session_1_out.mat",
    ...                 variables=["Clusters", "Library"])
    """
    filepath = str(filepath)
    if not Path(filepath).exists():
        raise FileNotFoundError(f"Cannot find: {filepath}")

    if _is_hdf5(filepath):
        print(f"  Detected MATLAB v7.3 (HDF5): {filepath}")
        return _load_h5(filepath, variables)
    else:
        print(f"  Detected MATLAB v5: {filepath}")
        return _load_scipy(filepath, variables)


# ── Helpers for the specific variables used in this pipeline ─────────────────

def load_acc_trunc(filepath: str) -> tuple:
    """
    Load AccTrunc34trunc.mat and return (pairedextractedacced, fileid).

    AccTrunc34trunc columns (0-indexed in Python, was 1-indexed in MATLAB):
        col 0: (unused in this script)
        col 1: frame number
        col 2: (unused)
        col 3: cluster ID
    """
    data = load_mat(filepath, variables=["pairedextractedacced", "fileid"])
    return data["pairedextractedacced"], data["fileid"]


def load_session(filepath: str) -> tuple:
    """
    Load session_1_out.mat and return (Clusters, Library).

    Library is expected to have a 'clusters' field whose length gives
    the number of clusters.
    """
    data = load_mat(filepath, variables=["Clusters", "Library"])
    return data["Clusters"], data["Library"]


def get_cluster_count(library) -> int:
    """
    Extract number of clusters from the Library object,
    regardless of how it was unpacked (dict or object).
    """
    if isinstance(library, dict):
        clusters = library.get("clusters", library.get("Clusters"))
    else:
        # Might be a plain numpy array or object with attribute
        clusters = getattr(library, "clusters", library)

    if clusters is None:
        raise ValueError("Cannot find 'clusters' field in Library")

    if isinstance(clusters, list):
        return len(clusters)
    if isinstance(clusters, np.ndarray):
        return clusters.shape[0] if clusters.ndim > 0 else 1
    return int(clusters)


# ── Quick test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "AccTrunc34trunc.mat"
    result = load_mat(path)
    for k, v in result.items():
        t = type(v).__name__
        shape = getattr(v, "shape", len(v) if hasattr(v, "__len__") else "scalar")
        print(f"  {k:30s} {t:15s} shape/len: {shape}")