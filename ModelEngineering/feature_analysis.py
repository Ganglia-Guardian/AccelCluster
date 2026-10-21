"""
feature_analysis.py - Issue #41: "Data analysis on each feature"
=================================================================

What this script does
---------------------
AccelCluster turns head-mounted IMU data into behavior clusters. Before the
clustering step it computes four FEATURES from the accelerometer/gyroscope and
bins each one with hardcoded histogram edges (30 bins total). This script
looks at those four features in detail, so we can judge whether the features
and their bin edges are a good fit for the data.

It reads the pipeline output file ``session_1_out.mat`` (READ ONLY - the file
is never modified) and produces, in an output folder:

    summary.md                     - a written report with all key numbers
    feature_summary_stats.csv      - mean, median, spread, percentiles, ...
    bin_occupancy.csv              - % of samples falling into each model bin
    feature_correlations.csv       - how strongly features move together
    mobility_threshold_sweep.csv   - % immobile for different cutoffs
    cluster_profiles.csv           - size, session make-up, features per cluster
    fig1_feature_histograms.png    - distribution of each feature + bin edges
    fig2_bin_occupancy.png         - share of samples in each model bin
    fig3_feature_correlations.png  - correlation heatmaps
    fig4_feature_timeseries.png    - each feature over the recording
    fig5_mobility_threshold.png    - immobile % vs. the mobility cutoff
    fig6_cluster_exemplars.png     - the 30-bin "fingerprint" of each cluster
    fig7_cluster_session_mix.png   - which session each cluster's windows came from

Where the data comes from (MATLAB pipeline, for reference)
----------------------------------------------------------
1. processData.m
   - scales raw IMU counts to g (accel, +/-4 g) and deg/s (gyro, +/-1000 deg/s)
   - 7-sample median filter on every channel
   - 0.5 Hz 1st-order Butterworth high-pass -> BODY acceleration (BA);
     GRAVITY acceleration (GA) = raw - BA  (GA follows head orientation/tilt)
   - totAccelBA = sqrt(x_BA^2 + y_BA^2 + z_BA^2)
2. findFeaturesWireless3DArena.m  (3D arena + wireless, the lab's standard)
   - feature 1 = -x_GA            head pitch (anterior-posterior gravity)
   - feature 2 = -z               dorsal-ventral acceleration (raw, NOT filtered)
   - feature 3 = -gyro.z          head turning speed
   - feature 4 = log(totAccelBA)  movement intensity (mobile vs. immobile)
   Bin edges come from hardHistNew.mat: 11 + 11 + 6 + 2 = 30 bins.
3. runBuildMatrix.m
   - cuts the signal into non-overlapping 60-sample windows (0.3 s at 200 Hz)
   - each window -> 30 numbers: for each feature, the fraction of the window's
     60 samples that fall in each bin (so every feature block sums to 1)
4. runDistanceSim.m + apclusterSparse.m
   - EMD similarity between every pair of windows -> affinity propagation

How to run (from the AccelCluster-ModelEngineering folder)
----------------------------------------------------------
    python ModelEngineering/feature_analysis.py
    python ModelEngineering/feature_analysis.py --mat "path/to/session_1_out.mat"
    python ModelEngineering/feature_analysis.py --out "path/to/output_folder"

Requirements: numpy, h5py, pandas, matplotlib (see requirements.txt).
"""

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
import argparse                     # command-line options (--mat, --out, ...)
from pathlib import Path            # OS-independent file paths

import h5py                         # reads MATLAB v7.3 .mat files (they are HDF5)
import matplotlib                   # plotting library
matplotlib.use("Agg")               # draw straight to files; no window needed
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np                  # fast array math
import pandas as pd                 # tables, CSV output, rolling averages


# ---------------------------------------------------------------------------
# Default locations
# ---------------------------------------------------------------------------
# The Model Engineering test run (mouse 011725_10, hightier + openfield
# stitched together) lives on NAS1. Override with --mat / --details / --out.
DEFAULT_RESULTS_DIR = Path(
    r"X:\Members\AccelCluster-ModelEngineering\Test-Data\011725_10"
    r"\Combined_Results\Results\test1"
)
DEFAULT_MAT = DEFAULT_RESULTS_DIR / "session_1_out.mat"
# Cluster_detail_results.csv has one row per window, including the name of the
# session folder that window came from (Folder_Name). We use it to split the
# stitched data back into its sessions.
DEFAULT_DETAILS = DEFAULT_RESULTS_DIR / "Cluster_detail_results.csv"
# Results are written next to this script, inside the branch folder, so the
# shared NAS folder is never written to.
DEFAULT_OUT = Path(__file__).resolve().parent / "results" / "issue41_feature_analysis"


# ---------------------------------------------------------------------------
# Recording constants (must match VPAPPAxes.m / processData.m)
# ---------------------------------------------------------------------------
SAMPLE_RATE_HZ = 200        # Sensor.Vars.fs
GYRO_RANGE_DPS = 1000       # Sensor.Vars.gyrRg -> gyro saturates at +/-1000 deg/s


# ---------------------------------------------------------------------------
# Feature descriptions
# ---------------------------------------------------------------------------
# The labels saved inside session_1_out.mat (vars.labels = 'x GA', 'y',
# 'gyr y', ...) are left over from an older version of the code and do NOT
# describe what findFeaturesWireless3DArena.m actually computes, so we use our
# own names here. These names assume the 3D arena + wireless option.
FEATURES = [
    {
        "short": "F1 head pitch",
        "name": "Head pitch (gravity, anterior-posterior)",
        "signal": "-x_GA",
        "unit": "g",
        # A more negative value = head tilted further UP (per lab notes).
        "bin_names": None,
    },
    {
        "short": "F2 dorsal-ventral",
        "name": "Dorsal-ventral acceleration",
        "signal": "-z (raw: gravity + body)",
        "unit": "g",
        "bin_names": None,
    },
    {
        "short": "F3 head turning",
        "name": "Head turning speed (gyroscope)",
        "signal": "-gyro z",
        "unit": "deg/s",
        "bin_names": None,
    },
    {
        "short": "F4 movement",
        "name": "Movement intensity (body acceleration)",
        "signal": "log(totAccelBA)",
        "unit": "log g",
        # Feature 4 has only 2 bins: below the cutoff = immobile, above = mobile.
        "bin_names": ["immobile", "mobile"],
    },
]


# ---------------------------------------------------------------------------
# Thresholds used to flag bins in the report
# ---------------------------------------------------------------------------
NEAR_EMPTY_PCT = 1.0        # a bin holding < 1% of samples carries little info
DOMINANT_PCT = 50.0         # a bin holding > 50% of samples dominates its feature


# ---------------------------------------------------------------------------
# Plot styling (light theme, colorblind-checked palette)
# ---------------------------------------------------------------------------
SURFACE = "#fcfcfb"         # chart background
INK = "#0b0b0b"             # main text
INK_2 = "#52514e"           # secondary text / axes
GRID = "#e4e3df"            # faint grid lines
# Session colors, in fixed order (1st session blue, 2nd orange, ...). The first
# three are safe together for colorblind readers.
SESSION_COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]
# Single-hue (blue) ramp for magnitudes, e.g. the exemplar heatmap.
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "seq_blue", [SURFACE, "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#104281", "#0d366b"]
)
# Diverging ramp for correlations: blue = negative, gray = 0, red = positive.
DIVERGING = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#104281", "#3987e5", "#f0efec", "#e66767", "#a32d2d"]
)

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK_2,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "text.color": INK,
    "axes.grid": True,
    "axes.axisbelow": True,         # draw grid lines behind bars, not over them
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
    "axes.titlesize": 11,
    "legend.frameon": False,
})


# ===========================================================================
# 1. LOADING THE DATA
# ===========================================================================
def read_cell_array(mat_file, dataset_path):
    """Read a MATLAB cell array of numeric arrays as a list of 1-D numpy arrays.

    In a v7.3 .mat file a cell array is stored as an array of *references*;
    each reference points to the real data somewhere else in the file.
    """
    references = mat_file[dataset_path][()].ravel()
    return [np.asarray(mat_file[ref]).ravel() for ref in references]


def load_session_out(mat_path):
    """Load only the parts of session_1_out.mat this analysis needs.

    The file also holds an ~1 GB similarity matrix (Clusters.sim). We skip it
    on purpose so the script stays fast and light on memory.
    """
    with h5py.File(mat_path, "r") as f:     # "r" = read only, file is untouched
        data = {
            # StructData.func{1..4}: the four feature signals, one value per sample
            "features": read_cell_array(f, "StructData/func"),
            # StructData.histCutOff.thresh{1..4}: bin edges actually used by the model
            "thresholds": read_cell_array(f, "StructData/histCutOff/thresh"),
            # StructData.logflag: 1 if the feature was log-transformed (feature 4)
            "log_flag": np.asarray(f["StructData/logflag"]).ravel().astype(bool),
            # Matrix.win: the 30-bin histogram row of every window.
            # HDF5 stores MATLAB matrices transposed, so .T restores (windows x 30).
            "window_matrix": np.asarray(f["Matrix/win"]).T,
            # Matrix.binSize: samples per window (60)
            "window_size": int(np.asarray(f["Matrix/binSize"]).ravel()[0]),
            # Clusters.idx: cluster number (1..K) of every window
            "cluster_idx": np.asarray(f["Clusters/idx"]).ravel().astype(int),
            # Clusters.param: the affinity propagation "preference" that was used
            "preference": float(np.asarray(f["Clusters/param"]).ravel()[0]),
            # Library.exemplars: the 30-bin row of each cluster's exemplar window.
            # Row k belongs to cluster k+1 (runClusterRelabeling numbers clusters
            # in the same sorted order as Library.exemplarsIdx).
            "exemplars": np.asarray(f["Library/exemplars"]).T,
            # Library.exemplarsIdx: which window is the exemplar of each cluster
            "exemplar_windows": np.asarray(f["Library/exemplarsIdx"]).ravel().astype(int),
        }
    return data


def load_window_sessions(details_csv, n_windows):
    """Return the session (folder) name of every window, as a numpy array.

    If Cluster_detail_results.csv is missing or doesn't match the .mat file,
    every window is labelled "all" and the per-session comparisons collapse
    into a single group.
    """
    if details_csv is not None and Path(details_csv).exists():
        details = pd.read_csv(details_csv)
        if "Folder_Name" in details and len(details) == n_windows:
            return details["Folder_Name"].astype(str).to_numpy()
        print(f"WARNING: {details_csv} does not match the .mat file "
              f"({len(details)} rows vs {n_windows} windows); treating data as one session.")
    else:
        print("WARNING: no Cluster_detail_results.csv found; treating data as one session.")
    return np.full(n_windows, "all")


# ===========================================================================
# 2. HELPER CALCULATIONS
# ===========================================================================
def model_bin_edges(thresholds, is_log):
    """Return the model's bin edges in the same units as the feature values.

    For the log feature (feature 4) MATLAB stores the edges in raw g
    ([-inf, exp(-3), inf]) and bins exp(feature). Taking the log of the edges
    instead gives the identical binning, but in log units, so the edges line
    up with the log values we plot.
    """
    edges = np.array(thresholds, dtype=float)
    if is_log:
        finite = np.isfinite(edges)
        edges[finite] = np.log(edges[finite])
    return edges


def bin_index(values, edges):
    """Assign each value to a model bin, exactly like MATLAB's histc.

    Bin i holds values with edges[i] <= value < edges[i+1]. Values that fall
    outside every bin (NaN, or exactly +inf) get -1 and are not counted, which
    is also what the MATLAB code does when it drops histc's last element.
    """
    idx = np.searchsorted(edges, values, side="right") - 1
    n_bins = len(edges) - 1
    idx[(idx < 0) | (idx >= n_bins) | np.isnan(values)] = -1
    return idx


def bin_occupancy_pct(values, edges):
    """Percentage of samples in each model bin."""
    idx = bin_index(values, edges)
    counts = np.bincount(idx[idx >= 0], minlength=len(edges) - 1)
    return 100.0 * counts / max(len(values), 1)


def bin_labels(edges, bin_names=None):
    """Readable labels for each bin, e.g. '< -1', '-1 to -0.778', '>= 1'."""
    def fmt(x):
        return f"{x:.3g}"

    labels = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if np.isneginf(lo):
            labels.append(f"< {fmt(hi)}")
        elif np.isposinf(hi):
            labels.append(f">= {fmt(lo)}")
        else:
            labels.append(f"{fmt(lo)} to {fmt(hi)}")
    if bin_names:                       # e.g. add "immobile"/"mobile" to feature 4
        labels = [f"{label} ({name})" for label, name in zip(labels, bin_names)]
    return labels


def summary_stats(values):
    """Descriptive statistics of one feature (non-finite values excluded)."""
    finite = values[np.isfinite(values)]
    series = pd.Series(finite)
    pct = np.percentile(finite, [1, 5, 25, 50, 75, 95, 99])
    return {
        "n_samples": len(values),
        "n_non_finite": int(len(values) - len(finite)),   # -inf / NaN values skipped
        "mean": finite.mean(),
        "std": finite.std(),
        "min": finite.min(),
        "p1": pct[0], "p5": pct[1], "p25": pct[2], "median": pct[3],
        "p75": pct[4], "p95": pct[5], "p99": pct[6],
        "max": finite.max(),
        # skew > 0: long tail to the right; < 0: long tail to the left
        "skew": series.skew(),
        # excess kurtosis > 0: heavier tails / sharper peak than a normal curve
        "kurtosis": series.kurt(),
    }


def window_means(values, window_size):
    """Average a sample-level signal within each 60-sample window.

    Non-finite samples (the single -inf at the start of feature 4) are ignored
    so they don't turn a whole window's mean into -inf.
    """
    clean = np.where(np.isfinite(values), values, np.nan)
    return np.nanmean(clean.reshape(-1, window_size), axis=1)


def markdown_table(df, float_fmt="{:.3f}"):
    """Turn a DataFrame into a Markdown table (no extra packages needed)."""
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return float_fmt.format(v)
        return str(v)

    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    divider = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, divider, *rows])


# ===========================================================================
# 3. FIGURES
# ===========================================================================
def save(fig, path):
    """Save a figure as PNG and free its memory."""
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_histograms(features, edges_list, groups, colors, out_path):
    """Fig 1: distribution of each feature per session, with the model's bin edges.

    Each panel shows the density of one feature (fine 200-bin histogram, drawn
    as a line per session). Dashed vertical lines are the hardcoded edges the
    model uses to make its coarse bins - this shows whether the edges sit where
    the data actually is.
    """
    fig, axes = plt.subplots(len(features), 1, figsize=(9, 3.0 * len(features)))
    for ax, meta, values, edges in zip(axes, FEATURES, features, edges_list):
        finite_all = values[np.isfinite(values)]
        # x-range: cover 99.8% of the data AND every finite model edge
        finite_edges = edges[np.isfinite(edges)]
        lo = min(np.percentile(finite_all, 0.1), finite_edges.min())
        hi = max(np.percentile(finite_all, 99.9), finite_edges.max())
        pad = 0.05 * (hi - lo)
        grid = np.linspace(lo - pad, hi + pad, 201)

        for name, mask in groups.items():
            v = values[mask]
            v = v[np.isfinite(v)]
            density, _ = np.histogram(v, bins=grid, density=True)
            ax.step(grid[:-1], density, where="post", lw=2, color=colors[name], label=name)

        for e in finite_edges:            # model bin edges
            ax.axvline(e, color=INK_2, lw=0.8, ls="--", alpha=0.6)

        ax.set_title(f"{meta['short']}: {meta['name']}  [{meta['signal']}]", loc="left")
        ax.set_xlabel(meta["unit"])
        ax.set_ylabel("density")
        ax.set_xlim(grid[0], grid[-1])
    axes[0].legend(loc="upper right", title="session")
    fig.suptitle("Feature distributions (dashed lines = model bin edges)", x=0.01, ha="left", y=1.0)
    fig.tight_layout()
    save(fig, out_path)


def plot_bin_occupancy(occupancy, colors, out_path):
    """Fig 2: % of samples in each of the model's 30 bins, per session.

    A bar near zero = a bin that almost never gets used (wasted resolution).
    One very tall bar = most of the data lands in one bin (lost detail).
    """
    fig, axes = plt.subplots(len(FEATURES), 1, figsize=(10, 3.2 * len(FEATURES)))
    sessions = list(colors)
    for f_i, (ax, meta) in enumerate(zip(axes, FEATURES)):
        rows = occupancy[occupancy["feature"] == meta["short"]]
        labels = rows[rows["session"] == sessions[0]]["bin_label"].tolist()
        x = np.arange(len(labels))
        width = 0.8 / len(sessions)
        for s_i, name in enumerate(sessions):
            pct = rows[rows["session"] == name]["pct_samples"].to_numpy()
            # thin white edge = small visual gap between neighbouring bars
            ax.bar(x + (s_i - (len(sessions) - 1) / 2) * width, pct, width,
                   color=colors[name], edgecolor=SURFACE, linewidth=1.5, label=name)
        ax.axhline(NEAR_EMPTY_PCT, color=INK_2, lw=0.8, ls=":")
        ax.text(len(labels) - 0.5, NEAR_EMPTY_PCT, f" {NEAR_EMPTY_PCT:g}%", va="bottom",
                ha="right", color=INK_2, fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
        ax.set_ylabel("% of samples")
        ax.set_title(f"{meta['short']} ({meta['unit']})", loc="left")
        ax.grid(axis="x", visible=False)
    # F1's low bins are nearly empty, so the upper-left corner is free space
    axes[0].legend(loc="upper left", title="session")
    fig.suptitle("Model bin occupancy (30 bins total)", x=0.01, ha="left", y=1.0)
    fig.tight_layout()
    save(fig, out_path)


def plot_correlations(corr_by_group, out_path):
    """Fig 3: Pearson correlation between the 4 features, one heatmap per session.

    +1 = two features always rise together, -1 = one rises as the other falls,
    0 = unrelated. Highly correlated features carry overlapping information.
    """
    names = [m["short"] for m in FEATURES]
    groups = list(corr_by_group)
    fig, axes = plt.subplots(1, len(groups), figsize=(4.6 * len(groups), 4.4), squeeze=False)
    for g_i, (ax, group) in enumerate(zip(axes[0], groups)):
        matrix = corr_by_group[group]
        im = ax.imshow(matrix, cmap=DIVERGING, vmin=-1, vmax=1)
        for i in range(len(names)):
            for j in range(len(names)):
                value = matrix[i, j]
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=9,
                        color=SURFACE if abs(value) > 0.6 else INK)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
        ax.set_yticks(range(len(names)))
        # feature names only on the first panel; the rows are the same in all panels
        ax.set_yticklabels(names if g_i == 0 else [], fontsize=8)
        ax.set_title(group, loc="left")
        ax.grid(False)
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="Pearson r")
    fig.suptitle("Feature correlations (sample level)", x=0.01, ha="left")
    save(fig, out_path)


def plot_timeseries(win_means, window_session, window_size, colors, out_path):
    """Fig 4: each feature over the whole stitched recording.

    Values are averaged per 0.3 s window and then smoothed with a 30 s rolling
    mean, so slow changes (e.g. the mouse settling down) are visible. Colors
    show which session each stretch belongs to.
    """
    minutes = np.arange(len(window_session)) * window_size / SAMPLE_RATE_HZ / 60.0
    smooth_windows = int(round(30 * SAMPLE_RATE_HZ / window_size))     # 30 s
    fig, axes = plt.subplots(len(FEATURES), 1, figsize=(10, 2.4 * len(FEATURES)), sharex=True)
    for f_i, (ax, meta) in enumerate(zip(axes, FEATURES)):
        smooth = pd.Series(win_means[:, f_i]).rolling(smooth_windows, center=True,
                                                      min_periods=1).mean()
        for name in colors:
            mask = window_session == name
            ax.plot(minutes[mask], smooth[mask], lw=2, color=colors[name], label=name)
        ax.set_ylabel(meta["unit"])
        ax.set_title(meta["short"], loc="left")
    # legend sits above the first panel so it never covers the lines
    axes[0].legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), title="session", ncol=len(colors))
    axes[-1].set_xlabel("minutes from start of stitched recording")
    fig.suptitle("Features over time (30 s rolling mean)", x=0.01, ha="left", y=1.0)
    fig.tight_layout()
    save(fig, out_path)


def plot_mobility_sweep(sweep, model_cutoff, colors, out_path):
    """Fig 5: how the immobile percentage changes as the cutoff moves.

    The model calls a sample immobile when log(totAccelBA) < -3. A steep curve
    near -3 means the immobile/mobile split is very sensitive to that choice.
    """
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for name in colors:
        rows = sweep[sweep["session"] == name]
        ax.plot(rows["log_cutoff"], rows["pct_immobile"], lw=2, color=colors[name], label=name)
    ax.axvline(model_cutoff, color=INK_2, lw=1, ls="--")
    # label to the LEFT of the line, in the empty area above the flat part of the curves
    ax.text(model_cutoff, 50, f"model cutoff = {model_cutoff:g}  \n({np.exp(model_cutoff):.3f} g)  ",
            color=INK_2, fontsize=8, va="center", ha="right")
    ax.set_xlabel("log(totAccelBA) cutoff")
    ax.set_ylabel("% of samples called immobile")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper left", title="session")
    ax.set_title("Sensitivity of the mobile/immobile split", loc="left")
    save(fig, out_path)


def plot_exemplars(exemplars, edges_list, cluster_sizes, out_path):
    """Fig 6: the 30-bin fingerprint of every cluster's exemplar window.

    Each row is a cluster; each column is one model bin. Darker = a larger
    fraction of that window's samples fell in that bin. White vertical lines
    separate the four features. Python version of imagesc(Library.exemplars).
    """
    n_clusters = exemplars.shape[0]
    fig, ax = plt.subplots(figsize=(11, 0.26 * n_clusters + 2))
    im = ax.imshow(exemplars, cmap=SEQUENTIAL, vmin=0, vmax=1, aspect="auto",
                   interpolation="nearest")
    # feature block boundaries and centered block titles
    start = 0
    for meta, edges in zip(FEATURES, edges_list):
        n_bins = len(edges) - 1
        # narrow blocks (feature 4 has only 2 bins) get just "F4" so titles don't collide
        title = meta["short"] if n_bins > 2 else meta["short"].split()[0]
        ax.text(start + n_bins / 2 - 0.5, -1.0, title, ha="center", va="bottom", fontsize=9)
        if start > 0:
            ax.axvline(start - 0.5, color=SURFACE, lw=3)
        start += n_bins
    ax.set_yticks(range(n_clusters))
    ax.set_yticklabels([f"C{k + 1} (n={cluster_sizes[k]})" for k in range(n_clusters)], fontsize=7)
    ax.set_xticks(range(exemplars.shape[1]))
    ax.set_xticklabels([str(i + 1) for i in range(exemplars.shape[1])], fontsize=7)
    ax.set_xlabel("model bin (1-30)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.6, label="fraction of window in bin")
    ax.set_title("Cluster exemplars", loc="left", pad=22)
    save(fig, out_path)


def plot_session_mix(profiles, sessions, colors, out_path):
    """Fig 7: for every cluster, the share of its windows from each session.

    With two sessions of nearly equal length, a cluster shared by both sits
    near 50/50. A cluster that is ~100% one session is a behavior (or sensor
    condition) found in only that arena.
    """
    n = len(profiles)
    fig, ax = plt.subplots(figsize=(8, 0.26 * n + 1.8))
    y = np.arange(n)
    left = np.zeros(n)
    for name in sessions:
        share = profiles[f"pct_{name}"].to_numpy()
        ax.barh(y, share, left=left, color=colors[name], edgecolor=SURFACE,
                linewidth=1.5, label=name)
        left += share
    ax.set_yticks(y)
    ax.set_yticklabels([f"C{c} (n={s})" for c, s in zip(profiles["cluster"], profiles["n_windows"])],
                       fontsize=7)
    ax.invert_yaxis()                     # cluster 1 at the top
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of the cluster's windows")
    ax.axvline(50, color=INK_2, lw=0.8, ls=":")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=len(sessions), title="session")
    ax.set_title("Which session each cluster comes from", loc="left", pad=28)
    save(fig, out_path)


# ===========================================================================
# 4. MAIN ANALYSIS
# ===========================================================================
def main():
    # ---- command-line options -------------------------------------------
    parser = argparse.ArgumentParser(description="Issue #41: analyze each AccelCluster feature.")
    parser.add_argument("--mat", type=Path, default=DEFAULT_MAT,
                        help="path to session_1_out.mat")
    parser.add_argument("--details", type=Path, default=None,
                        help="path to Cluster_detail_results.csv "
                             "(default: same folder as --mat)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help="folder to write figures, CSVs and summary.md into")
    args = parser.parse_args()
    details_csv = args.details or args.mat.parent / "Cluster_detail_results.csv"
    args.out.mkdir(parents=True, exist_ok=True)

    # ---- load -------------------------------------------------------------
    print(f"Loading {args.mat} (read only) ...")
    data = load_session_out(args.mat)
    W = data["window_size"]                          # samples per window (60)
    n_windows = data["window_matrix"].shape[0]       # number of 0.3 s windows
    n_used = n_windows * W                           # samples covered by windows

    # The model only uses samples that fit in a whole window; any leftover
    # samples at the very end are dropped, so we drop them too.
    features = [f[:n_used] for f in data["features"]]
    dropped = len(data["features"][0]) - n_used

    # Model bin edges for each feature, in the same units as the feature values
    edges_list = [model_bin_edges(t, lg) for t, lg in zip(data["thresholds"], data["log_flag"])]

    # ---- sessions ---------------------------------------------------------
    # Session of every window, then of every sample (each window = W samples)
    window_session = load_window_sessions(details_csv, n_windows)
    sample_session = np.repeat(window_session, W)
    sessions = list(pd.unique(window_session))       # in recording order
    colors = {name: SESSION_COLORS[i % len(SESSION_COLORS)] for i, name in enumerate(sessions)}
    # Groups to summarize: the whole recording plus each session on its own
    groups = {"all": np.ones(n_used, bool)}
    if len(sessions) > 1:
        groups.update({name: sample_session == name for name in sessions})
    session_groups = {name: sample_session == name for name in sessions}
    print(f"{n_windows} windows x {W} samples; sessions: "
          + ", ".join(f"{s} ({(window_session == s).sum()} windows)" for s in sessions))

    # ---- (a) summary statistics ------------------------------------------
    stats_rows = []
    for meta, values in zip(FEATURES, features):
        for group, mask in groups.items():
            row = {"feature": meta["short"], "signal": meta["signal"], "unit": meta["unit"],
                   "session": group, **summary_stats(values[mask])}
            # Share of samples in the open-ended outer bins (below the lowest /
            # above the highest finite edge). A large share means the edges
            # don't cover the data's range well. Not meaningful for a 2-bin
            # feature (both of its bins are "outer"), so it is left blank there.
            idx = bin_index(values[mask], edges_list[FEATURES.index(meta)])
            n_bins = len(edges_list[FEATURES.index(meta)]) - 1
            row["pct_in_outer_bins"] = (100.0 * np.isin(idx, [0, n_bins - 1]).mean()
                                        if n_bins > 2 else np.nan)
            stats_rows.append(row)
    stats = pd.DataFrame(stats_rows)

    # Gyro saturation: samples at the sensor's +/-1000 deg/s limit. Real head
    # turns faster than that get clipped to the limit value.
    gyro = features[2]
    saturated = np.abs(gyro) >= 0.999 * GYRO_RANGE_DPS
    stats["pct_gyro_saturated"] = np.nan
    for group, mask in groups.items():
        stats.loc[(stats["feature"] == FEATURES[2]["short"]) & (stats["session"] == group),
                  "pct_gyro_saturated"] = 100.0 * saturated[mask].mean()
    stats.to_csv(args.out / "feature_summary_stats.csv", index=False)

    # ---- (b) bin occupancy -----------------------------------------------
    occ_rows = []
    for f_i, (meta, values, edges) in enumerate(zip(FEATURES, features, edges_list)):
        labels = bin_labels(edges, meta["bin_names"])
        for group, mask in groups.items():
            pct = bin_occupancy_pct(values[mask], edges)
            for b, (label, p) in enumerate(zip(labels, pct)):
                flag = "near-empty" if p < NEAR_EMPTY_PCT else "dominant" if p > DOMINANT_PCT else ""
                occ_rows.append({"feature": meta["short"], "session": group, "bin": b + 1,
                                 "bin_label": label, "pct_samples": p, "flag": flag})
    occupancy = pd.DataFrame(occ_rows)
    occupancy.to_csv(args.out / "bin_occupancy.csv", index=False)

    # Sanity check: averaging the model's own window histograms (Matrix.win)
    # must give the same occupancy as counting samples ourselves. If this
    # difference is ~0, our binning exactly reproduces the MATLAB pipeline.
    model_occ = 100.0 * data["window_matrix"].mean(axis=0)
    ours = np.concatenate([bin_occupancy_pct(v, e) for v, e in zip(features, edges_list)])
    max_diff = float(np.abs(model_occ - ours).max())
    print(f"Check vs Matrix.win: max difference = {max_diff:.2e} percentage points")

    # ---- (c) correlations between features ------------------------------
    finite_rows = np.all([np.isfinite(v) for v in features], axis=0)
    corr_by_group, corr_rows = {}, []
    for group, mask in groups.items():
        frame = pd.DataFrame({m["short"]: v[mask & finite_rows] for m, v in zip(FEATURES, features)})
        pearson = frame.corr(method="pearson")
        spearman = frame.corr(method="spearman")    # rank-based, robust to outliers
        corr_by_group[group] = pearson.to_numpy()
        for a in range(len(FEATURES)):
            for b in range(a + 1, len(FEATURES)):
                corr_rows.append({"session": group, "feature_a": FEATURES[a]["short"],
                                  "feature_b": FEATURES[b]["short"],
                                  "pearson_r": pearson.iat[a, b], "spearman_rho": spearman.iat[a, b]})
    correlations = pd.DataFrame(corr_rows)
    correlations.to_csv(args.out / "feature_correlations.csv", index=False)

    # ---- (d) mobility threshold sweep -------------------------------------
    movement = features[3]
    model_cutoff = float(edges_list[3][1])          # -3 in log units
    cutoffs = np.round(np.arange(-7.0, 0.01, 0.1), 2)
    sweep_rows = []
    for group, mask in session_groups.items():
        v = movement[mask]
        for c in cutoffs:
            sweep_rows.append({"session": group, "log_cutoff": c,
                               "cutoff_g": np.exp(c), "pct_immobile": 100.0 * (v < c).mean()})
    sweep = pd.DataFrame(sweep_rows)
    sweep.to_csv(args.out / "mobility_threshold_sweep.csv", index=False)
    immobile_pct = {g: 100.0 * (movement[m] < model_cutoff).mean() for g, m in groups.items()}

    # ---- (e) cluster profiles -------------------------------------------
    win_means = np.column_stack([window_means(v, W) for v in features])
    clusters = data["cluster_idx"]
    n_clusters = data["exemplars"].shape[0]
    prof_rows = []
    for k in range(1, n_clusters + 1):
        in_k = clusters == k
        row = {"cluster": k, "n_windows": int(in_k.sum()),
               "pct_of_all_windows": 100.0 * in_k.mean(),
               "exemplar_window": int(data["exemplar_windows"][k - 1])}
        for name in sessions:                      # session make-up of the cluster
            row[f"n_{name}"] = int((in_k & (window_session == name)).sum())
            row[f"pct_{name}"] = 100.0 * row[f"n_{name}"] / max(row["n_windows"], 1)
        for f_i, meta in enumerate(FEATURES):      # average feature value in the cluster
            row[f"mean_{meta['short']}"] = np.nanmean(win_means[in_k, f_i])
        prof_rows.append(row)
    profiles = pd.DataFrame(prof_rows)
    profiles.to_csv(args.out / "cluster_profiles.csv", index=False)

    # ---- figures ----------------------------------------------------------
    print("Drawing figures ...")
    plot_histograms(features, edges_list, session_groups, colors, args.out / "fig1_feature_histograms.png")
    plot_bin_occupancy(occupancy[occupancy["session"].isin(sessions)], colors,
                       args.out / "fig2_bin_occupancy.png")
    plot_correlations(corr_by_group, args.out / "fig3_feature_correlations.png")
    plot_timeseries(win_means, window_session, W, colors, args.out / "fig4_feature_timeseries.png")
    plot_mobility_sweep(sweep, model_cutoff, colors, args.out / "fig5_mobility_threshold.png")
    plot_exemplars(data["exemplars"], edges_list, profiles["n_windows"].tolist(),
                   args.out / "fig6_cluster_exemplars.png")
    plot_session_mix(profiles, sessions, colors, args.out / "fig7_cluster_session_mix.png")

    # ---- written report ---------------------------------------------------
    write_report(args, data, sessions, window_session, dropped, max_diff, stats, occupancy,
                 correlations, immobile_pct, model_cutoff, profiles, edges_list)
    print(f"Done. Results in {args.out}")


# ===========================================================================
# 5. WRITTEN REPORT (summary.md)
# ===========================================================================
def write_report(args, data, sessions, window_session, dropped, max_diff, stats, occupancy,
                 correlations, immobile_pct, model_cutoff, profiles, edges_list):
    """Write summary.md: the key numbers in plain language, ready for the issue."""
    W = data["window_size"]
    lines = [
        "# Issue #41 - Feature analysis",
        "",
        f"Source: `{args.mat}` (read only)",
        "",
        "## Dataset",
        f"- {len(window_session):,} windows of {W} samples "
        f"({W / SAMPLE_RATE_HZ:.2f} s each at {SAMPLE_RATE_HZ} Hz); "
        f"{dropped} leftover samples not in any window",
        *[f"- `{s}`: {(window_session == s).sum():,} windows "
          f"({(window_session == s).sum() * W / SAMPLE_RATE_HZ / 60:.1f} min)" for s in sessions],
        f"- Model: {data['exemplars'].shape[0]} clusters, AP preference = {data['preference']:.4f}",
        f"- Check: our binning vs the model's own `Matrix.win` differs by at most "
        f"{max_diff:.1e} percentage points (≈0 means identical)",
        "",
        "## Features and bin edges used by the model",
    ]
    feat_table = pd.DataFrame([{
        "feature": m["short"], "signal": m["signal"], "unit": m["unit"],
        "bins": len(e) - 1,
        "finite edges": ", ".join(f"{x:.3g}" for x in e[np.isfinite(e)]),
    } for m, e in zip(FEATURES, edges_list)])
    lines += [markdown_table(feat_table), ""]

    # summary statistics table (one row per feature x session)
    cols = ["feature", "session", "mean", "std", "median", "p5", "p95", "min", "max",
            "skew", "pct_in_outer_bins"]
    lines += ["## Summary statistics", markdown_table(stats[cols]), ""]

    # data-quality notes
    gyro_sat = stats.loc[stats["feature"] == FEATURES[2]["short"], ["session", "pct_gyro_saturated"]]
    non_finite = stats.loc[stats["session"] == "all", ["feature", "n_non_finite"]]
    lines += ["## Data quality",
              "- Gyro samples at the ±1000 deg/s sensor limit: "
              + "; ".join(f"{r.session} {r.pct_gyro_saturated:.4f}%" for r in gyro_sat.itertuples()),
              "- Non-finite values (excluded from statistics; still binned like MATLAB does): "
              + "; ".join(f"{r.feature} {r.n_non_finite}" for r in non_finite.itertuples()),
              ""]

    # flagged bins
    flagged = occupancy[(occupancy["flag"] != "") & (occupancy["session"].isin(sessions))]
    lines += ["## Flagged bins",
              f"Near-empty = under {NEAR_EMPTY_PCT:g}% of samples; dominant = over {DOMINANT_PCT:g}%.",
              ""]
    if len(flagged):
        lines += [markdown_table(flagged[["feature", "session", "bin", "bin_label",
                                          "pct_samples", "flag"]], "{:.2f}"), ""]
    else:
        lines += ["No bins flagged.", ""]

    # mobility
    lines += ["## Mobile vs immobile",
              f"Cutoff: log(totAccelBA) < {model_cutoff:g} ({np.exp(model_cutoff):.3f} g) = immobile.",
              *[f"- {g}: {p:.1f}% immobile" for g, p in immobile_pct.items()],
              "See fig5 for how this changes if the cutoff moves.", ""]

    # correlations
    lines += ["## Feature correlations",
              markdown_table(correlations, "{:.2f}"), ""]

    # clusters that come almost entirely from one session
    if len(sessions) > 1:
        one_sided = []
        for r in profiles.itertuples():
            for s in sessions:
                if getattr(r, f"pct_{s}") >= 90:
                    one_sided.append(f"C{r.cluster} ({r.n_windows} windows, "
                                     f"{getattr(r, f'pct_{s}'):.0f}% {s})")
        lines += ["## Clusters found mostly in one session (≥ 90%)",
                  ("- " + "\n- ".join(one_sided)) if one_sided else "None.", ""]

    lines += ["## Figures",
              "- fig1_feature_histograms.png - distributions + model bin edges",
              "- fig2_bin_occupancy.png - % of samples per model bin",
              "- fig3_feature_correlations.png - correlation heatmaps",
              "- fig4_feature_timeseries.png - features over time",
              "- fig5_mobility_threshold.png - immobile % vs cutoff",
              "- fig6_cluster_exemplars.png - exemplar fingerprints",
              "- fig7_cluster_session_mix.png - session make-up of each cluster", ""]

    (args.out / "summary.md").write_text("\n".join(lines), encoding="utf-8")


# Run main() only when the file is executed directly (not when imported).
if __name__ == "__main__":
    main()
