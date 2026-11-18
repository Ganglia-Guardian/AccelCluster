"""Figures and numbers for the processData.m high-pass sign fix (DEVIATIONS DEV-006; branch fix/highpass-sign).

    uv run --with matplotlib scripts/highpass_bug_figures.py --full ../ac-out/full --mini5 ../ac-out/mini5 --out <dir>

Three versions of the MATLAB preprocessing, reproduced by the Python port (parity: DEV-006 and
tests/test_features.py):
  current  = processData.m since 2026-03-28: hand-written high-pass with the sign error, shrinking-edge median
  patched  = the same code with the sign fixed (the pull request)
  original = processData.m before 2026-03-28: butter + filtfilt, medfilt1
Data: mouse 021125_20 (7 recording parts, ~19 h) and its 5-min-per-part mini set (mini5, 6,961 windows) for the
exact affinity propagation runs. Writes fig1-fig5 (PNG) and numbers.json; ``--replot`` redraws from numbers.json
(recomputing only the one recording part shown in figures 2 and 3).
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import signal  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

from accelcluster import features as F  # noqa: E402
from accelcluster import harp, metrics  # noqa: E402
from accelcluster.cluster import ap_exact  # noqa: E402
from accelcluster.dataset import arena_of  # noqa: E402
from accelcluster.distance import cdf_transform, similarity  # noqa: E402

# reference categorical palette, first three slots (validated all-pairs, light mode); fixed entity -> colour
COL = {"current": "#eb6834", "patched": "#2a78d6", "original": "#1baf7a"}
LABEL = {"current": "current code (sign error)", "patched": "patched (this PR)",
         "original": "original 2025 code (butter + filtfilt)"}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
VARIANTS = {"current": F.ProcessingOptions(highpass="legacy_manual", medfilt="legacy_shrink"),
            "patched": F.ProcessingOptions(highpass="manual", medfilt="legacy_shrink"),
            "original": F.ProcessingOptions(highpass="filtfilt", medfilt="zeropad")}
ARENA_NAME = {"3d_low": "3D arena, low", "3d_mid": "3D arena, mid", "3d_high": "3D arena, high", "open": "open arena",
              "restricted": "restricted arena"}
EXAMPLE_PART = "3D_arenaL"


def style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "font.size": 10,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
        "axes.spines.right": False, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "legend.frameon": False, "lines.linewidth": 1.6, "axes.axisbelow": True})


def title(fig, main: str, sub: str) -> None:
    sub = textwrap.fill(" ".join(sub.split()), int(fig.get_figwidth() * 12.5))  # ~characters per line at 10 pt
    fig.text(0.01, 0.985, main, ha="left", va="top", fontsize=13, fontweight="bold", color=INK)
    fig.text(0.01, 0.93, sub, ha="left", va="top", fontsize=10, color=INK2)


def coeffs(mode: str) -> tuple[np.ndarray, np.ndarray]:
    k = np.tan(np.pi * 0.5 / F.FS)
    c = (1 - k) / (1 + k)
    b = np.array([1.0, -1.0]) / (1 + k)
    return (b, np.array([1.0, c])) if mode == "current" else (b, np.array([1.0, -c]))


def part_signals(decoded: Path) -> dict:
    """Per variant: median-filtered x, x_BA, x_GA (g), the 4 legacy features and the window histograms."""
    m = pd.read_parquet(decoded / "motion.parquet")
    cm = F.clean_motion(m["t"].to_numpy(), m[list(harp.MOTION_COLUMNS)].to_numpy(np.int64))
    acc_x = cm.raw[:, 0] * (4.0 / 32768.0)
    out = {"t": cm.t, "window_start": cm.window_start}
    for name, opt in VARIANTS.items():
        x = F._medfilt(acc_x, opt.medfilt)
        x_ba = F._highpass(x, opt.highpass)
        feats = F.features(cm.raw, opt)
        out[name] = {"x": x, "x_ba": x_ba, "x_ga": x - x_ba, "feats": feats,
                     "hist": F.window_histograms(feats, cm.window_start)}
    return out


def fig1_response(out: Path) -> float:
    f = np.logspace(-2, np.log10(99.9), 600)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    fig.subplots_adjust(top=0.79, bottom=0.12, left=0.1, right=0.97)
    for name in ("original", "patched", "current"):
        if name == "original":
            b, a = signal.butter(1, 0.5 / (F.FS / 2), "high")
            h = np.abs(signal.freqz(b, a, worN=f, fs=F.FS)[1]) ** 2  # filtfilt applies the filter twice
        else:
            h = np.abs(signal.freqz(*coeffs(name), worN=f, fs=F.FS)[1])
        ax.plot(f, h, color=COL[name], label=LABEL[name], lw=2.0 if name != "original" else 1.6,
                ls="-" if name != "original" else (0, (4, 2)))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.axvline(0.5, color=INK2, lw=0.9, ls=(0, (2, 2)))
    ax.text(0.53, 2e-4, "0.5 Hz cutoff", color=INK2, fontsize=9)
    ax.axhline(1, color=INK2, lw=0.8)
    g99 = float(np.abs(signal.freqz(*coeffs("current"), worN=[99.0], fs=F.FS)[1][0]))
    ax.annotate(f"{g99:.0f}× amplification\nnear 100 Hz", xy=(99, g99), xytext=(12, 25), color=INK, fontsize=9,
                arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8})
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("gain (output / input amplitude)")
    ax.set_ylim(1e-4, 400)
    ax.legend(loc="lower right")
    title(fig, "What the high-pass filter does",
          "Gain of each version of the processData.m filter. A 0.5 Hz high-pass should remove slow signals "
          "(posture, gravity) and pass everything above 0.5 Hz unchanged (gain 1). The current code instead "
          "suppresses most body movement and amplifies sensor noise close to 100 Hz.")
    fig.savefig(out / "fig1_filter_response.png", dpi=150)
    plt.close(fig)
    return g99


def fig2_trace(sig: dict, part: str, out: Path) -> None:
    pat = np.abs(sig["patched"]["x_ba"])
    smooth = np.convolve(pat, np.ones(1000) / 1000, mode="same")
    i0 = int(np.argmin(np.abs(smooth - np.quantile(smooth, 0.9))))
    sl = slice(max(i0 - 500, 0), max(i0 - 500, 0) + 1000)  # 5 s at 200 Hz
    t = sig["t"][sl] - sig["t"][sl][0]
    fig, axes = plt.subplots(3, 1, figsize=(8, 7.0), sharex=True)
    fig.subplots_adjust(top=0.755, bottom=0.08, left=0.11, right=0.97, hspace=0.45)
    axes[0].plot(t, sig["patched"]["x"][sl], color=INK2, lw=1.2)
    axes[0].set_title("accelerometer, one axis (after the median filter)")
    for name in ("patched", "current"):
        axes[1].plot(t, sig[name]["x_ba"][sl], color=COL[name], label=LABEL[name], lw=1.4)
        axes[2].plot(t, sig[name]["x_ga"][sl], color=COL[name], label=LABEL[name], lw=1.4)
    axes[1].set_title("body acceleration (high-pass output): movement")
    axes[2].set_title("gravity / posture (signal minus high-pass output)")
    for ax in axes:
        ax.set_ylabel("g")
    axes[2].set_xlabel("time (s)")
    fig.legend(*axes[1].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.1, 0.85), ncols=2)
    title(fig, "The same 5 seconds of movement, before and after the fix",
          f"Mouse 021125_20, {part}. With the sign error the 'body acceleration' is high-frequency noise and the "
          "posture estimate inherits that noise; with the fix they separate movement from posture as intended.")
    fig.savefig(out / "fig2_example_trace.png", dpi=150)
    plt.close(fig)


def fig3_spectrum(sig: dict, part: str, out: Path) -> dict:
    fig, ax = plt.subplots(figsize=(8, 4.6))
    fig.subplots_adjust(top=0.79, bottom=0.12, left=0.1, right=0.97)
    share = {}
    for name in ("patched", "current"):
        f, p = signal.welch(sig[name]["x_ba"], fs=F.FS, nperseg=4096)
        ax.plot(f, p, color=COL[name], label=LABEL[name], lw=1.8)
        share[name] = float(p[f > 50].sum() / p.sum())
    ax.set_yscale("log")
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("power (g² / Hz)")
    ax.axvspan(50, 100, color=GRID, alpha=0.5, lw=0)
    ax.text(52, ax.get_ylim()[1] * 0.3, f"above 50 Hz:\ncurrent {share['current']:.0%} of power\n"
            f"patched {share['patched']:.1%}", fontsize=9, color=INK, va="top")
    ax.legend(loc="lower left")
    title(fig, "Where the 'body acceleration' signal's power sits",
          f"Power spectrum of the high-pass output over a whole recording part ({part}). Mouse behaviour lives "
          "below ~30 Hz; with the sign error almost all of the signal is near-Nyquist sensor noise.")
    fig.savefig(out / "fig3_spectrum.png", dpi=150)
    plt.close(fig)
    return share


def fig4_movement(rows: list[dict], out: Path) -> None:
    rows = sorted(rows, key=lambda r: r["patched"])
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    fig.subplots_adjust(top=0.73, bottom=0.11, left=0.31, right=0.97)
    y = np.arange(len(rows))
    for yi, r in zip(y, rows, strict=True):
        ax.plot([r["current"], r["patched"]], [yi, yi], color=GRID, lw=2, zorder=1)
    for name in ("current", "original", "patched"):
        ax.scatter([r[name] for r in rows], y, color=COL[name], s=60 if name != "original" else 36, zorder=3,
                   label=LABEL[name], edgecolors=SURFACE, linewidths=1.5, marker="o" if name != "original" else "D")
    ax.set_yticks(y, [r["label"] for r in rows])
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlim(-0.02, 0.75)
    ax.set_xlabel("rank correlation with video-tracked speed (Spearman ρ), per 0.3 s window")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.005, 0.835), ncols=3,
               fontsize=9)
    title(fig, "Does the movement feature track movement?",
          "Per recording part: how well the body-acceleration magnitude (clustering feature 4) agrees with the "
          "speed of the mouse in the video, which is measured independently of the IMU.")
    fig.savefig(out / "fig4_movement_vs_video.png", dpi=150)
    plt.close(fig)


def fig5_clustering(res: dict, out: Path) -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.4))
    fig.subplots_adjust(top=0.70, bottom=0.14, left=0.17, right=0.95, wspace=0.55)
    bars = [("patched vs patched,\nanother random seed", res["ari_patched_seeds"], COL["patched"]),
            ("current vs patched", res["ari_current_patched"], COL["current"])]
    a1.barh([b[0] for b in bars], [b[1] for b in bars], color=[b[2] for b in bars], height=0.55)
    for i, b in enumerate(bars):
        a1.text(b[1] + 0.02, i, f"{b[1]:.3f}" if b[1] > 0.99 else f"{b[1]:.2f}", va="center", color=INK)
    a1.set_xlim(0, 1.15)
    a1.set_xlabel("agreement of cluster labels (ARI)")
    a1.set_title("Which windows cluster together")
    e = [("current code", res["eta2_current"], COL["current"]), ("patched", res["eta2_patched"], COL["patched"])]
    a2.barh([n for n, _, _ in e], [v for _, v, _ in e], color=[c for _, _, c in e], height=0.55)
    for i, (_, v, _) in enumerate(e):
        a2.text(v + 0.004, i, f"{v:.3f}", va="center", color=INK)
    a2.set_xlim(0, max(v for _, v, _ in e) * 1.35)
    a2.set_xlabel("video speed variance explained (η²)")
    a2.set_title("Locomotion captured by the clusters")
    title(fig, "Effect on the clustering itself",
          f"Exact affinity propagation (the lab's method) on 6,961 windows of mouse 021125_20 (mini5); K = "
          f"{res['K_current']} with the current code, {res['K_patched']} patched. Two runs on fixed data agree "
          "almost perfectly; the current code puts windows into largely different clusters. Both clusterings carry "
          f"similar locomotion information (η² far above the shuffle null p99 of {res['eta2_null_p99_patched']:.3f}).")
    fig.savefig(out / "fig5_clustering.png", dpi=150)
    plt.close(fig)


def ap_labels(hist: np.ndarray, seed: int) -> np.ndarray:
    t = cdf_transform(hist, list(F.BIN_COUNTS))
    s = similarity(t, t)
    pref = float(s[~np.eye(len(s), dtype=bool)].min())
    exemplar_of, _, _ = ap_exact(s, preference=pref, random_state=seed)
    return np.unique(exemplar_of, return_inverse=True)[1] + 1


def part_label(p: dict) -> str:
    suffix = f" ({p['part_id'].split('__')[-1]})" if "__" in p["part_id"] else ""
    return ARENA_NAME.get(arena_of(p["recording"]), p["recording"]) + suffix


def compute(full: Path, mini5: Path) -> dict:
    nums: dict = {}
    windows = pd.read_parquet(full / "windows.parquet")
    dec = json.loads((full / "decode.manifest.json").read_text())
    rows, changed, f1_corr, moving = [], [], [], {n: [] for n in VARIANTS}
    for p in dec["parts"]:
        sig = part_signals(full / "decoded" / p["part_id"])
        speed = windows.loc[windows.part_id == p["part_id"], "centroid_speed"].to_numpy()
        row = {"label": part_label(p)}
        for name in VARIANTS:
            ba = np.exp(sig[name]["feats"][:, 3])
            per_window = ba[sig["window_start"][:, None] + np.arange(F.WIN)].mean(1)
            ok = np.isfinite(speed) & np.isfinite(per_window)
            row[name] = float(spearmanr(per_window[ok], speed[ok])[0])
            moving[name].append(float((sig[name]["hist"][:, 29] > 0.5).mean()))
        rows.append(row)
        changed.append(float(np.any(sig["current"]["hist"] != sig["patched"]["hist"], axis=1).mean()))
        f1_corr.append(float(np.corrcoef(sig["current"]["feats"][:, 0], sig["patched"]["feats"][:, 0])[0, 1]))
    nums["movement_vs_video_spearman"] = rows
    nums["share_windows_histogram_changed"] = changed
    nums["feature1_corr_current_vs_patched"] = f1_corr
    nums["share_windows_moving"] = moving
    dec5 = json.loads((mini5 / "decode.manifest.json").read_text())
    hists: dict = {n: [] for n in VARIANTS}
    for p in dec5["parts"]:
        sig = part_signals(mini5 / "decoded" / p["part_id"])
        for n in VARIANTS:
            hists[n].append(sig[n]["hist"])
    h = {n: np.vstack(v) for n, v in hists.items()}
    lab_cur, lab_pat, lab_pat1 = ap_labels(h["current"], 0), ap_labels(h["patched"], 0), ap_labels(h["patched"], 1)
    speed5 = pd.read_parquet(mini5 / "windows.parquet")["centroid_speed"].to_numpy()
    e_pat = metrics.eta_squared(speed5, lab_pat)
    nums["clustering_mini5"] = {
        "ari_current_patched": float(adjusted_rand_score(lab_cur, lab_pat)),
        "ari_patched_seeds": float(adjusted_rand_score(lab_pat, lab_pat1)),
        "K_current": int(lab_cur.max()), "K_patched": int(lab_pat.max()),
        "eta2_current": metrics.eta_squared(speed5, lab_cur)["eta2"], "eta2_patched": e_pat["eta2"],
        "eta2_null_p99_patched": e_pat["eta2_null_p99"], "mini5_windows": int(len(lab_cur))}
    return nums


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--full", type=Path, required=True)
    ap.add_argument("--mini5", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--replot", action="store_true", help="redraw from numbers.json instead of recomputing")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    style()
    nums = json.loads((a.out / "numbers.json").read_text()) if a.replot else compute(a.full, a.mini5)
    nums["gain_at_99Hz_current"] = fig1_response(a.out)
    dec = json.loads((a.full / "decode.manifest.json").read_text())
    p = next(p for p in dec["parts"] if EXAMPLE_PART in p["part_id"])
    sig = part_signals(a.full / "decoded" / p["part_id"])
    fig2_trace(sig, part_label(p), a.out)
    nums["share_power_above_50Hz"] = fig3_spectrum(sig, part_label(p), a.out)
    fig4_movement(nums["movement_vs_video_spearman"], a.out)
    fig5_clustering(nums["clustering_mini5"], a.out)
    (a.out / "numbers.json").write_text(json.dumps(nums, indent=1))
    print(json.dumps(nums["clustering_mini5"]))


if __name__ == "__main__":
    main()
