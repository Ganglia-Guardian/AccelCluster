# Deviations from the MATLAB pipeline

Every intentional difference between the Python pipeline and the original MATLAB/`stitched.py` behaviour.
Each entry: what MATLAB did, what we do, why, evidence, status. Status values: PROPOSED → MEASURED → ADOPTED / REJECTED.

---

## DEV-001 — Decode Harp `.bin` directly instead of LabVIEW CSVs
- **MATLAB:** reads `Harp-Motion*.csv` produced by the Windows LabVIEW tool harp-tech/csv_converter.
- **Python:** parses the `.bin` Harp messages (checksum-verified) directly.
- **Why:** 5 of 7 parts of mouse 021125_20 have no CSV; the converter is LabVIEW-only (not scriptable on Linux).
- **Evidence:** register-34 count for `1h45mins` from `.bin` = 1,265,276 = row count in the LabVIEW CSV;
  0 checksum errors across all 7 files. V1 (`scripts/validate_decoder.py`) on both parts with LabVIEW CSVs
  (`open_arena_053025/1h45mins`, `/2hr 15mins`): every register's message count and every value identical
  (3.2 M messages); timestamps identical after rounding ours to 0.1 ms — LabVIEW's CSV rounds to 0.1 ms, Harp
  stores 32 µs resolution, so the `.bin` path is strictly more precise. Decode time ≈ 0.5 s per file (Mac M-series).
- **Status:** ADOPTED

## DEV-002 — EMD computed as vectorised L1 on cumulative histograms
- **MATLAB:** `emd.c` MEX called in an O(N²) double loop.
- **Python:** identical formula, written as a weighted L1 distance on per-feature cumulative sums.
- **Why:** same numbers, far faster, and it allows exact nearest-exemplar search.
- **Evidence:** 1-D Wasserstein-1 = ∫|F−G| (SciPy `wasserstein_distance` docs; arXiv:2106.02051).
  Reading `emd.c` shows it computes Σ|cumsum(r−s)|/(bins−1) per feature, averaged. `tests/test_features.py` checks
  it against a literal transcription of emd.c (≤1e-12). V2: Python similarity on Octave's histograms equals
  Octave+MEX `Dsim` to 1.1e-16.
- **Status:** ADOPTED (not a statistical change)

## DEV-003 — Sampled affinity propagation + nearest-exemplar assignment (CLARA-style)
- **MATLAB:** AP on the full N×N similarity matrix (N = all windows).
- **Python:** exact AP on stratified subsamples, assign all windows to the nearest exemplar, keep the
  lowest-cost library (see SPEC.md › Clustering).
- **Why:** memory is N². Mouse 021125_20 has 227,606 windows → 414 GB per float64 N×N matrix (arithmetic from
  the measured count, not benchmarked); AP keeps about 3 such matrices. This doesn't fit on any machine, and cohorts make it worse.
- **Evidence (literature):** CLARA (Kaufman & Rousseeuw 1990, *Finding Groups in Data* ch. 3): sample →
  medoids → assign all → pick lowest total dissimilarity. Landmark AP (Xia et al. 2008, J. Zhejiang Univ. Sci. A;
  arXiv:0910.1650): AP on random landmarks, assign remaining points to nearest exemplar; notes uniform sampling can
  miss small clusters → we stratify by recording. Field precedent: B-SOiD (Hsu & Yttri 2021, Nat. Commun.)
  fits clusters then assigns all frames with a classifier, >90% agreement on held-out frames.
  Stability as a diagnostic only: von Luxburg 2010 (arXiv:1007.1075); Ben-David et al. 2006 warn it is
  not a reliable K selector.
- **Evidence (our data, mini5, 6,961 windows, commit 0606121+, `ac-bench --grid mini/mini2`):**
  - Seed ceiling: exact AP vs exact AP with other noise seeds, ARI 0.993–0.995 (K = 24 each).
  - Preference = sample min (MATLAB rule on the sample): K = 6 / 9 / 14 / 16 for n = 500 / 1k / 2k / 4k;
    ARI vs exact 0.23 / 0.31 / 0.51 / 0.57.
  - Preference = sample min × n/N (objective-preserving scaling): K = 28 / 26 / 26 / 24; ARI vs exact
    0.45 / 0.39 / 0.50 / 0.60; agreement between the 5 draws (median ARI) 0.35 / 0.36 / 0.45 / 0.57.
  - Conclusion: scaling fixes K, but sampled partitions are far from the exact one and from each other.
    Silhouette (emd) ≈ 0.19 → weak cluster boundaries; the partition depends on which windows can be exemplars.
- **Status:** MEASURED — **REJECTED as-is** (fails the "ARI vs exact ≈ seed ceiling" bar). Next candidate:
  sparse AP on a k-nearest-neighbour similarity graph (Frey & Dueck 2007 sparse formulation). It keeps every window
  as an exemplar candidate with memory O(N·k); to be benchmarked the same way.
- **Evidence (dev30, 41,762 windows, 2026-11-02, `ac-bench --grid dev`):** with the scaled preference, K grows with
  N: 26 on mini5 → 71 on dev30 (n = 2000) and 69 (n = 5000). The number of clusters therefore isn't a property of
  the behaviour; it depends on how much data is pooled, which is a problem for comparing cohorts of different sizes.
  Seed 0 vs 1 ARI = 0.35; draw stability 0.33–0.40. Session sensitivity is unaffected (0.43 / 0.42 / 0.43), so the
  partition is unstable, but the usage information it carries is stable.
- **Sparse kNN AP (2026-11-19, `ap_knn`, commit fef454e; BENCHMARKS "sparse kNN affinity propagation"):** MEASURED —
  **REJECTED.** K is set by the neighbour count (K·k/N ≈ 0.9–1.8), not the preference. Agreement with exact AP on
  mini5 is 0.04–0.41 for k ≤ 300 and reaches 0.90 only at k = N/7 (complete graph 0.91). A coarse vocabulary at
  MitoPark scale would need k ≥ 7,000–27,000 (90–370 GB, arithmetic), so the N² cost returns. At feasible k on dev30
  and full no fit converges in 1000 iterations. Split-half ARI on dev30 is 0.39–0.44 at K 50–115, against the HMM's
  0.50 at K 48–64. Two-level AP needs a second preference with no rule. AP stays the baseline only; the HMM route
  (SPEC candidate 2) stands.

## DEV-004 — Fix: arena / connection arguments swapped
- **MATLAB:** `VPAPPAxes(…, arena, connect, …)` is called as `VPAPPAxes(…, connect, arena, …)` from
  `Pipeline4ZirongAxesShift.m:124`.
- **Python:** explicit `--arena` / `--connection` flags, used as named.
- **Why:** only 3D + wireless (2,2) and OF/SB + wired (1,1) give the intended features today.
- **Status:** PROPOSED (needs confirmation from the lab that the intended mapping is the documented one)

## DEV-005 — (retracted) camera timestamp unit
- **Claim was:** `CamProcessJT_Adjusted_new` wrongly divides µs timestamps by 1e9.
- **Measured:** `gh_timestamps` consecutive diffs average 3.333e7 at 30 fps → units are **ns**; dividing by 1e9 is correct.
  (`1hr_7min_2`: 120,606 rows, mean Δ = 33,331,700.)
- **Status:** REJECTED — no deviation.

## DEV-006 — High-pass and median filter: restore the original toolbox behaviour
- **MATLAB now (since 2026-03-28, commit e27a98e):** `processData.m` replaced `butter`+`filtfilt` and `medfilt1`
  with hand-written `butter_highpass_manual` (forward-only) and `myMedFilt1` (window shrinks at edges).
- **Python default:** `butter(1, 0.5/(fs/2), 'high')` + `filtfilt` (MATLAB edge padding, padlen 3), `medfilt1`
  zero-padding — i.e. `processData.m` as of commit 7be6f21 (2025-09-17). `--highpass legacy_manual
  --medfilt legacy_shrink` reproduces the current code exactly.
- **Why:** the manual filter has a sign error on the feedback coefficient (`- a1*y(n-1)` with `a1 = +(1-K)/(1+K)`;
  toolbox `butter` gives `a = [1, -0.9844]`). Its pole sits at z = -0.984 instead of +0.984, so it is a
  near-Nyquist amplifier, not a 0.5 Hz high-pass. `x_BA`/`totAccelBA` therefore measure amplified sensor noise,
  which corrupts feature 1 (`x_GA = x - x_BA`) and feature 4 (`log totAccelBA`).
- **Evidence (measured, Octave 8.4 + signal pkg, `reference/octave/highpass_gain.m`, steady-state sine gain):**

  | f (Hz) | manual (current) | filter(b,a) | filtfilt(b,a) (orig 2025) |
  |---|---|---|---|
  | 0.05 | 0.0008 | 0.0995 | 0.0099 |
  | 0.5 (cutoff) | 0.0079 | 0.7072 | 0.5002 |
  | 10 | 0.1584 | 0.9988 | 0.9984 |
  | 50 | 0.9998 | 1.0000 | 1.0191 |
  | 99 | **56.94** | 1.0000 | 1.0002 |

  Parity: Python with `legacy_*` options reproduces the current MATLAB features to ≤ 6e-14 and identical window
  histograms; with defaults it reproduces the 2025 toolbox version exactly (V2, `scripts/parity_octave.py`).
- **Impact on real data (mini5, 7 parts, `scripts/filter_impact.py`):** the raw acceleration has 0.04–1.1% of its power
  above 50 Hz. The buggy filter's x_BA has 98–99% of its power there (correct filter: 0.4–3%). Correlation between the
  two x_BA signals is 0.006–0.019, i.e. unrelated. RMS magnitudes are similar (0.11–0.31 g vs 0.13–0.18 g), so the output
  looks plausible at a glance. Feature 1 correlates only 0.47–0.92 with the correct version. 99–100% of window
  histograms change (feature 1 bins: 89–100%; feature 4 bins: 25–70%). Exact AP: same K (24), but ARI 0.394 between
  variants vs a 0.993–0.995 seed ceiling.
- **Impact:** any lab results computed with the current repo code since 2026-03-28 used corrupted features 1 and 4.
  The lab should be told.
- **Status:** ADOPTED (default = original toolbox behaviour)

## DEV-007 — Affinity propagation sees the full similarity matrix (not only the lower triangle)
- **MATLAB:** `runDistanceSim(..., degen=100)` adds 1e4 to the upper triangle *including the diagonal*, then drops
  every entry > 100 before `apclusterSparse`. Only pairs (i, j) with j < i survive, so point i can only choose an
  exemplar with a smaller index. The comment ("removes upper triangle which is redundant") assumes symmetry, but AP's
  responsibility/availability messages are directed: r(i,k) and r(k,i) are different quantities.
- **Python default:** full symmetric similarity (standard Frey & Dueck 2007 AP). `matlab_lower_triangle=True`
  reproduces MATLAB (ARI 1.0 vs Octave on identical input).
- **Why:** the lower-triangle restriction makes results depend on window order (time) and biases exemplars
  toward early windows.
- **Evidence (mini5):** lower-triangle vs full: ARI 0.390 (seed ceiling 0.995), K 26 vs 24, silhouette 0.156 vs
  0.187; bout ratio (1.38) and centroid-speed η² (0.011) unchanged. Runtime 161 s vs 101 s.
- **Status:** ADOPTED (default full matrix; `matlab_lower_triangle=True` kept for parity)

## DEV-008 — Per-part processing on the real Harp clock
- **MATLAB/stitched.py:** concatenates all folders. Later folders get synthetic timestamps
  (`continue_timestamps`: start + i·median Δ over *all registers' rows*). Filters run across folder boundaries.
  The "multiple of 60" truncation counts rows of all registers, not motion samples, so windows can straddle folders.
- **Python:** each part is cleaned, filtered and windowed on its own, with real Harp timestamps. Windows never cross
  parts, and the trailing < 60 samples of each part are dropped.
- **Why:** the comment on the truncation states the intent ("each cluster never overlaps between two different runs").
  Real timestamps make frame mapping exact.
- **Evidence:** from reading the code (`stitched.py` `process_harp_motion_files`, `continue_timestamps`). Within
  one part, Python and stitched.py cleaning are identical (V2: same samples, same values, Δt = 0).
- **Status:** ADOPTED

## E0 — duplicate windows (measurement, no deviation)
- mini5: 6,961 windows, 6,951 unique histogram vectors; 18 windows (0.3%) share a vector, max multiplicity 3.
  Deduplication would not reduce cost. The < 1.0 ARI between Python and Octave AP on identical similarity matrices
  (0.977–1.0) is AP's noise-seed sensitivity, not ties.
