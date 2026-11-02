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
  Reading `emd.c` shows it computes Σ|cumsum(r−s)|/(bins−1) per feature, averaged. Numerical equality vs Octave+MEX: pending (V2).
- **Status:** PROPOSED (not a statistical change)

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
- **Evidence (our data):** E1 (exact vs sampled on a 13k-window part) — pending.
- **Status:** PROPOSED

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
