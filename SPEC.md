# AccelCluster Python pipeline — SPEC

Status: **ACTIVE** (approved 2026-11-02). Branch `mk-main`. Background: `docs/LITERATURE.md`.

## Goal

Replace the MATLAB pipeline (`Matlab code/streamlined.m` → `stitched.py` → `Pipeline4ZirongAxesShift.m` →
`frametovideoJan26th22.m`) with one Python package that takes the raw recording folders
(as in `lab-data/<mouse>/`) and produces cluster results. Visualizations come later, in the same package.

Non-goals for now: visualizations, keypoint-MoSeq, online/closed-loop code (`Utilities/Online`).

## Constraints

- Python, managed with `uv`; lint `ruff check`; types `uvx ty check`; tests with `pytest`.
- **No notebooks.** Ship a wheel. Each stage is its own console entry point taking explicit input/output
  paths, so it runs as an orchestrated "Python wheel task" and locally the same way.
- vega (12 cores, 30 GB RAM, GTX 1650 Ti) is for experiments. Bulk processing runs on lab machines, so
  nothing may depend on vega-sized RAM, and memory must not grow as N² in the number of windows.
- Every deviation from the MATLAB behaviour is recorded in `docs/DEVIATIONS.md` with the evidence behind it.
- Each stage is checked against the original MATLAB code run under GNU Octave on small slices (there is no
  MATLAB licence and no reference MATLAB output available).

## Input layout (measured on mouse 021125_20)

```
<mouse>/<recording>/                      # e.g. 021125_20_3D_arenaL_061025
<mouse>/<recording>/<part>/               # split recordings, e.g. 2hr_53min_1, 1hr_7min_2
    Harp-Motion<ISO-time>.bin             # Harp binary log (source of truth)
    Harp-Motion<ISO-time>.csv             # LabVIEW csv_converter output — only present in some folders
    gh_<ISO-time>.avi, gh_trackcrop_<ISO-time>.avi, gh_timestamps_<ISO-time>.csv (µs clock, frame#)
    bf_<n>_*.avi, bf_<n>_timestamps*.csv, camA.avi, camB.avi
    mouse_centroid<ISO-time>.csv          # h,m,s,ms,x,y
    Harp-Rawspeed_g*.csv, Harp-Averagespeed_g*.csv
```

Per part, measured on `1hr_7min_2`: register-37 pulses = `gh_timestamps` rows = `gh_trackcrop` frames =
`mouse_centroid` rows = 120,606, so **frame k ↔ pulse k ↔ centroid row k**. `gh_timestamps` col 1 is ns.

Harp messages: `[type][len][addr][port][payloadType][u32 s][u16 µs/32][payload][checksum]`.
Wear device registers (harp-tech/csv_converter `Wear.DeviceRegisters.csv`): 34 motion (10×int16:
acc xyz, gyro xyz, mag xyz, counter mod 128), 36/37 camera pulses, 35 DI/analog, 43 temperature,
44 TX retries, 45 battery, 55 RX quality. Mouse 021125_20: 7 parts, about 19 h at about 199 Hz,
227,606 windows of 60 samples, 0 checksum errors.

## Stages (each = one entry point, each writes Parquet/NPZ + a JSON manifest, each skips if outputs are current)

| # | Entry point | Does | Ported from |
|---|---|---|---|
| 1 | `ac-discover` | find recordings/parts, order by ISO time in file names | `stitched.py` folder logic, `process_edge_cases` |
| 2 | `ac-decode` | Harp `.bin` → Parquet per register | LabVIEW csv_converter |
| 3 | `ac-preprocess` | data-loss QC, scaling (±4 g, ±1000 dps), 7-pt median, 1st-order 0.5 Hz Butterworth HP, 4 features | `AccCounter`, `processData`, `findFeaturesWireless3DArena` (+ other arena/connection variants) |
| 4 | `ac-windows` | 60-sample windows → 30-bin histogram vectors (`hardHistNew` thresholds: 11/11/6/2 bins); windows never span parts | `runBuildMatrix` option 2 |
| 5 | `ac-cluster` | fit exemplar library + assign every window (see Clustering) | `runDistanceSim`, `apclusterSparse`, `runClusterLibrary` |
| 6 | `ac-results` | `cluster_detail_results.csv` (part, Harp time, video frame via register-37 pulses), library, cluster×cluster similarity, QC report | `runTimestampClusterPairing`, `Cluster2MotionJT2`, `FrameLossPulseTimeJT` |
| 7 | `ac-clips` (optional) | per-cluster videos | existing `clusterclips_src` |

`ac-run` chains all stages for local use.

## Clustering

Feature distance: MATLAB `emd.c` = per-feature Σ|CDF_r − CDF_s| / (bins − 1), averaged over the 4 features;
similarity = −d². That is the 1-D Wasserstein-1 distance (= L1 between CDFs), so it is computed exactly as
a weighted L1 distance on cumulative-sum vectors (vectorised, no N×N loop in Python).

Proposed scalable method (DEV-003, needs the E1 result before adoption): CLARA-style sampled affinity propagation.
1. Draw S subsamples of n windows, stratified by recording part.
2. Exact AP (port of `apclusterSparse`, preference = min similarity) on each subsample → candidate library.
3. Assign every window to its nearest exemplar (exact under the same metric; memory O(N·K)).
4. Keep the library with the lowest full-data cost Σ d(window, exemplar).
5. Report agreement between candidates (ARI) as a stability diagnostic, not as a way to choose K.

`--exact` mode runs the original full-N AP for validation on small inputs.

## Validation plan

- V1 decoder: byte-level comparison with the LabVIEW CSVs in `021125_20_open_arena_053025/{1h45mins,2hr 15mins}`.
- V2 per stage: Octave runs the original `.m` functions on 5-min slices → golden files → pytest tolerance tests.
- V3 smoke: end-to-end run under 1 minute on a 5-min slice before any full run.
- E0: measure the duplicate rate of the 30-bin window vectors.
- E1: on `1hr_7min_2` (13,346 windows, small enough for exact AP), compare exact AP with sampled AP at
  n ∈ {2k, 5k, 10k}: ARI against exact labels, K, full-data cost, runtime, peak RAM.

## Open questions

- Wired vs wireless and arena type per recording: CLI flags for now; source of truth TBD.
- Who consumes `cluster_detail_results.csv` downstream (column compatibility with the Visualizations repo).

## Method comparison protocol (approved 2026-11-02)

Goal: choose the segmentation approach for longitudinal disease-vs-control comparisons of behaviour space
on evidence, not by default. The current AP + emd method is the baseline entry.

**Interface** (`methods.py`): `fit(Dataset, seed)` learns one shared vocabulary from all parts;
`label(Dataset)` returns an int label per **video frame** (0 = unlabelled) and must work on data it wasn't
fitted on. Evaluation (`evaluate.py`) is method-agnostic on a 0.3 s frame grid.

**Factors:** features (IMU window histograms | raw IMU | wavelets | + video centroid speed/rotation) ×
method × granularity knob (AP preference, HMM states/stickiness, HDBSCAN min size).

**Criteria, in priority order:**
1. Sensitivity. With one mouse: session distinguishability (held-out halves, CLR usage, vs chunk-permutation
   null) and JS ratio between arenas vs within sessions. With ≥ 2 animals: arena/genotype/age classification
   with **leave-animal-out** CV. Arena discrimination stands in for disease sensitivity until cohort data exist
   (user-approved default; changeable).
2. Reproducibility: ARI across seeds / samples; later, across animals (fit on some, label others).
3. Human validity: blind review with decoys (`ac-review`), ≥ 2 raters, top 2–3 candidates only.
4. External: video centroid-speed η², bout durations, entropy rate vs null.
5. Cost: fit/label time and peak RSS vs data size; nothing with N² memory at full scale.

**Rules:** compare methods across their granularity sweep (metric vs K), never at one setting. Tune on
`mini5`; keep a held-out test set (another day, then another mouse) untouched until the final comparison.
Every adoption or rejection goes into `docs/DEVIATIONS.md` with its evidence.

**Candidate order:** 0 AP exact (baseline) → 1 scalable exemplar clustering (k-medoids / sparse-kNN AP) →
2 sticky HMM on window features → 3 AR-HMM on raw IMU (MoSeq-style) → 4 UMAP + HDBSCAN + classifier
(B-SOiD-style) → 5 add video features to the best → 6 deep sequence model (VAME-style) only if 2–5 plateau.

## Resolution selection (approved 2026-11-03)

Goal: choose the number of clusters and their grouping by criteria fixed in advance, not by hand and never by the
sensitivity outcome (which would be circular). Background: `docs/LITERATURE.md` §5. Evidence that it's needed:
sampled AP's K grows with N (26 → 71 → 230), and HMM K24 seed ARI falls from 0.84 (dev30) to 0.61 (full).

**A. Fine vocabulary: split-half stability (Lange et al. 2004).** Cut every part into consecutive 5-min blocks
and give alternating blocks to halves A and B (interleaved, so slow within-session drift is in both halves). Fit the
method on A and on B separately, label **all** windows with both models, and compute ARI on the 0.3 s grid.
Repeat with 3 seeds (the block phase alternates with the seed). Sweep K. Rule: **K\* = the largest K whose mean ARI is
within one standard error of the best K** (the finest vocabulary that is as reproducible as the most reproducible
one; Breiman's 1-SE rule). The full stability-vs-K curve is always reported, because local maxima mark other levels.

**B. Coarse levels: Markov stability on the K\* states (Delvenne 2010; Schaub 2012).** Two graphs over the states:
- kinematic: W_ij = Σ_t r_t(i) r_t(j), where r_t is the emission-only responsibility of window t (states that
  explain the same windows are kinematically close; no kernel width to choose);
- transition: symmetrised counts of state changes on the 0.3 s grid (self-transitions excluded).
For each graph: continuous-time Markov stability over a log-spaced Markov time sweep, optimised by Louvain with 20
random restarts per time. Robustness = variation of information (VI) between the optimal partition of the
pooled graph and those of 50 block-bootstrap graphs (30 s chunks resampled with replacement). On a few dozen nodes
Louvain is deterministic, so VI between restarts is 0 everywhere and can't discriminate (measured on mini5); the
bootstrap asks whether a grouping belongs to the data rather than to this sample. The scan is cut into plateaus of one
optimal partition. Robust level = a plateau spanning ≥ 2 consecutive Markov times whose lowest bootstrap VI is a local
minimum among plateaus, with ≥ 2 and < K\* groups. Report every robust level (there can be more than one).

**A+B. Level stability (amendment 2026-11-03, replaces bootstrap VI as the selection criterion).** On dev30 the
bootstrap VI was ~0 for most transition-graph plateaus (413 chunks), so it passed too many levels. Instead, every
half-model from A is grouped (Markov stability, no bootstrap; for each group count n the partition with the longest
plateau over Markov time), both halves' labels are mapped to their n-group partitions, and the ARI between halves is
the stability of level n, the same criterion as A. Rule: **n\* = the largest n whose mean ARI (pooled over K and
seeds) is within one SE of the best n**, among n seen in ≥ 3 half-pairs. Per graph. Markov time ranges: transition
10⁻²–10³, kinematic 10⁻²–10⁵ (the kinematic graph has heavy self-loops and merges late). `ac-level-stability`.

**Amendment 2026-11-05: degenerate levels.** A level with > 98% of the windows in one group (in either half) is
skipped: on the full-minus-dev30 hold-out the "best" kinematic level was one near-empty state vs the rest, with ARI ~1
by construction (LABNOTES 4e). `ac-level-stability --max-group 0.98` (default). A minimum-group-size rule (< 2%) was
tried first and rejected: rare states form small kinematic groups, so it removed 99% of kinematic levels on dev30.

**D. Fine-where-stable vocabulary (approved 2026-11-03; rule fixed 2026-11-05, before fitting).** For axis-specific
behaviours (vertical-decline hypothesis), the fine states that reproduce matter more than one global K. On the full
data, legacy features (LABNOTES 4e), run A at K ∈ {64, 80, 96}, 3 seeds. Clusterwise stability per state of half-model
A = best-match Jaccard with half-model B (Hennig 2007 thresholds). Rule:
1. K_v = the K with the most states at J ≥ 0.6 (mean over seeds); ties to the smaller K.
2. Vocabulary model = half-model A of the seed with the most J ≥ 0.6 states at K_v.
3. Keep states with J ≥ 0.6. Merge each other state into the kept state with the highest normalised kinematic
   affinity W_ij / √(W_ii W_jj) (W as in B).
4. Report per vocabulary state: usage, Jaccard, gravity-aligned vertical profile; and the vertical states (vertical
   share > 1/3) among them.
`scripts/vocabulary.py`.

**C. Saturation check.** Run A on nested subsamples (fractions of blocks) up to the full data. K\* levelling off as N
grows is the evidence that the vocabulary describes behaviour, not recording length.

Outputs: `ac-stability` (A, C), `ac-groups` (B, one run) and `ac-level-stability` (A+B) as wheel entry points; results logged in `docs/BENCHMARKS.md`.
