# AccelCluster Python pipeline — SPEC

Status: **DRAFT, pending approval** (2026-11-02). Branch `python-pipeline`.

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
