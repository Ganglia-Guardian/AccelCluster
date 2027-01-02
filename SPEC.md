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
| 3 | `ac-preprocess` | data quality per part: sample loss, periods with the board off the animal (`sensor_off.py`) | `AccCounter`; new |
| 4 | `ac-windows` | drops lossy and board-off windows; scaling (±4 g, ±1000 dps), 7-pt median, 1st-order 0.5 Hz Butterworth HP, 4 features (`processData`, `findFeaturesWireless3DArena` + variants), computed in one pass so no 200 Hz intermediates are stored; 60-sample windows → 30-bin histogram vectors (`hardHistNew` thresholds: 11/11/6/2 bins); windows never span parts | `runBuildMatrix` option 2 |
| 5 | `ac-cluster` | fit exemplar library + assign every window (see Clustering) | `runDistanceSim`, `apclusterSparse`, `runClusterLibrary` |
| 6 | `ac-results` | `cluster_detail_results.csv` (part, Harp time, video frame via register-37 pulses), library, cluster×cluster similarity, QC report | `runTimestampClusterPairing`, `Cluster2MotionJT2`, `FrameLossPulseTimeJT` |
| 7 | `ac-clips` (optional) | one video per cluster or group: random bouts spread over parts, from the tracking crops | new (`clusterclips_src` reads the MATLAB-era folders) |

`ac-kinematics` (after 4) writes model-free posture and movement per window; `vertical.py` reads it.

`ac-run` chains all stages for one animal or a cohort (`--cohort`), fits a model or applies a frozen one, and skips stages
whose inputs, settings and code are unchanged (`run.json`).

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

## MitoPark longitudinal protocol (approved 2026-11-18, before any fit on MitoPark data)

Goal: test whether MitoPark mice (DAT-Cre; Tfam loxP/loxP) progressively lose 3D, high-effort behaviour relative to
littermate controls (Tfam loxP/loxP), on the two MitoPark cohorts (cohort 1 `mitopark_042025`: 3 MitoPark, 2 control,
weeks 8–25; cohort 2 `lc_mitop_030926` + `021626`: 5 MitoPark, 3 control, weeks 6–25). Draft, QC findings and the
user's answers: work folder `reports/mitopark-analysis-plan-DRAFT.md`, `reports/mitopark-qc-2026-11-18/`.
Everything up to the frozen vocabulary and its readouts is genotype-blind.

1. **Sessions** (`scripts/mitopark_sets.py` → `sessions.csv`, every exclusion with its reason). Session = recording
   (its parts merged). Weekly sessions only; drug sessions (saline / L-DOPA, pre / post) are analysed later, separately.
   Excluded: > 10% of windows dropped for IMU data loss (cohort 2's 030926 animals in July 2026: dropped for now, see
   the QC README); no camera pulses; week or arena not resolved; board lateral axis not y (board rotated on the head);
   minutes 0–30 less than 90% covered by windows (short or interrupted first part); a later repeat of the same
   animal × week × arena (the earliest passing session is used).
2. **Time windows** (session drift, LABNOTES). Time in session = from the start of the session's first part.
   Primary: minutes 0–30. Secondary: minutes 30–60; whole session with 30-min time-in-session bins as a covariate.
3. **Two designs, both run and reported.**
   - **A, discovery → confirmation:** vocabulary, levels and readout definitions fixed on cohort 1; cohort 2 labelled
     by the frozen cohort-1 model and tested once.
   - **B, pooled:** vocabulary fitted on all 13 animals; tested on all animals with cohort as a stratum; checked by
     leaving one animal out.
   - A genotype effect is called **robust** only if it holds in A's confirmation (cohort 2) and in B.
4. **Vocabulary** (both designs, same rules as "Resolution selection"). Fitting set = equal time per animal × week ×
   arena: from every included session, one 5-min stretch of minutes 0–30, inside one part, ≥ 90% covered, placed at
   random on a 150 s grid (seed 20261118); its two 150 s blocks go to the two split halves (`--block-s 150`).
   `ac-stability` hmm_windows (κ 100, 2 inits, 500 iterations, scaling), K ∈ {16, 24, 32, 48, 64, 80, 96} × seeds
   0–2 → K\* (1-SE); `ac-level-stability` → kinematic and transition n\* (1-SE, ≥ 3 half-pairs, degenerate levels
   skipped); `scripts/vocabulary.py` (rule D on K ∈ {64, 80, 96}) → vocabulary model, states with J ≥ 0.6, vertical
   states (vertical share > 1/3). Group labels = the vocabulary model's own partition at n\* (nearest n it has; ties
   to the smaller). 2 inits instead of 4 (D used 4 on one mouse) to keep 13 animals within a night; restart
   log-likelihoods are recorded. The frozen model labels every window of every session (decoded per part).
   Animal-split level stability (A: 2-vs-3 animals; B: halves within cohort) is reported as a check, not a gate.
5. **Readouts** per animal × session × time window, over labelled windows: share of windows in vertical vocabulary
   states (primary); usage of each kinematic group (CLR, pseudocount 0.5 window); bouts per minute and median dwell per
   kinematic group; transition entropy rate of the vocabulary states; centroid distance per 30 min (cleaned track).
6. **Statistics.**
   - **Primary test:** 3D arena high tier, minutes 0–30, vertical share; genotype × week interaction, one-sided
     (MitoPark declines faster). Statistic: difference in mean per-animal slope of vertical share on week (OLS,
     animals with ≥ 5 included weeks), MitoPark − control. Inference: exact permutation of genotype labels across
     animals (A-confirmation: cohort 2, 56 relabellings; B: within cohort, 560; A-discovery: cohort 1, 10, reported as
     an estimate since p can't go below 0.1). With 5–13 animals a permutation test over animals is the honest
     inference; the linear mixed model `share ~ genotype × week + (1 + week | animal)` (B: + cohort; random intercept
     only if the slope variance is singular) is reported alongside as the model-based estimate.
   - **B leave-one-animal-out:** the primary statistic with each animal left out; the sign must hold in all 13.
   - **Secondary** (Benjamini–Hochberg q 0.05 over the whole family): the same test for every other readout in both
     arenas (the flat arena is cohort 1's open arena and cohort 2's large open field: cohort is a stratum in B); the
     primary readout in minutes 30–60 and in the whole session (per-animal slope from `share ~ week + time bin`); lab
     plan stages, genotype difference at **week 8 (early), 16 (mid), 24 (late)** (Galter et al. 2010 tested MitoPark
     mice at 8/16/24/32 weeks; spontaneous locomotion and rearing decline from ~10–14 weeks and are severe by 16–24;
     the nearest included week within ±1 when that week is excluded, ties to the earlier), exact permutation.
   - **Early warning:** for each week, leave-one-animal-out classification of genotype from that week's kinematic
     group usage (CLR; L2 logistic regression, C = 1), balanced accuracy vs 1,000 label permutations; the earliest week
     from which every later week beats the permutation p95. B on all animals; A on cohort 2 with the cohort-1 model.
   - **Sex:** unknown for cohort 1, so not in the model; once known, added as a covariate in a sensitivity analysis.
7. **Device QC** (Harp registers 43–55): per part TX retries, RX quality, battery and temperature are kept with the
   session table; they explain the July 2026 loss (QC README) and are not used for selection beyond rule 1.

**Amendment 1 (2026-11-18, after the first fitting run, before any labelling or genotype contact).** The first run
stopped when EM restarts emptied a state (its mean becomes 0/0 and the model NaN; "startprob_ must sum to 1 (got
nan)"): 2 of design A's 42 fits and 3 of design B's 42 (A K96 s2 half B, K80 s2 B; B K96 s0 A, K96 s1 A, K32 s0 B);
the other 79 fits are unaffected (no NaN). Rule: a restart that ends with non-finite parameters is discarded and
replaced by the next restart seed (`seed × 1000 + r`, r continuing past n_init, at most 3 × n_init tried), so every
fit is the best of 2 valid restarts; EM also stops at the first NaN log-likelihood instead of running to the cap.
Fits without a failed restart use exactly the seeds they used before, so only the 5 missing fits are rerun. The
replaced restarts are recorded per fit (`failed_restarts`, `failed_restart_seeds`). Same failure as mini5 K64 seed 0
(BENCHMARKS, log vs scaling), which this rule now fits (seed 0 empties, seed 1 converges).

**Amendment 2 (2026-11-18, after labelling, before any statistics; the genotype key was withheld so the automatic
statistics step stopped without output).** Implementation fix, rule D unchanged. `vocabulary.py` computed the merge
affinity W_ij / √(W_ii W_jj) as written, and W_ii underflowed to 0 for one kept state per design (A K96 s2 state 6,
B K80 s1 state 29): a state that nothing transitions into (self 1.0, inflow 0) has stationary probability 0, so its
emission-only responsibility carries a prior of ~1e-300 and its squares vanish. Its affinity column became inf/NaN
and `argmax` merged every unkept state into it (A 54 of 54, B 36 of 36: one vocabulary state with 60% / 52% of
windows, 5 / 3 vertical states covering 0.7% / 0.4%). Fix: the ratio is unchanged by rescaling a column of r, so
each column is divided by its maximum before forming W (`normalised_affinity`; a state with zero responsibility
everywhere raises instead of merging silently). On the same fits this gives a largest state of 10% / 13% and 7 / 6
vertical states covering 4.3% / 2.9%. Both never-entered states label exactly one session's fitting stretch
(042425_2lc week 14 open arena, J = 1.0 because both half-models carve it out): see the QC finding in LABNOTES
"MitoPark: IMU off the animal".

**Amendment 3 (2026-12-25, approved by the user, before any statistics or genotype contact).** Data recorded while the
board was off the animal are excluded automatically: `ac-preprocess` finds the periods (`sensor_off.py`, thresholds
fixed there), `ac-windows` drops their windows, and rule 1's existing coverage requirement (≥ 90% of minutes 0–30)
decides whether the session stays. Folder names are not used. Effect on the 433 included sessions: three leave
(042425_2lc week 14 open, 021626_2_mitop week 8 3D, 030926_f4 week 13 3D at 87% coverage); the coverage of the other
430 is unchanged. Windows dropped for this reason don't count towards the > 10% data-loss rule. The vocabularies of
the first run were fitted with these sessions; they need a refit before the statistics.

## Paper 1 protocol: five arenas, wildtype (2026-12-31, written before any flat-vs-3D result)

Design accepted by the user on 2026-12-31 as a starting point ("let's start with your design for now"; HMM dictionary). Outline and
reasons: `docs/PAPER1-PLAN.md`. Arenas: small open field (`restricted`, 40 x 40 cm), large open field (`open`, 1.5 x 1.5 m), low,
medium and high 3D. Round 1 (`wildtype_031325`) defines everything; round 2 (`wildtype_062425`) tests. Most mice are in both rounds,
so round 2 is independent data, not independent animals.

1. **Sessions** (`scripts/paper1_sets.py`). Session = recording. Board-off periods are dropped (`sensor_off.py`). Excluded: > 10% of
   windows lost, no camera pulses, board lateral axis not y, first hour < 90% covered, later repeats of the same arena. Mice need all
   five arenas in a round to be used in that round.
2. **Time window.** Primary: minutes 0-60 of the session, the same in every arena (rest grows over a session). Secondary: 0-30.
3. **Dictionary.** Fitted on round 1: six random 5-min stretches of the first hour per mouse x arena (equal time; seed 20261231), each
   giving one 150 s block to each split half. K in {16, 24, 32, 48, 64, 80, 96} x seeds 0-2, `hmm_windows` kappa 100, 2 inits; K*,
   levels and vocabulary by "Resolution selection". Frozen, then labels every window of both rounds.
   **Motifs** = kinematic groups at n* (primary); vocabulary states (J >= 0.6) are the fine-scale support. Bout = consecutive windows
   of one motif within a part.
4. **Terrain class** (round 1). Per mouse, occupancy in 3D (mean of three arenas) and flat (mean of two); log2 enrichment with
   a pseudocount of one window per session (the smallest amount that can be observed), not 1e-6. Two-sided exact sign-flip test over
   mice, Benjamini-Hochberg q 0.05 over motifs. Significantly enriched = volumetric; depleted = planar; otherwise shared. The cut is
   therefore what chance across mice would give, not a chosen fold change; fold changes are reported.
5. **Effort class** (round 1). TBA = dynamic acceleration magnitude, gravity removed (`sqrt(av2 + ah2)` per 0.3 s window); bout median,
   then motif median over pooled bouts; tertiles of the motif ranking. Checked: rank stability across mice, overlap with terrain class
   (Cramer's V). Descents are flagged, not moved.
6. **Primary test** (round 2). Share of time in volumetric motifs, one value per mouse: 3D mean minus flat mean.
   **Area control:** (3D mean - large flat) minus (large flat - small flat); > 0 means terrain adds more than area does.
   Exact two-sided sign-flip over mice. Secondary, BH over the family: high-effort share, low -> medium -> high slope of both shares.
7. **Order check.** All mice had the arenas in the order small, large, low, medium, high, in both rounds. If order (age, experience)
   drove the volumetric share, round-2 flat sessions would stay at or above round-1 high 3D; if terrain does, they fall back. Reported
   next to the primary test. The low -> medium -> high trend can't be separated from order and is worded as an association.
8. **Sequence statistics (Fig 5-6)** get their own amendment before they are run: a null that keeps each session's motif
   frequencies and shuffles bout order, matched bout counts, and the within-arena split-half JSD as the floor.

**Amendment 1 (2026-12-31, before any fit or flat-vs-3D result).** The rules above left 3 complete mice in round 1. Checked on all
parts (`ac-out/paper1/axes_check.py`), most of the exclusions were false:
- *Board axes:* the inventory's flag uses one 10-min sample per file, which can fall on a curled-up resting mouse. In all flagged
  sessions the lateral axis is y during movement in the first hour. New rule: lateral axis = y over the moving windows (gyro-y SD
  > 5 deg/s) of the first recorded hour.
- *First hour:* sessions were split into files with gaps of 5-20 min, which counted as missing. New rule: the primary window is
  the first 60 recorded minutes, at least 90% present, complete within 90 min of the session's start. Fitting stretches come from it.
Result: 8 mice in round 1, 13 in round 2. With 8 mice the smallest two-sided sign-flip p is 2/256 = 0.008.

**Amendment 2 (2026-12-31, approved by the user, before any flat-vs-3D result).** Every mouse did each arena once per round, in the same
order. Small open field to high 3D took 6-12 weeks, low to high 2-4 weeks for most mice. Two checks are added and reported next to the
primary tests, for both shares (`time_checks` in `scripts/paper1_composition.py`):
- *Same arena, two ages.* Mice with all arenas in both rounds (7): round 2 minus round 1 in the same arena (~13 weeks apart),
  averaged over the five arenas. The change per week of each mouse is then removed from its round-2 values according to the session dates,
  and the contrasts are recomputed. Assumes a steady change; can't remove effects that saturate or carry over between arenas. With 7 mice
  the smallest two-sided p is 2/128 = 0.016, so effect sizes with and without the correction are compared in the same mice.
- *Graded trend without the August mice.* Five round-2 mice had high 3D only in August (58-61 days after low, the others 20-28; likely
  a break of the student recorders, not confirmed). The low-to-high slope is repeated without mice whose gap exceeds 42 days.

**Amendment 3 (2027-01-01, approved by the user, before any round-2 height was computed).** The occupancy rule (4) found no volumetric motif, and
can't: climbing is ~2% of 3D time and its motifs are common on flat ground (LABNOTES, positive control). Climbing and descending motifs are therefore
defined by what the surface does under the mouse. Round 1 fixes everything below; round 2 is tested once. Code: `scripts/paper1_climb.py`.
- **Definitions.** Climb / descent = surface height under the mouse changes by >= 70 mm in 0.93 s (99.9th percentile of tracker error alone), the
  mouse moves >= 51 px (one hexagon), and the height is steady (range <= 40 mm) over the second before and after. Level = <= 10 mm.
  Each event window is paired with the level window of the same recording closest in path length (within 10%).
- **Motifs, fixed on round 1:** climbing = kinematic motif 10, descending = kinematic motif 8. No other motif is tested.
- **Primary family** (one value per mouse, exact two-sided sign-flip, BH over the three): (a) log2 share of motif 10 in climbs over matched level;
  (b) the same for motif 8 in descents; (c) graded climbing: log2(1 + climbs and descents per hour of known height), (high - low) / 2, first 60 min.
  Mice need >= 20 pairs for (a) and (b).
- **Reported next to it:** the same three in the animals the dictionary has never seen (011625_5, _6, 011725_8, _9, 020625_18, 022825_22; n = 6, smallest
  p 0.031); (c) without mice whose low-high gap exceeds 42 days, over whole sessions, and per minute of locomotion; AUC per mouse of classifiers fitted
  on round 1 and applied unchanged.
- **Session quality, decided before motifs are looked at:** overhead camera refit with median error <= 4 px (the tracker's own error); tracker
  offset = the arena's median over round-2 sessions, and sessions more than 10 px from it are excluded.
- **What (c) can't show.** The arenas differ in how much there is to climb, so (c) says that mice use the height they are given, not that they
  prefer it, and it can't be separated from arena order (7).

**Amendment 4 (2027-01-01, requested by the user, before the detector was run on round 2).** Motif 10 marks climbing but also every raised head: as a climb
finder it fires ~350-450 times per hour on flat ground. Climbs are therefore also detected from the IMU alone, which makes flat and 3D arenas comparable and
replaces the undefined primary test (6). Code: `scripts/paper1_imu_features.py`, `scripts/paper1_detector.py`. Developed on round 1 only.
- **Features:** the 8 window kinematics plus 39 from the raw signal (signed rotation, vertical / forward / lateral acceleration, step rhythm, jerk, tilt
  change), as differences from the median of the session's *moving* windows (gyro-y SD > 5 deg/s, amendment 1). No magnetometer: it encodes place.
- **Detector:** boosted trees, one for climbs and one for descents, trained on all round-1 mice inside the 3D arenas only, labels = surface height (amendment 3).
  The height labels teach it what a climb is; the dictionary and the normalisation stay unsupervised.
- **Threshold:** the score that flat arenas exceed for 5 windows per hour, measured in round-1 mice the detector wasn't trained on. Flat ground has nothing to
  climb (except walls), so this fixes the false-alarm rate. At 5 per hour about half of the climbs are still found.
- **Primary family** (climbs; log2(1 + detections per hour), first 60 min, one value per mouse, exact two-sided sign-flip, BH over the three): (a) 3D mean minus flat
  mean; (b) area control, (3D - large flat) - (large flat - small flat); (c) (high - low) / 2. Predicted: all positive. Descents: same family, secondary.
- **Reported next to it:** the 6 animals not in round 1; (c) without gaps > 42 days; recall and precision against the surface height in round 2.
- **Limit.** Trained on 3D and applied to flat, so a detection on flat ground is "looks like a climb", which includes rears against a wall.

**Amendment 5 (2027-01-01, approved by the user, before the refit was run). A dictionary that doesn't depend on how the sensor sits.** The dictionary of rule 3
reads the sensor's axes directly. Its tilt differs between mice (moving-window medians from -43 to -4 deg, SD 14), and in 020625_18 that turned walking into
a "descending" motif. Round 1 only; round 2 isn't labelled or looked at in this step. Code: `scripts/paper1_refit.py`, `hmm_features` in `methods.py`.
- **Features:** the 39 of amendment 4. Turning the signal by 20 deg about the lateral axis changes none of them (the 8 old window values change by up to 0.45 SD), so all
  39 are used and the old 8, which they repeat, are not. No feature is chosen by what it says about climbing. Each is the difference from the median of the session's
  moving windows, clipped to the 0.1 and 99.9 percentiles of the fitted windows (single windows reach 29 SD).
- **Everything else as in rule 3:** same fitting windows, split halves, K, seeds, kappa, restarts, PCA to 99% of the variance, and the same selection of K*, levels and
  vocabulary. So any difference comes from the features. No height, arena or position enters the fit.
- **It replaces the old dictionary only if all three hold on round 1**, old against new, one value per mouse, exact two-sided sign-flip (8 mice):
  1. *Reproducible:* split-half ARI at the new kinematic n* is at least the old one's minus one SE (0.78 - 0.03), and that
     n* is at least half the old one (7 of 14). The second part was added 2027-01-01 while the fit was running, before any of its results: a throwaway test model (K 8, 15
     iterations) showed that 3 broad groups would pass all three criteria without being a motif dictionary.
  2. *Independent of the sensor:* ARI between the motifs of a mouse before and after turning its signal by 14 deg (the SD between mice) about the lateral axis is higher,
     p < 0.05. Expected by construction; it shows how much the old motifs moved. Turns about the other two axes are reported, not tested: there the new features aren't exact.
  3. *Separates climbing from a raised head:* leave-one-mouse-out AUC of the motifs (+-0.9 s, logistic) is higher, p < 0.05, for climbs (amendment 3) against raised heads in
     place: level ground, moving, < 10 px of travel, same recording, head tilt within 5 deg of the climb's. This doesn't use the old motif 10, which would favour one side.
- **If it is adopted**, labels, classes and the climbing and descending motifs are defined again on round 1, and round 2 needs its own amendment before it is
  labelled. Round 2 has been used for climbing, so climbing with the new motifs can't be called a fresh confirmation. The tests of amendments 3 and 4 stand as they are.
  **If not**, the old dictionary stays and the reason is reported. No second try with other features without a new amendment.
- **Outcome (2027-01-02): not adopted.** n* = 2, and criterion 3 fails (AUC 0.52 against 0.66); criterion 2 holds. LABNOTES, last section.
