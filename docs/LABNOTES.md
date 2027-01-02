# Lab notes — AccelCluster

Terse running record of methods, results and decisions, newest iteration last. Full tables: `BENCHMARKS.md`;
protocols: `SPEC.md`; MATLAB deviations: `DEVIATIONS.md`; sources: `LITERATURE.md`. One mouse (021125_20) throughout.

Datasets: `mini5` 5 min/part, 6,961 windows (exact-AP reference) · `dev30` 30 min/part, 41,762 windows (ranking) ·
`full` 7 parts, ~19 h, 226,724 windows. Window = 60 samples ≈ 0.3 s; 4 features × histograms (30 bins).

## Iteration 0 — port and validation (2026-11-02)

- Methods: Harp `.bin` decoder; cleaning, filters, histograms, EMD, affinity propagation (AP) ported from MATLAB;
  parity vs original `.m` under Octave 8.4.
- Results: decoder identical to LabVIEW CSVs; cleaning/histograms identical to Octave; clusters ARI 0.97–1.0 vs
  Octave; Python 20–40× faster.
- MATLAB bugs: DEV-006 high-pass sign error (gain 57× at 99 Hz; 99–100% of window histograms change; ARI 0.39);
  DEV-007 AP given only the lower triangle; VPAPPAxes arena/connection arguments swapped (needs lab confirmation).

## Iteration 1 — method comparison on mini5 and dev30 (2026-11-02)

- Methods: common interface (fit on all parts, label per video frame); evaluation on a 0.3 s grid. Primary metric:
  session distinguishability (logistic regression on CLR usage of 30 s chunks, train/test on part halves,
  chunk-permutation null, bootstrap CI). Also seed ARI, bout ratio, centroid-speed η², time, RSS.
- Candidates: exact AP (O(N²) memory: 2.5 GB at 7k windows, can't run dev30), sampled AP (`ap_clara`), sticky Gaussian HMM on
  PCA-whitened window CDFs (`hmm_windows`, κ = stickiness, EM restarts).
- mini5: no method resolvably better (CI half-width ~0.10). HMM seed ARI 0.52 → 0.68–0.75 with 8 restarts.
- dev30: HMM K24 session acc 0.46–0.47 vs sampled AP 0.43 (diff +0.03/+0.05, CI touches 0); HMM K12 resolvably
  worse (−0.11); HMM seed ARI 0.84 vs sampled AP 0.35; κ 0 vs 100 no difference. Sampled AP K grows with N
  (26 → 71).
- Human review (1 rater, 9 clusters + 1 decoy): 6/9 coherent, decoy rejected; locomotion mixed.

## Iteration 2 — full data (2026-11-02 night, commit ec1d3cd)

- Method: sampled AP n=2000; HMM K24 κ100 ×4 init, seeds 0/1; vega, nothing else running.
- Results:

  | | sampled AP | HMM K24 s0 | HMM K24 s1 |
  |---|---|---|---|
  | K | 230 | 24 | 24 |
  | fit | 85 s | 60 min | 76 min |
  | RSS | 0.76 GB | 0.97 GB | 0.97 GB |
  | session acc [CI] | 0.33 [0.31, 0.35] | 0.32 [0.30, 0.34] | 0.30 [0.28, 0.32] |
  | diff vs AP [CI] | — | −0.01 [−0.04, +0.01] | −0.04 [−0.06, −0.01] |

  HMM seed ARI 0.61 (dev30: 0.84). All session accuracies drop vs dev30 (0.30–0.33 vs 0.42–0.47).
- Read: HMM's dev30 lead doesn't hold at full scale. A fixed K gets *less* reproducible with more data. Sampled AP
  K = 230 → K grows with N for that method. → Question: should K depend on recording length? (Iteration 3.)

## Repo housekeeping (2026-11-03)

- convco 0.7.2 installed on vega (`~/.cargo/bin`). Subjects of the 16 old commits rewritten to Conventional
  Commits; trees, bodies, authors and dates unchanged; `convco check origin/main..HEAD` clean. Backup branch
  `backup/mk-main-pre-convco` (= old 19c8af5).
- **Pending (user):** force-push `mk-main` (blocked for the agent):
  `git push --force-with-lease=mk-main:19c8af5a7c2aab4ef4f873150d8b8e3f562129f6 origin mk-main`.

## Iteration 3 — choosing K without hand-tuning (2026-11-03)

### Literature (LITERATURE.md §5, verified unless marked)
- K grows with data in published methods too: Wiltschko 2015 "the number of discovered modules necessarily
  rises". keypoint-MoSeq fixes resolution by hand (κ for 400 ms median duration; drop usage < 0.5%). Klaus 2017
  chose the AP preference by hand, partly on outcome accuracy.
- Fixed per-cluster cost (AP preference) → more splits as N grows. Our `scaled` preference shrinks with N too.
- Data-driven criteria: resampling stability (Ben-Hur 2002, Lange 2004); Markov stability, robust partitions across
  Markov time (Delvenne 2010, Schaub 2012); spectral timescale gaps (Costa 2024); HDBSCAN excess of mass.
- Grouping: by kinematics (Klaus 2017 cluster similarity) or by transitions (Berman 2016 information bottleneck).
- Rule adopted: choose resolution by a criterion fixed in advance, never by session/genotype discrimination.

### Protocol v1 (SPEC "Resolution selection", commit fd21557)
- A: split-half stability. Parts cut into 5-min blocks; alternating blocks → halves A/B. Fit on each half, both
  models label all windows, ARI A vs B. 3 seeds. K\* = largest K within 1 SE of the best mean (1-SE rule).
- B: Markov stability on a fitted model's states. Graphs: kinematic W = Σ_t r_t rₜᵀ (emission-only
  responsibilities); transition = symmetrised state-change counts (no self-transitions). Louvain per Markov time;
  robust level = plateau of one optimal partition, low VI.
- C: saturation, A on nested fractions of full data.

### Amendment 1 — robustness by bootstrap, not restarts (commit b2fc210)
- Observed (mini5 smoke, K12): Louvain on ~12 nodes is deterministic → VI between restarts 0 everywhere → every
  merge step "robust".
- Change: VI between the pooled graph's optimal partition and those of 50 block-bootstrap graphs (30 s chunks).
  Plateau must span ≥ 2 Markov times; score = lowest VI on the plateau (VI rises near merges).

### Results A — dev30, K sweep (HMM κ100 ×4 init; 54 fits; 2 h 30 min, 10 workers)

| K | 8 | 12 | 16 | 20 | 24 | 32 | 40 | 48 | 64 |
|---|---|---|---|---|---|---|---|---|---|
| ARI A/B | **0.66 ± 0.07** | 0.56 ± 0.09 | 0.61 ± 0.03 | 0.51 ± 0.01 | 0.58 ± 0.02 | 0.58 ± 0.02 | 0.50 ± 0.01 | 0.50 ± 0.03 | 0.50 ± 0.01 |

K\* = 16 (1-SE). Shallow curve; K16–32 indistinguishable; large seed variance at K ≤ 12 → K\* fragile.

### Results B — dev30, grouping of full-dev30 fits at K16 and K24 (commit b7f5600)
- Cross-model ARI (K16 vs K24, same windows): fine 0.54; transition 3 groups 0.81; kinematic 8 vs 9 groups 0.86,
  10 vs 12 groups 0.77.
- Transition 2-group split = slow vs fast states (median centroid speed 12.7 vs 23.3 px/s).
- Problem: bootstrap VI ≈ 0 for most transition plateaus (413 chunks) → 7 "robust" levels at K16. Not
  discriminating at this data size.
- Coarse levels carry less session information (2–5 groups 0.19–0.24; 8–12 kinematic 0.25–0.32; fine 0.37–0.46).
  Reported, not used.

### Amendment 2 — level stability (commit 08b75f1; `ac-level-stability`)
- Change: score every coarse level by the same split-half ARI as K. Each of the 54 half-models is grouped (no
  bootstrap; per group count n, the partition with the longest Markov-time plateau); halves mapped to n groups;
  ARI per n. n\* = largest n within 1 SE of best, n seen in ≥ 3 half-pairs. Kinematic time range extended to 10⁵.
- Results (dev30; 28 s):

  | level | most stable n (ARI ± SE, pairs) | n\* (1-SE) | per-K best n (K = 12…64) |
  |---|---|---|---|
  | kinematic | 10 (0.78 ± 0.04, 12) | 13 (0.76 ± 0.03, 7) | 8, 8, 7, 9, 10, 4, 10, 7; n\* 9–11 for K 12–48 |
  | transition | 3 (0.72 ± 0.03, 24) | 3 | 2, 3, 3, 3, 4, 4, 4, 4 |
  | fine states | — | — | 0.50–0.66 for any K |

- Read: the most reproducible structure is **~8–13 kinematic groups** and **3–4 transition groups**. Both are
  nearly invariant to the fine K (12–64), and more reproducible than any fine vocabulary. This matches the
  intuition that behaviour count shouldn't scale with data: test in C.
- Caveats: one mouse; dev30 only; per-n pair counts vary (n not found in every model); the kinematic level has
  low-count noise above n ≈ 14.

### C — saturation (2026-11-03 19:23 → 11-04 07:12, `~/ac-out/saturation.sh`, log `~/ac-out/saturation.log`)
- Method: A + A+B on nested fractions 0.125 / 0.25 / 0.5 / 1 of full (blocks in a fixed random order); K ∈
  {8, 16, 24, 32, 48}, 3 seeds; commit 08b75f1. Estimate ~14 h.
- Question: do K\*, kinematic n\* and transition n\* level off as N grows (28k → 227k windows)?
- Results (full data; windows per fraction ≈ 28k / 57k / 113k / 227k, half that per half; wall 0.7 / 1.5 / 3.4 /
  6.1 h at 10 workers). Fine ARI = split-half ARI per K, mean of 3 seeds. Stable states = states with best-match
  Jaccard ≥ 0.75 (`scripts/fine_clusters.py`, mean over 3 pairs; ≥ 0.6 in brackets).

  | fraction | fine ARI K 8 / 16 / 24 / 32 / 48 | K\* | kinematic best n (ARI ± SE) | kin. n\* | transition best n | trans. n\* |
  |---|---|---|---|---|---|---|
  | 0.125 | 0.63 / 0.49 / 0.45 / 0.46 / 0.42 | 8 | 8 (0.78 ± 0.03) | 9 | 2 (0.80) | 2 |
  | 0.25 | 0.53 / 0.56 / 0.57 / 0.52 / 0.52 | 24 | 11 (0.77 ± 0.04) | 12 | 3 (0.69) | 3 |
  | 0.5 | 0.62 / 0.57 / 0.53 / 0.54 / 0.52 | 8 | 11 (0.79 ± 0.03) | 11 | 2 (0.74) | 2 |
  | 1 | 0.69 / **0.75** / 0.69 / 0.59 / 0.57 | 16 | **11 (0.87 ± 0.02)** | 11 | 2 (0.78) | 12 |

  | fraction | stable states K 8 / 16 / 24 / 32 / 48 | share of windows in stable states, K16 / K48 |
  |---|---|---|
  | 0.125 | 1.7 / 4.3 / 4.7 / 4.0 / 2.3 (≤ 8.7) | 0.19 / 0.05 |
  | 0.25 | 2.0 / 7.7 / 7.3 / 7.3 / 5.7 (≤ 16.0) | 0.31 / 0.11 |
  | 0.5 | 3.3 / 8.7 / 7.7 / 7.7 / 8.7 (≤ 17.7) | 0.31 / 0.13 |
  | 1 | 2.7 / 13.0 / 13.7 / 14.3 / 14.7 (≤ 24.7) | 0.67 / 0.25 |

- Findings:
  1. **Kinematic level saturates at n ≈ 11** from 57k windows on (9 → 12 → 11 → 11), and its stability rises with N
     (0.78 → 0.87). This is the most reproducible structure found so far, and matches dev30 (best 10, n\* 13).
  2. **K\* by 1-SE doesn't settle** (8, 24, 8, 16): the fine-K curve is shallow and seed-noisy at every N. Not usable
     as a sole selector; supports the two-level output.
  3. **The number of reproducible fine states keeps growing with N** (≈ 4 → 8 → 9 → 14 at K ≥ 16; ≥ 0.6: up to 25 at
     K48) and is not yet saturated at 19 h of one mouse. Granularity finer than ~11 is data-limited, not absent:
     more recordings should buy more stable fine states (relevant to the axis-specific goal, iteration 4b).
  4. Transition level: 2–3 groups (slow vs fast) at every N. Full-data n\* = 12 is a 1-SE artefact (best n = 2 has
     SE 0.07, so the band reaches 0.71); the per-K winner is 2 for K 16–32. Rule tweak to consider: SE floor or
     require n\* to win in ≥ half of the K values.
  5. At full data K16 is both the fine-ARI peak and the K with most windows in stable states (0.67).
- Caveats: one mouse; halves share sessions (blocks interleave within recordings), so this is within-animal
  reproducibility, not generalisation; 3 seeds.

## Iteration 4 — front end: preprocessing and features (opened 2026-11-03)

Question (user): does the pre-clustering processing make sense, can it extract more signal, and are body-axis
features the best basis for clustering?

### Current chain (features.py, MATLAB processData + findFeaturesWireless3DArena)
scale → 7-pt median (35 ms) on every axis → gravity/body split by 1st-order 0.5 Hz high-pass (filtfilt) → features
−x_GA (pitch), **raw** −z acc, −gyro z, log‖BA‖ → 0.3 s window histograms, fixed edges from hardHistNew.mat
(11/11/6/2 bins). Not used: gyro x/y, acc y (except inside ‖BA‖), magnetometer; no within-window order, no spectra.

### Diagnostics D1 (`scripts/feature_audit.py`, dev30; spectra etc. on one part per arena)
- **Bin use (41,762 windows):**

  | feature | bins | bins < 1% mass | pooled entropy / max (bits) | windows entirely in one bin |
  |---|---|---|---|---|
  | −x_GA pitch | 11 | 5 | 2.05 / 3.46 | 78% |
  | −z raw | 11 | 2 | 3.06 / 3.46 | 7% |
  | −gyro z | 6 | 0 | 2.39 / 2.58 | 1% |
  | log‖BA‖ | 2 | 0 | 0.37 / 1.00 | 70% |

  Pitch: 51% of mass in one bin (values live in 0.6–1.0, edges span −1…1). Movement: threshold log = −3
  (0.05 g) puts 93% of samples in the "moving" bin; median log‖BA‖ = −1.1 to −1.6 → ~a constant.
  So 2 of 4 features carry little information as binned.
- **Unused rotation axes are the largest:** gyro SD (dps) x / y / z = 77–110 / 127–223 / 85–126. Pitch rate (gyro y)
  is discarded although it has more variance than the yaw rate that is used.
- **−z raw is mostly gravity:** 54–80% of its variance is in the low-pass (posture) part, so it mixes roll/pitch
  posture with vertical dynamics.
- **Median filter removes arena-dependent power:** acc variance removed 1–6% (restricted, open) vs 10–22% (3D
  arenas). 3D arenas also have 7–17% of acc-x power at 40–100 Hz (restricted: 2%). Unknown whether this is behaviour
  (climbing impacts) or mechanical noise (arena vibration); either way it differs by arena → a confound for arena
  comparisons.
- **Gravity split is not the weak point:** 1st-order 0.5 Hz GA correlates 0.96–0.99 with a 2 s moving average;
  ‖GA‖ median 0.95–0.97 g (systematically < 1 g: calibration or leakage, unchecked).

### Proposed experiments (not yet approved; after the saturation run frees vega)
Same evaluation for every variant, on dev30, confirmed on full-minus-dev30 to limit selection bias:
level stability (A+B), session acc + CI vs current, centroid-speed η², bout ratio; video review for the best 1–2.
- F1 data-adapted bins: quantile edges per feature (fixed once on pooled training data), same features.
- F2 full IMU: + gyro x, y; z split into gravity and dynamic parts; pitch and roll angles from the gravity vector
  (invariant to device yaw on the animal); continuous VeDBA instead of a 2-bin flag.
- F3 rhythm: band powers of BA and gyro (e.g. 2–5, 5–10, 10–20, 20–40 Hz) over a centred 1 s context.
- F4 filters: median 7 / 3 / none; high-pass 1st-order 0.5 Hz vs higher order; check the 40–100 Hz content
  (narrow peaks → mechanical; correlation with video speed → behaviour).
- F5 representation: per-window summary statistics (mean, SD, quantiles) fed straight to the HMM vs histograms.
- Cohort note: axis-specific features assume identical device mounting across animals; orientation-invariant
  features (F2) or per-animal calibration will be needed for cohort comparisons.

## Iteration 4b — finer granularity for axis-specific behaviours (2026-11-03)

User goal: clusters finer than 8–20, to isolate behaviours along specific axes. Hypothesis: clusters with strong
vertical kinematic structure decline first (as in human disease progression); end goal is an early-warning system.
Conflict with iteration 3: global ARI is dominated by large clusters and favours coarse levels. Needed instead:
*which* fine clusters are reproducible.

### Method (`scripts/fine_clusters.py`, the 54 dev30 half-models; no new fits)
- Clusterwise stability: each state of half-model A matched to the B state with the highest Jaccard index over the
  same windows. Thresholds (fpc::clusterboot, Hennig 2007, verified in docs): ≥ 0.75 stable; 0.6–0.75 pattern
  (membership doubtful); < 0.6 not trusted. Split halves stand in for Hennig's bootstrap.
- Vertical profile per state, gravity-aligned frame (independent of device orientation on the animal):
  ĝ = GA/‖GA‖; a_v = BA·ĝ; vertical share = E[a_v²]/E[‖BA‖²] (isotropic motion = 1/3); pitch = −ĝ_x
  (level ≈ 0.9–0.97 here; low/negative = steep tilt, e.g. rearing/climbing); gyro SD per axis.

### Results (dev30, mean over 3 seeds)

| K | 8 | 12 | 16 | 20 | 24 | 32 | 40 | 48 | 64 |
|---|---|---|---|---|---|---|---|---|---|
| states J ≥ 0.75 | 2.3 | 5.3 | 7.7 | 6.7 | 8.0 | 7.0 | 4.0 | 6.0 | 6.3 |
| states J ≥ 0.6 | 3.7 | 6.3 | 9.7 | 8.7 | 14.3 | 13.7 | 14.3 | 16.7 | **23.7** |
| windows in J ≥ 0.75 states | 32% | 35% | 36% | 20% | 25% | 18% | 9% | 10% | 5% |

- Highly stable states saturate at ~6–8 whatever K; "pattern" states keep growing with K (24 of 64 at K64).
  Finer K therefore does add reproducible structure, as small clusters with fuzzy edges.
- K64 seed 0 (A): vertical share 0.14–0.58 across states. States above isotropic (> 1/3) are all rare
  (usage 0.04–2.4% each, 15 of 64 states) and mostly tilted (pitch −0.64…0.50). Several are reproducible:
  #59 (J 0.88, usage 2.4%, vertical 0.38), #9 (J 0.86, vertical 0.56, pitch −0.64, usage 0.04%), #36 (0.80),
  #14 (0.76), #4 (0.73), #11 (0.70). Stability doesn't depend on usage (Spearman −0.09).
- Read: vertical-dynamic behaviours exist as small, separable clusters that only appear at K ≳ 48 and are merged
  away at coarse levels. This supports a fine vocabulary for the hypothesis. The current features don't encode
  vertical dynamics directly (they see pitch, raw z, yaw rate, a move flag), so F2 is the first front-end experiment.

### Proposed (not yet approved)
- Vocabulary = "fine where stable": fit at large K (64–96), keep states with split-half J ≥ 0.6, merge the rest
  along the kinematic-graph hierarchy. Report per-state J with every result.
- Pre-register the vertical index (vertical share, pitch, gyro-y/pitch rate) and the "vertical cluster" definition
  before any disease data, so the hypothesis test isn't tuned on the outcome.
- Front end: F2 first (world-frame a_v and a_h, pitch/roll angles, gyro x/y), then F1 bins and F4 filters.
- Extend the K grid to 96 in the next dev30 sweep.
- Early warning: needs the longitudinal cohort; outline: per animal × age, usage and within-cluster kinematics of
  vertical clusters → mixed models (genotype × age, animal random effect) → earliest age at which leave-animal-out
  classification beats chance, compared with standard measures (open-field distance, rotarod).

## Iteration 4c — device axes vs body axes (2026-11-03)

### What the MATLAB code says
- `processData.m`: acc y negated ("correct the orientation", Zirong 2019-05-18); **gyro y not negated**, so the
  acc frame is left-handed relative to the gyro frame. Matters for anything combining acc and gyro.
- Feature sets (code; comments are partly copy-pasted and contradict the code, e.g. "AP y-axis" over `x_GA`):

  | variant | f1 (posture) | f2 | f3 (rotation) | comment says |
  |---|---|---|---|---|
  | WiredTJT (OF/SB) | x_GA | y | gyro y | x = AP, y = DV |
  | WirelessTJT (OF/SB) | −x_GA | −z | −gyro z | x = AP ("positive is posterior"), z = DV ("positive is ventral"), gyro y "transformed to z axis on wireless" |
  | Wireless3D | −x_GA | −z | −gyro z | same code as WirelessTJT |
  | Wired3D | y_GA | z | gyro z | "AP y-axis", "DV x-axis" (inconsistent) |

  Intended design (Klaus 2017 lineage): gravity along AP (pitch/rearing), DV acceleration, rotation about DV
  (yaw; replaces video φ), log total BA.
- `Pipeline4ZirongAxesShift.m` (Kaia 2025-04-24, "incomplete") calls `VPAPPAxes(…, connect, arena, …)` but the function
  takes `(arena, connect)` (DEV-004). With the swap, wireless OF/restricted data would go through **Wired3D**
  (y_GA, z, gyro z).
- `rotMatrixcalibVP.m` (roll/pitch calibration from 10 s at a known position) exists but isn't called anywhere.

### What the data say (dev30, all 7 parts; device frame, acc y not negated)
- Mean gravity direction ĝ over all time: x −0.56…−0.83, y −0.09…+0.01, z −0.37…+0.18. Gravity lies in the
  **x–z plane**, ~0 on y → **y is the lateral axis** and x–z is the sagittal plane. Gravity is mostly on **x**
  (x tilted ~20–30° from vertical in the sagittal plane on average), so x is closest to DV, not AP.
- Rotation about world vertical (ω·ĝ, yaw): power shared between gyro x (29–62%) and gyro z (22–57%); gyro y 8–23%.
  Gyro y (largest SD) is rotation about the lateral axis = **pitch rate** (nodding, rearing).
- Consequences for the current wireless features, if this holds:
  f1 −x_GA ≈ cos(tilt from x-vertical): uprightness, falls with pitch *or* roll, not AP gravity;
  f2 −z ≈ sagittal tilt (pitch) plus dynamics; f3 −gyro z = a mix of yaw and roll rate; pitch rate unused.
- With the DEV-004 swap, OF/restricted wireless data got f1 = y_GA = lateral gravity (roll), ~0 most of the time.
- Not yet checked: mounting site (head or back) and board orientation; rest detection was weak (dyn RMS < 0.03 g
  caught 0–19% of windows). **Needs lab confirmation** (photo/diagram of the board on the animal).
- Design consequence: the iteration-4 features F2 are built in a gravity-aligned frame (vertical vs horizontal
  dynamics, yaw = ω·ĝ vs tilt rate), which doesn't depend on this mapping. Only the pitch/roll split needs the
  sagittal plane (data: x–z).

## Iteration 4d — world-frame features and the wired/wireless switch (2026-11-03)

- `ac-windows --feature-set world`: 8 features per sample: gravity direction ĝ_x, ĝ_y, ĝ_z (orientation, no angle
  wrap); a_vert = BA·ĝ; a_horiz = ‖BA − a_vert ĝ‖; w_yaw = ω·ĝ; w_pitch, w_roll = rest of ω split about the horizontal
  lateral axis. Acc and gyro kept in one right-handed device frame (MATLAB's acc-y flip not applied). Bins: 8
  equal-mass quantile bins per feature, fitted on the dataset and saved to `edges.json` (`--edges` reuses them, e.g. one
  set for a cohort). Same median filter and gravity split as legacy.
- Mapping dependence: only the pitch/roll split needs the lateral axis. Test: a random device rotation leaves a_vert,
  a_horiz, w_yaw and tilt-rate magnitude unchanged, **but only without the median filter**. The per-axis 7-pt median
  is nonlinear, so its effect depends on mounting. `--medfilt none` added (F4).
- Wired/wireless switch: `axes.py` holds the device→body axis table per board (AP, DV, lateral; source; confirmed
  flag). Wireless lateral = y (data agree), wired lateral = z (MATLAB comments). `--connection-map` (JSON regex on
  recording name → wired/wireless) sets the board per recording; `--arena auto` sets the legacy arena variant from
  the name. Each window stores its `connection`; the manifest stores the map.
- Checks: legacy `hist.npy` and `windows.parquet` byte-identical to before on mini5. Smoke (mini5, HMM K24, 1 init,
  not resolvable on mini5): world session acc 0.43 (legacy 0.43), bout ratio 2.22 (legacy 1.71), η² speed 0.024
  (legacy 0.016–0.021).
- dev30 comparison (`~/ac-out/queue-world.sh`, 2026-11-04 07:13–09:57; commit e0b4cca; HMM κ100 ×4 init, K 8–64,
  3 seeds; same halves as the legacy sweep). Session accuracy, η² and bout ratio not run (need full-dev30 fits).

  | | legacy | world (median 7) | world (no median) |
  |---|---|---|---|
  | fine ARI K 8 / 16 / 24 / 32 / 48 / 64 | 0.66 / 0.61 / 0.58 / 0.58 / 0.50 / 0.50 | 0.54 / 0.66 / 0.67 / 0.61 / 0.55 / 0.53 | 0.44 / 0.63 / **0.71** / 0.63 / 0.58 / 0.51 |
  | K\* (1-SE) | 16 | 24 | 24 |
  | states J ≥ 0.75, K 16 / 24 / 64 | 7.7 / 8.0 / 6.3 | 5.0 / 8.3 / 8.0 | 4.0 / **11.0** / 8.3 |
  | states J ≥ 0.6, K 64 | 23.7 | 19.0 | 13.7 |
  | windows in J ≥ 0.75 states, K24 | 25% | 40% | **51%** |
  | kinematic level: best n (ARI, pairs) | **10 (0.78, 12)** | 23 (0.64, 3) | 23 (0.67, 3) |
  | transition level: best n (ARI, pairs) | 3 (0.72, 24) | 13 (0.64, 6); 5 (0.62, 12) | 2 (0.68, 18) |
  | K64 seed 0: states with vertical share > 1/3 (usage); of those J ≥ 0.6 | 15 (–); 6 | 8 (13.6%); 3 | 11 (15.7%); 1 |

- Findings:
  1. **Fine states around K24 are more reproducible with world features**, more so without the median filter
     (ARI 0.58 → 0.67 → 0.71; stable states 8 → 11; 25% → 51% of windows in stable states). Differences at K24 are
     larger than the seed SE (~0.02–0.03), but this is one dev30 sweep, and K24 was not pre-specified.
  2. **The coarse kinematic hierarchy disappears**: no stable group count below ~20 (legacy: 10 groups at 0.78).
     The world-state emissions don't form a nested cluster structure; mechanism not checked.
  3. **No gain for vertical-dynamic states**: fewer such states at K64 and fewer reproducible ones (legacy 6, world
     3, no-median 1). Vertical dynamics enter only as a quantile-binned a_vert histogram; rare vertical bouts get
     few bins of their own.
  4. Dropping the 7-point median filter doesn't hurt and slightly helps (and makes the features
     orientation-invariant).
- Decision: not adopted. F2 trades the stable ~10-group level for a cleaner K≈24 vocabulary and doesn't help the
  vertical hypothesis. Candidate next steps (not run): (a) legacy features without median filter (isolates F4 from
  F2); (b) F3 rhythm/band-power features of a_vert, which target vertical bouts directly; (c) confirm on
  full-minus-dev30 before adopting anything; (d) session accuracy and η² for the variants.

## Iteration 4e — median filter, vertical rhythm features, hold-out check (2026-11-04)

Queued as one script (`~/ac-out/queue-f3.sh`, log `~/ac-out/queue-f3.log`; commit 3b864ff). Same HMM config and
halves as 4d.
1. **F4 alone:** legacy features with `--medfilt none` on dev30 (isolates the filter from the F2 feature change).
2. **F3 rhythm:** `--feature-set rhythm --medfilt none` = the 8 world features + log10 RMS of a_vert in 2–5 / 5–10 /
   10–20 / 20–40 Hz (4th-order Butterworth band-pass, zero phase, 1 s centred RMS); 8 quantile bins each.
3. **Hold-out:** full minus dev30 (`ac-windows --exclude-from ~/ac-out/dev30`: drops every full window inside the
   dev30 span of its part; ~185k windows). World/rhythm reuse the dev30 bin edges. K 16 / 24 / 64, 3 seeds.
   Run for legacy (baseline) and one winner.

**Selection rule, fixed before step 1 ran.** Primary: mean over the 3 K64 seeds of the number of reproducible vertical
states (half-model A states with vertical share > 1/3 and best-match Jaccard ≥ 0.6; `fine_clusters.py
--vertical-k 64`), the readout closest to the vertical-decline hypothesis. Variants within 0.5 of the best count as
tied; ties go to the higher mean fine ARI at K24. Candidates: legacy, legacy-nomed, world, world-nomed, rhythm. If
legacy wins, the runner-up is confirmed against it. Scores: `~/ac-out/selection-4e.json`.

### Results (queue 2026-11-04 14:09 → 11-05 08:30; hold-out vertical counts re-run after a fix, see below)

| variant (data) | fine ARI K 16 / 24 / 64 | stable states K16 / K64 (windows, K16) | kinematic best n (ARI ± SE, pairs) | transition best n | vertical states K64, mean (per seed) |
|---|---|---|---|---|---|
| legacy (dev30) | 0.61 / 0.58 / 0.50 | 7.7 / 6.3 (36%) | 10 (0.78 ± 0.04, 12) | 3 | **7.3** (9, 8, 5) |
| legacy, no median (dev30) | 0.51 / 0.44 / 0.43 | 6.3 / 4.0 (22%) | 10 (0.87 ± 0.02, 6) | 4 | 4.7 (6, 5, 3) |
| world (dev30) | 0.66 / 0.67 / 0.53 | 5.0 / 8.0 | 23 (0.64, 3) | 13 | 3.0 (3, 3, 3) |
| world, no median (dev30) | 0.63 / 0.71 / 0.51 | 4.0 / 8.3 | 23 (0.67, 3) | 2 | 2.0 (1, 4, 1) |
| rhythm (dev30) | 0.55 / 0.49 / 0.43 | 3.0 / 1.7 (24%) | 23 (0.51 ± 0.03, 3) | 2 | 2.7 (3, 3, 2) |
| legacy (hold-out, 185k) | 0.62 / 0.54 / 0.59 | 9.0 / **17.3** (45%) | 2 (degenerate, see 3); 5 (0.68), 11–12 (0.67) | 4 | **8.3** (9, 9, 7) |
| legacy, no median (hold-out) | 0.52 / 0.53 / 0.51 | 8.7 / 14.3 (32%) | 13 (0.76 ± 0.08, 3) | 2 | 6.7 (7, 7, 6) |

Selection (pre-registered rule): legacy 7.3 > legacy-nomed 4.7 > world 3.0 > rhythm 2.7 > world-nomed 2.0 → legacy
won, so the runner-up legacy-nomed was confirmed against it. Wall: dev30 sweeps 1:49 / 2:02; hold-out 7:04 / 7:23
(10 workers; 1.38 GB peak RSS per worker).

Findings:
1. **The legacy features stay best for the vertical readout, and that holds on held-out data**: 8.3 vs 6.7
   reproducible vertical states at K64, higher in every seed. Legacy's dev30 count (7.3) replicates on the
   hold-out (8.3), so it isn't a dev30 artefact.
2. **The median filter helps the legacy features** (vertical 7.3 vs 4.7 on dev30, 8.3 vs 6.7 hold-out; fine ARI
   higher at every K ≥ 16). This is the opposite of 4d, where dropping it slightly helped the world features. Keep it
   for legacy.
3. **Level-stability rule failure (not fixed):** on the legacy hold-out the "best" kinematic level is a degenerate
   2-group split (one state, ≤ 1.6% of windows, vs the rest), whose ARI is ~1 by construction. Excluding it,
   the ~11-group level reproduces at 0.67 (4 pairs), below full data (0.87) and dev30 (0.78). Proposed amendment:
   ignore levels whose smallest group holds < 2% of windows.
4. **Rhythm features did worst** on every readout (vertical 2.7; fine ARI ≤ 0.55; no coarse level). Adding 4
   band-power histograms to the 8 world features doesn't isolate vertical bouts. Possible reasons (not tested): 12 × 8
   bins dilute the CDF distance, and a 1 s context smears bout edges across the 0.3 s windows.
5. **More data → more stable fine states** (hold-out legacy K64: 17.3 stable states vs 6.3 on dev30; K\* by 1-SE
   = 64), as in the saturation run (C, finding 3). Fine vertical states need the full recordings, not dev30.
- Bug fixed during this step: `fine_clusters.py` assumed every window of a part is present, so it crashed on the
  hold-out (windows excluded). It now finds windows by start time; dev30 output is identical before and after.
- Not measured: session accuracy, η², bout ratio for these variants.

## Iteration 5 — fine-where-stable vocabulary (2026-11-05)

- Amendment (SPEC "degenerate levels", commit 13016eb): level stability skips levels with > 98% of windows in one
  group. First try, smallest group < 2%, rejected: it removed 381 of 394 kinematic levels on dev30 (rare states form
  small groups). Re-run on all earlier dirs (cached levels; numbers in earlier sections are pre-amendment):

  | data | kinematic best n (ARI, pairs) | kinematic n\* | transition best / n\* |
  |---|---|---|---|
  | dev30 legacy | 10 (0.78, 12) | 13 | 3 / 3 |
  | full 0.125 / 0.25 / 0.5 | 8 / 11 / 11 | 9 / 12 / 11 | 2 / 3 / 2 |
  | full 1 | 3 (0.87, 4 pairs); 11 (0.87, 9) | 16 | 2 / 12 |
  | hold-out legacy | 14 (0.80, 7) | 14 | 4 / 4 |

  The ~11–14-group kinematic level stands on full and hold-out data; the 1-SE pick remains noisy (low pair counts).
- Run (SPEC D, rule fixed before fitting): `~/ac-out/queue-vocab.sh`, log `~/ac-out/queue-vocab.log`, started
  2026-11-05. Full data, legacy features, K 64 / 80 / 96 × 3 seeds, then level stability, `fine_clusters.py
  --vertical-k 96`, `scripts/vocabulary.py`. Smoke on dev30 K64 only: V = 28 vocabulary states, 7 vertical (8.9% of
  windows).
- Result (finished 2026-11-06, 31:53 wall at 10 workers; fits 16–53 CPU-h per K96 pair):
  - Fine ARI is flat: K64 / 80 / 96 = 0.53 / 0.52 / 0.51 (SE 0.02–0.03); 1-SE K\* = 96, best 64. Fine K is not
    identified by agreement.
  - States at J ≥ 0.6: 22.7 / 34.0 / 38.7; at J ≥ 0.75: 10.7 / 18.7 / 18.3. The strictly stable count plateaus at
    ~18 from K80. Only ~11–13% of windows sit in J ≥ 0.75 states.
  - Vertical states (share > 1/3, J ≥ 0.6) at K96: 11, 9, 14 per seed (mean 11.3, vs hold-out K64 8.3).
  - Level stability on these models: kinematic n\* = 16 (ARI 0.93 ± 0.01, 4 pairs); 12–16 groups all ≥ 0.86 with
    4–6 pairs; 11 = 0.73 (8 pairs). Transition n\* = 4 (0.88, 9 pairs). The 11–16 mid-level agrees with saturation
    and hold-out.
  - Vocabulary (rule D): K_v = 96, model n_states96_seed2. V = 45 states (51 merged into them), 14 vertical,
    covering 10.1% of windows. The vertical states are rare (0.1–2.4% each), mostly single unmerged K96 states
    with high J (0.64–0.95). Several have pitch < 0 (head-down tilt). The two highest-energy ones (v31, v43;
    dyn RMS ≈ 0.68 g, vertical share 0.50–0.57) are the obvious candidates for jumps or rears; this needs video.
  - Caveat: the vocabulary is half-model A only. Its states' J values come from the A/B match, so V is itself a
    split-half quantity, not a third replication.

## Iteration 4f — wireless board orientation confirmed (2026-11-06)

Source: lab slides "10/6/2025" (annotated photos, wired/wireless × OF-SB/3D arena; a "corrected for fiber" version;
a hand sketch). Recording setup used here: wireless, 3D arena.
- **Board 1 photo (identical in both slide versions):** board upright on the head; +x into the head (forward-down),
  +z back-up, +y toward the animal's right. Right-handed check: x = ventral, z = posterior ⇒ y = right. ✓
- **Data agree on the axes and the x sign:** mean gravity direction (specific force, points up) on −x (−0.56…−0.83)
  ⇒ +x ventral; ~0 on y over hours while tilt moves gravity in the x–z plane ⇒ y lateral, z AP; gyro y (pitch) has the
  largest SD.
- **Sign of z from data: inconclusive.** Horizontal acceleration along z vs video centroid speed change gives small,
  lag-dependent correlations (−0.04…−0.18 at lag 0, +0.02…+0.14 one to two windows earlier; y ≈ 0 at all lags, which
  does confirm z as AP). Head-leads-body timing and the 0.5 Hz high-pass make this test ambiguous. z sign rests on the
  photo.
- **Board 5 annotations conflict:** x+ up in the corrected slide, y+ toward the body in the original; both disagree
  with the data. Boards 1 and 5 are the same hardware (different units, user 2026-11-06), so this is an annotation
  error, not a different mounting; board 1's annotation is used.
- **Wired (left column of the slides; no wired recordings to check):** OF/SB photo, same in all versions: board
  upright on the side of the head, +x back along the body, +z up, +y toward the camera = animal's right; right-handed
  check passes ⇒ x = AP (+x posterior), z = DV (+z dorsal), y = lateral (+y right). MATLAB WiredTJT comments (y = DV)
  disagree. Wired 3D arena: board mounted flatter, annotations differ between slide versions (y+ along the body in
  two; x/y swapped in the third; the hand sketch has +z up) → unresolved; may need its own axis-map entry.
- Side finding: centroid speed has tracking jumps (p99 up to 6,500 px/s, max 30,000 px/s in open-arena parts). With
  those, IMU movement vs speed has Pearson r ≈ 0; rank correlation 0.19–0.61 peaking at lag 0, so **IMU–video sync is
  fine** but speed needs outlier removal before use (η² and bout metrics so far used raw speed).
- `axes.py`: wireless = AP z (+z posterior), DV x (+x ventral), lateral y (+y right), confirmed. Wired still from MATLAB
  comments. No recomputation needed: world features use only the lateral axis index (unchanged, y); signs only flip
  the sign of w_pitch/w_roll (positive w_pitch = rotation about +y = nose-up with +y right).
- **What the legacy wireless features measure, given this mapping:** −x_GA = cosine of head tilt from upright
  (not AP pitch); −z raw = AP gravity + AP acceleration, i.e. head pitch (+ = nose-up) mixed with forward/back
  acceleration; −gyro z = rotation about the AP axis = **roll rate, not yaw**; log‖BA‖ = movement. MATLAB's intended
  set (pitch, DV acceleration, yaw) isn't what's computed for this board.

## Iteration 4g — wired 3D-arena board orientation (2026-11-09)

Source: WEAR sensor "Orientation of Axes" v1.1 (Champalimaud; printed copy with the lab's handwritten notes) and the
user's description of the wired 3D-arena mounting.
- **Datasheet, wired board (Fig. 2-1):** +z out of the MPU-9250 chip face; +y in the board plane toward the Omnetics
  connector; +x in-plane, right-handed. Fig. 2-2 (magnetometer: +x toward the connector) agrees, by the usual
  MPU-9250 swap.
- **Mounting (user, 2026-11-09):** board in the frontal plane, chip facing the snout, connector up ⇒ **z = AP
  (+z anterior), y = DV (+y dorsal), x = lateral (+x left)**. Right-handed check: y × z = x ⇒ dorsal × anterior =
  left ✓.
- **Handwritten notes:** their rows are AP / DV / ML. Jonathan's wireless column (Z, X, Y) matches the confirmed
  wireless map. Zirong's wired column (X, Y, Z, with "?") agrees on DV = y only. Its signs ("wired x ↔ wireless −z",
  then "−y") don't form a right-handed set; superseded by the user's description.
- **Legacy Wired3D features under this map** (MATLAB flips acc y): y_GA = −cos(tilt from upright); z raw = AP
  gravity + AP acceleration (+ = nose-up); gz = rotation about AP = **roll rate**; log‖BA‖ = movement. So these are
  the same quantities as the wireless legacy set, with the tilt term's sign flipped. That matters for the fixed
  hardHist edges if wired and wireless data are ever mixed.
- `axes.py`: new `ARENA_AXIS_MAPS[("wired", "3d")]` and `axis_map(connection, arena)`; world features use it for the
  lateral axis (wired 3D: x; was y). The existing wired OF/SB entry is unchanged. A test checks that every map is
  right-handed. Nothing recomputed: all data so far are wireless. Unconfirmed until a wired recording is checked:
  mean y ≈ +1 g; rearing moves gravity onto +z; the x mean stays ≈ 0.

## Iteration 4h — board axes across all recordings on the NAS (2026-11-17, lab PC)

`scripts/inventory_recordings.py`, read-only, over every `Harp-Motion*.bin` on the lab NAS (1,860 files, 40 duplicates).
Per file, 8 slices × 0.5 MB spread over the recording; per-second unit gravity vectors. Posture rotates gravity within
the sagittal plane, so the **lateral axis = eigenvector of the smallest eigenvalue of the gravity second-moment
matrix** (purity 0.91–1.0 on checked files). A mean-gravity "largest axis" rule failed: head tilt in the first
minutes sends gravity onto ±z in ~10% of wireless recordings.
- 3D-arena behavior + chemogenetic cohorts: lateral = y in 1,271 of 1,308 unique recordings, the confirmed wireless
  layout; mouse 021125_20 all 7 parts y (tilt −17° to +6°). Mean sagittal tilt changes by tens of degrees between
  sessions of the same mouse (MitoPark cohorts included), so mounting angle and/or mean head pitch differ by session.
- Miniscope cohorts (`ucla_*`): lateral = z in many sessions (062926_f1: 25 of 33), y in others, i.e. the board is
  rotated 90° on miniscope heads and the mounting changes between sessions.
- Wired evidence: `X:\Dexterity\pilot pasta + lever training` (mice 120625_1, _2; 16 recordings) shows lateral x,
  up +y, as predicted for the wired 3D-arena map (4g). Not 3D-arena data, so 4g stays unconfirmed for that arena.
- Consequence: legacy features (−x_GA, −z, −gyro z) assume one mounting. Session-to-session tilt and rotated
  miniscope mounts change them without any change in behaviour, a confound for the longitudinal MitoPark comparison
  (8 MitoPark + 5 control mice, weeks 6/8–25, ~890 h). Options: gravity-referenced world features (4d) or a
  per-recording axis map from this analysis; to be decided before the MitoPark fits.

## Compute — faster HMM fits on the lab PC (2026-11-17)

- 73% of an hmm_windows fit is hmmlearn's log-space forward-backward (C, single-threaded). Its "scaling"
  implementation is 2.4–3.4× faster per EM iteration, but on the full data it underflowed; an exact per-frame
  normalisation (`hmm_scaling.py`) fixes that and gives the log implementation's result (ARI 1.0, same iterations,
  log-likelihood equal to ~1e-9 relative; BENCHMARKS "log vs scaling"). Now the default.
- With ~24 single-threaded workers on 32 threads (vega: 10 on 12), a stability sweep should run several times
  faster than on vega. Estimate, not measured: the K64/80/96 vocabulary run (18 half-model fits, 31:53 h wall on vega)
  would take about 8 h, its slowest fit, since all 18 fit at once.
- GPU (A4500, visible in the container) deferred: no gain is guaranteed, it needs a JAX port, a GPU image and its own
  validation. Revisit when a fit is too slow on CPU, most likely the shared MitoPark vocabulary at K ≥ 64 (the
  MitoPark cohorts are ~47× the 19 h of mouse 021125_20; even a 30-min-per-session sample is ~6×).

## Iteration 4i — mounting normalisation test (opened 2026-11-17, rule fixed before any fit)

Facts: the IMU board is removed between sessions, but its mount is cemented to the skull (user), so mounting should
be ~fixed per animal and differ between animals. Inventory (4h): each mouse's mean sagittal gravity angle in
wildtype round 1 predicts round 2 (r = 0.82, 14 mice); SD across mice 19° (−52° to +29°). MitoPark cohort 1: two
MitoPark mice average +31°, controls ~0°, so mounting (or posture) is confounded with genotype there.

Test (wildtype_031325, 18 mice, ~290 h, arenas 3D L/M/H, open, restricted). Variants of the window features:
`legacy` (device frame, as now); `legacy-animal` (each mouse's raw acc/gyro rotated by the minimal rotation taking
its mean gravity onto the cohort mean, one rotation per mouse); `legacy-recording` (same per recording; expected to
remove real posture, a sensitivity check); `world` (gravity-referenced, mounting-invariant by construction).
Readouts:
- F: leave-one-animal-out (LOAO) arena classification from 30 s chunks of mean window histograms (no clustering),
  balanced accuracy over 5 arenas (chance 0.2), mean ± SE over the 18 held-out mice.
- V: the same from 30 s chunk usage (CLR) of one HMM vocabulary per variant (hmm_windows K24 κ100, scaling, 2 inits,
  fitted on a random 25% of 5-min blocks of all mice).
- A: animal-split reproducibility: HMM fitted on 9 mice vs the other 9 (3 random splits), ARI on all windows.
Rule: adopt `legacy-animal` over `legacy` if it raises F and V by more than 1 SE each and doesn't lower A by more than
1 SE. `world` is compared the same way. Confirm the choice on wildtype round 2 (wildtype_062425) before MitoPark.

### Results (2026-11-18 night; lab PC; `scripts/mounting_test.py`, BENCHMARKS "mounting test")

Per-animal rotation angles to the cohort mean gravity: median 14°, max 43.5° (round 1). Chance = 0.2.

| variant | round 1 (18 mice): F / V / A | round 2 (13 mice): F / V / A |
|---|---|---|
| legacy | 0.283 ± 0.011 / 0.315 ± 0.027 / 0.572 ± 0.029 | 0.284 ± 0.017 / 0.303 ± 0.018 / 0.578 ± 0.032 |
| legacy-animal | 0.291 / 0.332 / 0.607 | 0.313 / 0.327 / 0.529 |
| legacy-recording | 0.296 / 0.282 / 0.609 | 0.306 / 0.307 / 0.545 |
| world | 0.286 / 0.248 / 0.358 | 0.383 / 0.317 / 0.526 |

Paired differences vs legacy (diff ± SE): legacy-animal F +0.008 ± 0.011 / +0.029 ± 0.011, V +0.017 ± 0.014 /
+0.024 ± 0.014, A +0.035 / −0.049 (base SE 0.029 / 0.032).
- **Decision (rule as registered): no variant passes in either round; legacy features stay.** legacy-animal fails
  F in round 1 and A in round 2. world fails V and A in round 1 (A 0.36 vs 0.57) although its round-2 F is highest.
- Read: per-animal alignment helps cross-animal arena classification a little and consistently (F and V up in both
  rounds), but not by more than the noise, and its effect on cross-animal reproducibility flips sign between
  rounds. Mounting offsets are not the main limit on generalising across animals at this resolution (all variants
  0.25–0.38 vs chance 0.2). Per-recording alignment (removes posture too) is no better.
- Data caveats: round 1 was decoded before the discover fixes (fccc3a7): 2 Harp logs counted twice, 4 parts of
  022825_22 without an arena (left out of F/V). Round 2 used them (3 copied logs skipped); mouse 011725_7 ("found
  dead" folder, one session) not included. Round 2 alone fails the rule, so the decision doesn't depend on round 1.
- MitoPark note: two cohort-1 MitoPark mice average +31° vs controls ~0°. Whether that is mounting or posture can't
  be told from means; if alignment is revisited, take each animal's reference from its earliest weeks.

## Session drift (handoff item 5; 2026-11-18, `scripts/session_drift.py`)

Wildtype round 1 (18 mice, 74 recordings ≥ 60 min; round-1 legacy vocabulary K24): early (first third) vs late (last
third) 30 s chunks, leave-one-session-out logistic classification: balanced accuracy **0.664** vs null p95 0.502
(p ≤ 0.01, 100 permutations). Share of still windows (|BA| < 0.05 g) by 10 min of session time: 0.14 (0–10 min),
0.23 (20), 0.30 (40–50), 0.41 (100), 0.45 (150–160), 0.53 (190–210), ~0.5–0.58 at 4 h.
- Behaviour drifts the same way in every session: mice rest more and more as a session goes on (still share
  ~4× from the first 10 min to 3–4 h). This explains why whole-session accuracy dropped vs dev30's middle 30 min
  (iteration 2): whole sessions mix an active start with a rest-dominated end.
- Mouse 021125_20 (vega's full-data HMM K24 half-model; 5 sessions >= 60 min): early vs late 0.675 vs null p95 0.525 (p <= 0.01). Its still share is 0.02-0.04 for the first 90 min, then rest comes in bouts (0.14-0.39 in later 10-min bins): same direction, different timing per animal.
- Consequence for MitoPark (2 h sessions): compare matched time windows (e.g. the first 30–60 min of each session) or
  model time-in-session; otherwise session length and activity decline confound week and genotype effects.

## Cross-animal level stability (2026-11-18, `scripts/animal_split_levels.py` + `ac-level-stability`)

Wildtype round 1 re-decoded with the fixed discover (`wt1c`, 18 mice, legacy features, the 4i choice). Iteration 3's
split-half protocol with disjoint animal halves (9 vs 9 mice, 3 seeded splits; each half fitted on 25% of its 5-min
blocks); hmm_windows K 16 / 24 / 32, 2 inits, scaling (no log-space fallbacks needed). Both half-models label all
windows of all 18 mice.

| level | most reproducible n (ARI ± SE, pairs) | per K = 16 / 24 / 32: best n | within mouse 021125_20 (iteration 5) |
|---|---|---|---|
| fine states | — | ARI 0.61 / 0.56 / 0.51 | 0.75 / 0.69 / 0.59 (same K, full data, iteration 3 C) |
| kinematic groups | 16 (0.76 ± 0.04, 3); 12–15: 0.60–0.66 (6–8 pairs) | 14 / 16 / 17 | 11–16 at 0.86–0.93 |
| transition groups | 2 (0.68 ± 0.08, 9) | 2 / 2 / 4 | 2–4 at 0.78–0.88 |

- **The level structure generalises across animals:** vocabularies fitted on different mice agree best at ~14–17
  kinematic groups and at the slow/fast transition split, the same levels found within one mouse, and these levels
  reproduce better than any fine vocabulary. Agreement is lower than within one animal (0.60–0.76 vs 0.86–0.93), as
  expected with individual differences and 9 mice × 25% of blocks per half.
- Consequence: report results at the ~15-group kinematic level (plus fine states with their per-state stability);
  for MitoPark, fit the shared vocabulary on many animals and check the level on held-out animals.

## Open
- Levels are stable across N (C): adopt two-level output (fine HMM states + ~10 kinematic / 3–4 transition groups),
  add within-group kinematics as readouts, and run a video review of the kinematic groups.
- Session accuracy drop with whole sessions: explained by within-session drift toward rest (Session drift, 2026-11-18).
- Video features (centroid speed, rotation) not yet added; ≥ 2 raters for review.
- Iteration 4 and 4b approved 2026-11-03 (F2 first; fine-where-stable vocabulary; pre-registered vertical index).
- Axes: wired 3D-arena mounting from datasheet + description (4g); wired maps not checked against 3D-arena data (4h:
  dexterity-pilot recordings fit the predicted wired layout). Mounting varies by session (4h): decide how features
  handle it before the MitoPark fits.
- Centroid speed: tracker jumps removed (`tracking.clean_track`, 2026-11-17; BENCHMARKS "centroid-speed cleanup");
  η² of every saved run is 3–15× higher with the cleaned track (e.g. full HMM K24 0.021 → 0.074). Re-read
  external-validity conclusions that used the old η².
- hmm_windows K64 on mini5 seed 0 ends in a NaN startprob (both implementations; an emptied state). Fixed
  2026-11-18: emptied restarts are replaced by the next seed (SPEC MitoPark amendment 1).

## MitoPark cohort 2: wireless data loss follows the calendar (2026-11-18, genotype-blind)

The Wear device logs its link once a second (registers 44 TX retries, 55 RX quality, 45 battery, 43 temperature;
`ac-decode` keeps them as `qc_*.parquet` per part). Per-part medians over both MitoPark cohorts: TX retries were 0–1/s
from June 2025 to May 2026, ~12/s from 1 June 2026, ~18/s from mid-June and ~33/s from 9 July 2026, when parts with
40–75 retries/s and RX quality 0 lose up to a third of their 0.3 s windows. Every animal recorded on those days is
affected (the 021626 trio's last sessions on 9 July too); battery is not the cause (lossy July parts have the higher
battery). So cohort 2's late-week loss is an equipment/link change around 1 June and 9 July 2026, not an animal or
genotype effect; sessions with > 10% loss are dropped (SPEC "MitoPark longitudinal protocol", rule 1). Lab write-up:
work folder `reports/mitopark-qc-2026-11-18/README.md`.

## MitoPark: IMU off the animal (2026-11-18, genotype-blind; exclusion rule proposed, not yet adopted)

Found through the vocabulary bug (SPEC MitoPark amendment 2): in both designs one HMM state is entered only at the
start of one fitting stretch and never left, and labels exactly that stretch (1,001 windows). That session,
042425_2lc week 14 open arena (4 Aug 2025), has a still IMU for its whole length (dynamic RMS 0.001 g, gyro-y SD
0.03 °/s; 1st percentile over parts 0.017 g and 2.8 °/s) with gravity in a direction the head-mounted board doesn't
take (pitch −0.03; median 0.88, 1st percentile of session medians 0.36), while the video shows a moving mouse
(median centroid speed 20.5, all-window median 16.4). The board was not on the animal.

Scan of all 433 included sessions, minutes 0–30, window "still" = gyro-y SD < 1 °/s and dynamic RMS < 0.01 g:
- still with pitch < 0: 99th percentile 0.2% of windows. 042425_2lc wk14 open 100%; 021626_2_mitop wk8 3D high
  (recording `3d_arena_high_030926wk8`, the only one without the mouse prefix) 55%, still in ~half of every 5-min bin
  from minute 10 to 85; 021626_3_mitop wk16 3D high 8.4% (minutes 15–25, video moving); next 1.5%.
- still while the video speed is above the all-window median: 99th percentile 0.9%; the same three at 57% / 44% /
  10.5%, then 030926_f4 wk13 5.8% (pitch normal).
- No included recording has parts that overlap in time.
- Still windows with normal pitch and low video speed (e.g. 030926_f9 wk17, 25% still, speed 4.6) look like rest.

Proposed rule 1 addition (not adopted; needs approval): exclude a session when > 5% of its minutes 0–30 windows are
still with pitch < 0 (the gap is 1.5% → 8.4%), which drops those three sessions (one in the open arena, two in the
3D arena of the primary test), then refit both vocabularies without them, since the fitting sets contain their
stretches. Labels and readouts of the as-run vocabulary are in `ac-out/mitopark/analysis-A|B`; no statistics exist.

**Video check (2026-11-19; full write-up and figures: `reports/imu-off-2026-11-19/`).** Two of the three are real,
one is not:
- 021626_2_mitop wk8 3D: the board is visible in full-resolution overhead frames lying in a pit of the terrain from
  minute 11 (empty at minutes 5 and 10.5) to the end of the part (83 min); the IMU's orientation shifts twice, once
  with the mouse beside the board. The part is named `10min_1`. Part 2 is normal.
- 042425_2lc wk14 open: motionless, level board (ĝ_z −0.99, magnetometer flat) for 2 h while the mouse walks in every
  frame; no board on the arena floor, so the logged board was outside the arena.
- 021626_3_mitop wk16 3D: not board-off. 101 windows in pauses ≤ 1.2 s, nose down, between minutes 20.7 and 24.7; the
  "moving" video speed was tracker jitter on a static rod while the mouse was out of the overhead view. The 8.4% above
  used a different still definition and does not hold up (1.7% of windows on the 0.3 s grid).

`scripts/imu_off_scan.py` (all 581 sessions, per second): still runs ≥ 60 s occur in 22 sessions; 18 have *flat*
runs (board level, |ĝ_z| > 0.9, ĝ_x ≈ 0, magnetometer near-constant, either way up), which fits a board lying on a
surface rather than a resting head; non-flat still runs are ≤ 107 s. In 12 of the 18 the flat run starts just after
the length written in the part's folder name (e.g. `38min_1` → flat from 39.3 min, `26min_1_needs_cut_end` → 26.8):
the experimenters name parts by usable length, and the pipeline uses the whole recording. Revised proposal (not
adopted): cut parts at their named length, exclude sessions flat-still for > 50% of minutes 0–30, then the coverage
rule. In minutes 0–30 this drops 042425_2lc wk14, 021626_2_mitop wk8 and 030926_f4 wk13 3D (87% covered after the
cut), and keeps 021626_3_mitop wk16.

**Refit without the three flagged sessions (2026-11-19, sensitivity check; `ac-out/mitopark-imuoff/`, compared with
`scripts/mitopark_compare_runs.py`).** To separate the exclusion from refit noise, the original data were also
relabelled with the other models the vocabulary rule could have picked (`vocabulary.py --k-v/--model --write-to`,
`mitopark_analysis.py label --vocabulary`; `ac-out/mitopark-altvocab/`). Primary readout per session (3D high,
minutes 0–30), Spearman ρ against the as-run labels; per-animal slopes as in the stats step; slope change in
between-animal SDs:

| comparison | model | session ρ | vertical windows shared (Jaccard) | slope r | max slope change |
|---|---|---|---|---|---|
| A refit | K96 seed 2 (same as run) | 0.99 | 0.87 | 0.98 common sessions, 0.77 own | 2.2 SD (wk8 dropped) |
| A same data | K96 seed 0 / seed 1 | 0.78 / 0.81 | 0.61 / 0.78 | 0.96 / 0.94 | 0.8 / 1.2 SD |
| B refit | K96 seed 0 (K_v tie broken) | 0.22 | 0.21 | 0.24 common, 0.37 own | 2.7 SD |
| B refit, forced | K80 seed 1 (as run) | 0.84 | 0.61 | 0.86 common, 0.58 own | 2.7 SD |
| B same data | K96 seed 2 (other side of the tie) | 0.65 | 0.31 | 0.77 | 1.8 SD |
| B same data | K80 seed 0 / seed 2 | 0.78 / 0.54 | 0.37 / 0.37 | 0.72 / 0.80 | 3.0 / 2.0 SD |

- 021626_2_mitop wk8 (board in the pit) scores vertical share 0.56–0.64 under all 7 models that include it, 11–37× the
  session median and above every model's 99th percentile. It alone moves that animal's slope by 2.2 (A) and 2.7 (B) SD,
  steeper towards a decline over weeks. It has to go under any model.
- Design A: the same model is chosen after the refit and nothing else moves. Other seeds at K96 on the same data
  agree less (ρ ~0.8), but per-animal slopes stay close (r ≥ 0.94, ≤ 1.2 SD).
- Design B: K_v was a tie in the as-run vocabulary (K80 and K96 both 40.67 stable states; ties go to the smaller K);
  the refit breaks it to K96. Independently of any exclusion, the B readout depends on the model: another seed or
  the other side of the tie moves slopes by 1.8–3.0 SD and shares only 31–37% of the vertical windows. B's vertical
  states are rare (1–3% of windows) and several sit right at the 1/3 cut (vertical share 0.32–0.36).
- No statistics exist and the key is held, so an amendment is still blind. Options (the user's call): average the
  readout over the seeds at K_v; a model-free readout (share of windows whose own dynamic acceleration is > 1/3
  vertical); or keep it and report the seed sensitivity.

## Literature-derived state checks (2026-11-19, genotype-blind; `scripts/state_checks.py`, `ac-out/state-checks/`)

From LITERATURE.md §6.4 (items 1, 4, 7). Included sessions, minutes 0–30, 13 animals; no genotype read.

**Boundaries (keypoint-MoSeq's changepoint check, video centroid as the independent signal; 2.54M window boundaries).**
- Model states change at 140–144 per minute, i.e. at ~70% of window boundaries (median run 1 window = 0.3 s). The same
  model's emission-only argmax changes at 144–150 per minute: the transition model removes only ~3% of the changes.
- The change in centroid velocity is larger at state transitions than at boundaries inside a state, but only slightly:
  mean percentile 0.56 (null 0.5; every animal 0.54–0.60) for model states, vocabulary and emission-only alike;
  kinematic level (median run 4 windows) 0.59–0.60. An IMU-only baseline (largest feature jumps, same count) scores
  0.58 vs 0.62 for model states (session-stratified).
- Frame-level profile: transitions sit in movement-rich stretches (change score z +0.12 at ±1.5 s, within-state ~0),
  with a peak at the boundary of only +0.04 SD for model states and +0.08–0.10 SD for the kinematic level, 33–67 ms
  after the boundary.
- So most fine-state changes are window-to-window flicker, not body-movement transitions. Centroid sees whole-body
  translation only: head-only transitions are invisible, so this is a lower bound.

**Likelihood QC flag (per window, log Σ π_k N(z|μ_k,Σ_k); share of windows below the fit windows' 1st percentile).**
Reference = pooled model refitted without the 3 flagged sessions (mitopark-imuoff B):
- 042425_2lc wk14: 100% of windows, every minute. 021626_2_mitop wk8: ~1% until minute 10, then 0.55–1.00 from
  minute 11 (the video's board-in-pit time). 021626_3_mitop wk16 (video: board on): ≤ 0.06 per minute, not flagged.
  The cohort-1-only model (design A) flags wk16 minutes 17–25: use a pooled reference.
- The session mean log-likelihood is not usable: under this model wk8's mean is *higher* than typical (flat-still
  windows get extreme densities). The share below threshold is.
- Three sessions not caught by the IMU-off scan (no still or flat runs) score 0.14–0.19 (next highest 0.07):
  042025_2mp wk20 3D (minutes 17–21, 30–37 at 0.4–0.97), 042025_2mp wk21 open (minutes 15–27), 030926_f9 wk17 3D
  (minutes 13–21, 30–32, PCA residual raised). Cause unknown; needs a video look. The flag cannot tell artefact from
  genuinely unusual behaviour, so it points to sessions for review and must not be an exclusion rule by itself.

**Animal concentration and dwell.** 4–7 of 42–50 vocabulary states have > 50% of their (count-normalised) usage in one
animal; all are small (0.04–0.7% of windows). Mostly 030926_f10 (states present from week 6–7 in 4–13 weeks: animal-
specific) and 042025_2mp (design A vocab 12: only from week 19, 3 weeks, mean run 5.6 s, matching the wk20/21 flags).
Dwell times: P(run = 1 window) 1.03–1.09× geometric, CV 1.14–1.36× geometric: heavier tails, no strong case for a
semi-Markov model.

**Built into the pipeline (2026-11-19).** (1) `ac-qc-likelihood` (`qc.py`): the likelihood flag as a stage. Low
window = below the reference model's fit 1st percentile; session flagged at a low share >= 0.10 (minutes 0-30, windows
not in the fit) or >= 3 consecutive minutes with >= 50% low (a single such minute occurs in 12 of 581 normal sessions,
so one minute is not enough). Run on all 581 MitoPark sessions with the pooled imuoff-B model
(`ac-out/state-checks/qc-stage-imuoff-B/`): 18 flagged. The 5 included ones are exactly the script's (042425_2lc wk14,
021626_2_mitop wk8 from minute 11, 042025_2mp wk20/wk21, 030926_f9 wk17). The other 13 were already excluded: 11 drug
sessions, all post-injection (L-DOPA and saline: atypical behaviour, a reminder that the flag is not an exclusion rule);
030926_m1 wk7 (81% coverage, flagged from minute 17); 021626_3_mitop large open field wk18 (`board_axes`). Noticed: the
recording `030926_m1_3d_arena_h_072926_wk25_saline` sits in 030926_f6's folder (naming or filing slip; drug session,
not used yet). (2) `evaluate()` reports `boundaries` (`metrics.boundary_alignment`, video centroid velocity change at
label changes; `pct_state` in the bench summary line as `bnd=`). (3) `scripts/vocabulary.py` writes per-state
`concentration`/`top_animal` and `n_concentrated` for multi-animal data (reported only).

**Video check of the three new flags (2026-11-19; `reports/qc-flags-2026-11-19/`).** 042025_2mp wk20 and wk21 and
030926_f9 wk17: in every flagged stretch the mouse lies still and curled up (arena corner or terrain pit), head tucked,
board on the head. The IMU is not still (dynamic acceleration 0.01–0.04 g) and gravity stays in the head-mounted
range, but shifts from the board's x axis toward z/y (ĝ_x −0.08 to −0.34 vs −0.5 to −0.8 otherwise). Real behaviour
(long rests in an unusual head posture), not a sensor fault: these sessions stay in. The flag picks up atypical
behaviour as well as artefacts; the IMU-off scan's flat-still test tells them apart.

## κ (stickiness) sweep on dev30 (2026-11-20; `ac-out/kappa-dev30/`, run.sh → summary.txt, results.csv)

Keypoint-MoSeq tunes its stickiness to a target bout length (LITERATURE.md §6). Here: HMM K24 and K64, κ 1e2–1e5
(Dirichlet diagonal), 3 seeds, n_init 4, split halves (300 s blocks) on wildtype dev30 (021125_20, 41,762 windows;
inputs linked from vega's copy); `evaluate()` on each half-model's labels. Mean over seeds:

| K | κ | split-half ARI | mean bout (s) | transitions/min | boundary pct_state | pct_session | η² speed | session acc |
|---|---|---|---|---|---|---|---|---|
| 24 | 1e2 | 0.58 ± 0.04 | 0.58 | 104 | 0.562 | 0.577 | 0.135 | 0.45 |
| 24 | 1e3 | 0.55 ± 0.03 | 0.62 | 96 | 0.563 | 0.576 | 0.129 | 0.45 |
| 24 | 1e4 | 0.56 ± 0.07 | 0.70 | 86 | 0.559 | 0.571 | 0.116 | 0.42 |
| 24 | 1e5 | 0.58 ± 0.05 | 0.81 | 74 | 0.558 | 0.571 | 0.124 | 0.43 |
| 64 | 1e2 | 0.50 ± 0.01 | 0.44 | 136 | 0.549 | 0.597 | 0.152 | 0.47 |
| 64 | 1e3 | 0.49 ± 0.02 | 0.47 | 127 | 0.549 | 0.586 | 0.158 | 0.49 |
| 64 | 1e4 | 0.50 ± 0.01 | 0.52 | 114 | 0.547 | 0.576 | 0.167 | 0.49 |
| 64 | 1e5 | 0.45 ± 0.07 | 0.61 | 99 | 0.544 | 0.562 | 0.163 | 0.47 |

Read: a 1000× stronger prior lengthens bouts by only ~40% (to < 1 s) and cuts transitions by ~30%. It doesn't make
fits more reproducible, the extra transitions it removes are not the ones the video disagrees with (boundary
alignment flat or slightly lower), and session information doesn't improve. The flicker comes from the emissions: with
diagonal Gaussians in ~tens of whitened PCA dimensions, one 300 ms window's log-likelihood ratios between states dwarf
any transition prior (log 1e-4 ≈ −9 nats). Stickiness is not the lever here; keep κ = 100 (no protocol change). If
smoother states are wanted, the candidates are on the emission side (tempered emissions, fewer dimensions, longer
or overlapping windows), not tested.

## Sensor-off detector (2026-12-25, genotype-blind; `src/accelcluster/sensor_off.py`, SPEC MitoPark amendment 3)

Goal (user): find and exclude data recorded while the board was off the animal, without a hand-made list. Developed on
per-second IMU summaries of every decoded part of both MitoPark cohorts and both wildtype rounds (1,442 h).

- **"Still and level" is not specific.** The November rule (gyro-y SD < 1 °/s, |ĝ_z| > 0.9, ≥ 60 s) also catches
  sleeping wildtype mice, which hold the head with the board level for 60–115 s at a time.
- **The gyroscope separates them.** 3-axis gyro SD per second: board on a surface ~0.11 °/s (noisy boards up to 0.55,
  e.g. 021626_2_mitop wk 8); resting mouse ~0.6–3 °/s. Three worn, deeply still mice in a normal head posture reach the
  noise floor for 31, 31 and 137 s (smoothed), hence the level condition for the short tiers.
- **Rule:** see the module docstring (three tiers, then growth, merging, 30 s padding).
- **Result:** 41 parts with events. Largest unflagged runs are ends of parts, just under the minimum duration.
- **Independent checks** (neither is used by the rule): (1) the events mostly start within ~2 min after the usable
  length written in the part's folder name (10 → 10.3 min, 38 → 38.8, 198 → 198.0; 011625_4 "only 8mins with
  accelerometer ON" → 7.6); (2) the video centroid moves (> 30 px/s) in a median ~40% of the windows inside events,
  against 0% (p95 9%) in worn rests ≥ 45 s.
- **Limits:** the thresholds were set on all four datasets, so there is no untouched test set; the check on new data is
  the next cohort. A removal without a still period (board carried around) is not detected. A board resting on its
  edge is called only after 5 min.
- Event list: work folder `reports/sensor-off-2026-12-25/events_all_cohorts.csv`. Rebuilt windows without these
  periods: `ac-out/mp1|mp2/legacy-boardon/`; sessions and fitting sets: `ac-out/mitopark-boardon/`.

## Model-free vertical measure, and what the models' "vertical" states are (2026-12-25, genotype-blind)

Why: design B's primary readout (share of windows in vertical vocabulary states) depends on the model. Code:
`src/accelcluster/vertical.py`, `scripts/vertical_measure.py` (readouts, validation; criteria in its docstring, fixed
before the first run), `scripts/vertical_model_check.py`. Data: 206 included 3D sessions, minutes 0–30, 13 animals,
board-off periods removed. Outputs: `ac-out/mitopark-boardon/vertical/`.

| readout | split-half (within animal) | worst session ρ / slope r over thresholds | ρ with A's models | ρ with B's |
|---|---|---|---|---|
| vertical_time (own power > 1/2 along gravity) | 0.89 (0.88) | 0.54 / 0.50 | 0.27 | 0.22 |
| vertical_given_moving | 0.91 (0.90) | 0.81 / 0.72 | 0.29 | 0.21 |
| vertical_energy | 0.95 (0.93) | no threshold | 0.32 | 0.10 |
| nose_up_time (> 45°; added after the first run) | 0.98 (0.95) | 0.99 / 0.93 | 0.65 | −0.18 |
| nose_down_time (< −45°; added after the first run) | 0.99 (0.99) | 0.94 / 0.99 | −0.33 | 0.52 |
| the models among themselves | | | 0.81 | 0.69 |

1. **No readout meets the agreement criterion** (≥ the models' agreement among themselves), because the models' vertical
   states are not mainly vertical movement. Only 9–20% of their windows move mostly vertically (1.5–1.8% elsewhere),
   and they contain 20–36% of all such windows. A state is called vertical by its *summed* power, and the top 10% of
   its windows carry 35–45% of it.
2. **They are head postures, and A and B picked opposite ones.** Tilted > 45° nose up: 64–88% of the windows in A's
   vertical states, 13–36% in B's (all windows: 16%). Nose down: 10–29% in A's, 39–52% in B's (all windows: 4%). So "robust = holds in
   A and in B" would compare different behaviours.
3. **Nose up is rearing and climbing.** Side cameras, 021626_2_mitop week 8, the five most nose-up moments: at walls or on
   the side of columns wherever visible; the five most nose-down: heading down, tail up (`reports/vertical-measure-2026-12-25/`).
   Ten frames of one session: enough for the sign of z (4f left it to the photo), not a validation of the behaviour.
4. Limit: nose elevation includes each animal's mounting offset (cemented, so constant within an animal): slopes over
   weeks are comparable, levels between animals less so.

Correction: "IMU off the animal" above and its report call 021626_3_mitop week 16's pauses (ĝ_z −0.92) nose *down*. By
the board map and this video they are nose *up*. The conclusion (board on the head, session stays) is unchanged.

**Superseded the same evening** ("Vertical measure, second look" below): nose_up_time / nose_down_time were not levelled per animal
and are gone from the code. Original text: changing the primary readout is the user's decision. Suggestion: nose_up_time
as the primary readout, model-free, the same definition in both cohorts.

## Pipeline completed: ac-clips, ac-run (2026-12-25)

Checks: (1) mini5 from raw to results and clips in 22 s; histograms, windows and HMM K24 labels identical to November's
(ARI 1.0); a second run skips everything (2 s). (2) Frozen design-A model on all of 042425_1lc (1,005,262 windows,
board-off windows dropped): states, kinematic and transition groups equal to `mitopark/analysis-A` in every window.
(3) `tests/test_pipeline.py`: synthetic raw recordings, two animals, one session with the board off.

Fixed on the way: `ac-cluster` accepts a cohort; a part with no windows left no longer breaks labelling; a repeated
`ac-decode` keeps its sample counts and redoes a log whose size changed; time in session counts from the part's first
sample instead of its first kept window (≤ 2.1 s in included MitoPark sessions; 2 drug sessions were off by 135 and 212 s);
`ac-results --model` maps groups by model state, so a frozen model's groups work on new animals.

## Vertical measure, second look: up and down, levelled per animal, video check (2026-12-25 evening, genotype-blind)

User: all vertical behaviours count (peering down too), and the measure shouldn't be phrased as "nose up", since the
accelerometer broadly tracks the body. Changes in `vertical.py`: `pitched_up_time`, `pitched_down_time`, `pitched_time`
(either), and `vertical_time` = pitched up, pitched down or moving vertically. The old movement-only `vertical_time` is now
`vertical_move_time`. Same 206 sessions and criteria as above.

1. **Pitch must be levelled per animal; the first version wasn't.** Median pitch while moving differs by up to 64° between
   animals and is almost the same for an animal in both arenas (r 0.95–0.97): board angle, mostly. Unlevelled, time > 30° up
   ran from 1% to 61% across animals; levelled, 4–13%. Weekly slopes of `pitched_time` with and without levelling don't
   agree (r = −0.51; `vertical_time` −0.33), because each animal's cutoff sat at a different real angle. So the first
   version's readouts and its "16% up, 4% down" are not usable. Levelled (> 45°): 3.2% up, 9.6% down.
   Level = median gravity while walking on the flat floor, one rotation per animal over all weeks.
2. **Validation (levelled).**

| readout | median | split-half (within animal) | worst session ρ / slope r, 35–55° | ρ with A's / B's models | ρ with moving time |
|---|---|---|---|---|---|
| vertical_time | 0.130 | 0.96 (0.95) | 0.93 / 0.87 | 0.30 / 0.20 | 0.28 |
| pitched_time | 0.118 | 0.96 (0.95) | 0.95 / 0.89 | 0.27 / 0.18 | 0.31 |
| pitched_up_time | 0.023 | 0.95 (0.94) | 0.95 / 0.97 | 0.36 / 0.05 | 0.22 |
| pitched_down_time | 0.081 | 0.97 (0.95) | 0.95 / 0.92 | 0.09 / 0.09 | 0.32 |
| vertical_move_time | 0.019 | 0.89 (0.88) | 0.54 / 0.50 | 0.27 / 0.22 | 0.00 |

   Reliability and threshold criteria pass for the four pitch readouts; agreement with the models still fails (models
   among themselves 0.81 / 0.69), as before.
3. **Video, 11 animals, blind.** One 3D part per animal; up to 4 moments per class (levelled up / level / down), shuffled;
   Claude rated body and head from side-camera crops before opening the key. 92 rated, 82 with a clear head.
   - Agreement with the seen head direction: levelled 80%, unlevelled 52%, levelled by the nearest flat session only
     45%. Up and down were never swapped. Per animal 43–100% (1–11 moments each).
   - **Pitched up: the body was reared or climbing in 18 of 26**, level in 7, unclear in 1; the head was up in 21 of 25.
   - **Pitched down: the head was down in 26 of 28, the body in only 6 of 29.** The rest peer over an edge, sniff the floor
     or groom with the body level. So "tracks the body" holds for up, not for down.
   - Limits: one rater, who isn't a behaviour expert; moments were drawn by levelled class, which favours the levelled
     version in the comparison; these are not prevalence estimates. 9 of 29 "level" moments looked head-down.
   - Files: `reports/vertical-measure-2026-12-25/` (`levelled_pitch_examples.png`, crops, key, ratings).
4. **Open: slow drift.** An animal's level reference from early and late weeks differs by 7–29° (median 14°), more than one
   session's scatter (8°). Posture or board, can't tell. Slopes with the animal's level and with the nearest flat
   session's agree only at r = 0.50 (`vertical_time`), 0.60 (up), 0.50 (down). The session-level version fits the video
   worse, so the animal level is the default, and a trend should be reported under both.
5. **The models still picked opposite directions** after levelling (`vertical_model_check.py`): > 45° up in 33–50% of A's
   vertical-state windows and 6–24% of B's; down 9–19% in A's, 36–48% in B's.

Wording: "pitched up / pitched down", "vertical posture", with "measured at the head" in the methods. Precedent:
LITERATURE §7. Not adopted as primary readout: that is the analysis-design step.

## Where the tilt drift comes from; unsupervised levelling (2026-12-25 night, genotype-blind)

User: normalisation and cutoffs must be unsupervised and explainable from the data (no reference posture, no tuning on
video); the connector is cemented, so tilt shouldn't shift within an animal. **The readout is on hold until the paper
outline.** The flat-floor walking level and the 45° cutoff of the section above are therefore not to be used (`vertical.py`
still has them). The video there was a check only: neither was fitted to it.

430 sessions, 13 animals, all windows (10.3 M). Scripts: work folder `ac-out/drift-dev/`. Tilt = angle of gravity in the
board's sagittal plane.

| possible source | test | result |
|---|---|---|
| accelerometer zero offset | sphere fit per session on quiet windows | offsets ≤ 0.06 g; correcting them leaves the between-session spread (3D: 8.1 → 7.9°) |
| board rotating on the skull | board-to-snout angle in side views, blind, 3 animals | 2 pairs in which the gyro method claimed 40° and 33°: video +4° [−3, 11] and +2° [−7, 10] (adjusted for tilt) |
| behaviour or posture within a session | first vs last quarter, board untouched | median change 10.9°, as large as between sessions (SD ~10°) |
| rest vs movement mix | tilt re-weighted to the same movement levels | spread 10.3 → 9.1°, trend unchanged: not the mix |
| **shape of the change over weeks** | start-to-end change per quantile | **10th percentile 6°, median 13°, 90th percentile 30°; the 90th moves the same way in 13 of 13 animals** |

- **Reading: the drift is behaviour, mainly how much and how far the animals pitch up.** A rotated board shifts every
  quantile equally. The cemented mount holds to about ±10° (the video's resolution) where tested. Shared by all animals, so
  age or habituation to the arena are candidates, not separable here. Direction left out on purpose (blinding).
- **So don't correct drift within an animal.** Levelling per session or week would remove the behaviour of interest.
- **Per-session gyro alignment failed.** Idea: at a given tilt, the gyro covariance axes turn with the board but not with
  posture. It recovers injected rotations (±1°) and ignores simulated posture shifts, but on real sessions it claimed
  rotations the video doesn't show. Behaviour changes the axes too.
- **One rotation per animal, unsupervised candidates:** median tilt of all its windows, or the same gyro alignment between
  animals (r = 0.94 with each other; gyro halves from different sessions agree within 5°). Not decided. The gyro version
  shares the weakness above and has no between-animal video check.
- **No cutoff exists in the data.** Levelled tilt has one peak and a long upward shoulder, no valley (3D and flat, still and
  moving). Any "pitched up" line is a convention. Mixtures prefer 4 components by held-out likelihood, no clean split.
- **Way around both:** within-animal trends in the mean or a quantile of tilt need no cutoff, and a fixed board angle
  cancels out of them.
- Limits: video covers 3 animals and 7 sessions, angles estimated by eye by one rater (SD 9–16° per frame); one of these
  sessions had only 2 frames (119° against 137° and 142° in the same animal) and is not interpreted.

## Refit without board-off data: result (2026-12-26; checked 2026-12-31, genotype-blind)

`ac-out/mitopark-boardon/`: 02:00-09:48. Attempt 1 lost one design-B worker to the kernel's out-of-memory killer (07:26; 30
workers in 110 GB); attempt 2 kept the finished fits and ran the last two. All 84 fits and 26 label files readable; 13 animals,
10,308,061 windows. Compared with the previous refit (`mitopark-imuoff`; `mitopark_compare_runs.py`, now matching windows by
time because the removed data renumbers them; output in `compare-imuoff/`):

| | A | B |
|---|---|---|
| model (before -> now) | K96 seed 2 -> same | K96 seed 0 -> seed 2 |
| vocabulary states; vertical states | 41 -> 34; 7 -> 6 | 50 -> 50; 7 -> 9 |
| session vertical share, Spearman | 0.81 | 0.46 |
| per-animal slope, r; largest change | 0.87; 1.4 SD | 0.48; 6.3 SD |
| entropy rate per session, r | 0.97 | 0.95 |

- The models' vertical share still depends on the fit, most in B: not usable as a readout. Entropy rate is stable.
- One B fit (K96) lost one of its two restarts and hit the iteration cap; it is seed 0, not the chosen seed 2.
- Containers are now capped (`acrun.sh`: 16 CPUs, 64 GB each; vocabulary workers 4 + 8, ~55 GB together), because the PC is shared.

## Paper 1: dictionary and first composition result (2026-12-31)

**Dictionary** (`ac-out/paper1/fit/resolution/dict/`, frozen code 5477474; 13:37-16:15, 10 workers, ~7 GB). 42 fits on 8 round-1 mice; 15 hit the
500-iteration cap, 1 restart replaced. K* 16 (ARI 0.65); kinematic n* 14 (ARI 0.78 +- 0.03), transition n* 3 (0.88). Vocabulary: K96 seed 0,
37 states, 5 of them mostly one mouse. That model has no 14-group level, so 15 groups are used (nearest).

**Frozen analysis** (code cae3be3, `composition/tests.json`). 8 mice define, 13 test.
- **Terrain classes: no motif is volumetric or planar**, at either level. The primary test is therefore undefined, not zero.
- **The rule was underpowered, and this should have been seen before freezing it.** With 8 mice the smallest p is 0.0078, so
  one motif alone can reach only q = 0.117 (15 motifs) or 0.289 (37). Several motifs would have to be perfect together.
- High-effort share in round 2: 3D minus flat -0.063 +- 0.013 (12 of 13 mice, q 0.003), against the outline; no graded trend (q 0.32).
  Not supported without classes, see below: medium-effort share rises by the same amount (+0.058), and the largest rise is in motif 1, whose
  TBA (0.356 g) is just under the tertile cut (0.364 g).

**Exploratory** (`ac-out/paper1/explore1.py`; not planned. Motif-level checks use round 1 only, so round 2 stays unused for them).
- Better-powered rule (max-t over motifs, round 1): one depleted motif per level (kin 11, rare; vocab 10), still none enriched.
- Whole composition differs between 3D and flat in round 1 (12% of time moves between motifs, p 0.023; 37 states: 16%, p 0.008). So terrain
  changes behaviour, but the change is spread thin over motifs.
- Acceleration without classes (median TBA, g): small 0.32, large 0.39, low 0.36, medium 0.38, high 0.36 (round 2). Large minus small +0.070
  (12 of 13, p 0.0005; round 1 +0.086, 7 of 8). 3D minus flat +0.008 (p 0.41; round 1 +0.038, p 0.09). **Arena area moves acceleration;
  terrain doesn't add to it.** The 3D arenas have the large field's footprint, so large flat is the fair comparison.

**Reading.** Either terrain changes little that a head IMU can see, or these motifs don't separate climbing from walking (cf. arena
classification 0.28 vs chance 0.2, iteration 4i). A positive control has to decide: find climbing on video (position on the height map),
then ask whether any motif marks it. No rule changes before that.

## Paper 1: positive control, do motifs mark climbing? Yes (2026-12-31, `ac-out/paper1/climb/`)

Exploratory; round 1 only (8 mice, three 3D arenas, full recordings). Round 2 untouched.

**Height under the mouse.** Overhead camera refitted per session to the as-built models (`camera.py`; SIFT, median error 1.2-2.5 px, ~2-4 mm).
Tracker coordinates are in a cropped region: add (444.2, 79.9) px for low/medium, (275.4, 6.7) for high; scale 1:1, lag <= 1 frame, error ~4 px
(`offset.py`). Height known for 94% of 1.13M windows (4 parts have no tracker file).
**Climb** = surface height changes >= 70 mm in 0.93 s (the 99.9th percentile of what tracker error alone gives). Strict version (`strict.py`): also
>= 1 hexagon of travel and a stable height for 1 s before and after, so a rear against a column doesn't count; 1:1 matched to level movement on path
length, same recording. 2,979 climbs, 1,832 descents.

| | climb / descent | matched level | mice | p (max-t) |
|---|---|---|---|---|
| kinematic motif 10, climbing | 53% | 21% | 8/8 | 0.008 |
| kinematic motif 8, descending | 32% | 5% | 8/8 | 0.008 |

Leave-one-mouse-out AUC (strict; path length alone 0.50, 0.50, 0.43):
| | climb vs level | descent vs level | climb vs descent |
|---|---|---|---|
| 15 motifs (+-0.9 s) | 0.81 | 0.87 | 0.96 |
| IMU kinematics | 0.90 | 0.92 | 0.98 |

**Blind video check** (side cameras, 8 mice, medium/high arenas; one rater, Claude): 49 of 65 agree (75%, chance 33%); of 43 climbs/descents 32 right,
10 rated level, 1 reversed. A first round (44%) is void: side-camera frame numbers were used as overhead ones (`round1-misaligned/`).
**Side cameras drop frames** (~67 per 4 h, steadily) and two mice were filmed at 60 fps: side frame = overhead frame x (side frames / overhead
rows) (`sidesync.py`). The MitoPark side views of 2026-12-25 have matching counts, except camera 5 of 042025_2mp, 042025_3mp, 042425_2lc (~4% short).

**Why no motif came out as volumetric.** The same motifs are common on flat ground (motif 10: 19-21% of time in all five arenas), probably as
head-up and head-down postures (not checked). Climbs fill ~1.1% of 3D time and descents ~1.0%, and only ~3% of motif 10's time in 3D is a climb. Climbing can therefore
shift a motif's share of time by ~0.3 points, against a between-mouse SD of 4-6 points. Share of time can't show it, with any number of mice we have.

**Reading.** The IMU and the dictionary do see climbing. The occupancy definition of "volumetric" is what fails. Proposed (needs the user's OK and a SPEC
amendment before round 2 is opened): define climbing and descending motifs by what the surface does under the mouse, in round 1; test them in round 2.

## Paper 1: climbing confirmed in round 2, and told apart from raised heads (2027-01-01)

**Amendment 3, frozen test (commit 6276e1b, `ac-out/paper1/climb/r2/test.json`).** 13 mice, 39 terrain sessions, all pass the quality rule (camera error <= 2.4 px,
tracker offset within 4.3 px of the arena median; it couldn't be measured in 011725_10 low, hardly any movement, so the median was used). In round 2 the tracker region
is the same in all arenas, (275.5, 6) px.

| round 2 | mean | mice | q | 6 new animals |
|---|---|---|---|---|
| motif 10 in climbs vs matched level | 50% vs 19% | 12/13 | 0.006 | 5/6, p 0.22 |
| motif 8 in descents vs matched level | 41% vs 10% | 13/13 | 0.0004 | 6/6, p 0.031 |
| graded climbing, low to high | 14, 64, 69 per h (medians) | 13/13 | 0.0004 | 6/6, p 0.031 |

- The step is from low to medium; medium and high are alike. Holds without the August mice (8/8, p 0.008) and per minute of locomotion (13/13).
- Round-1 classifiers applied unchanged: motifs 0.76 / 0.88 / 0.98 (climb, descent, climb vs descent), IMU 0.93 / 0.95 / 1.00.
- **The exception is the sensor, not the mouse.** 020625_18 walks with g_z +0.33 (others -0.1 to -0.8): its sensor sits tilted, so motif 8 covers 66% of its level
  movement. Motif classifier 0.44, session-relative IMU classifier 0.95. Motifs depend on how the sensor sits; features relative to the session don't.

**Climbing vs raised head (round 1, `ac-out/paper1/disamb/`).** In 3D, 49% of motif-10 windows have < 10 px (~2 cm) of travel in 0.93 s. Motif 10 as a climb finder: 82% of climbs found,
20% of detections right, ~350-450 detections per hour on flat. 39 new features from the raw signal (amendment 4). Within motif 10, leave-one-mouse-out AUC
(first version of the normalisation, see below): climb vs active head raise 0.67 (motifs), 0.87 (old 8 values), 0.92 (extended); vs walking head-up 0.67, 0.77, 0.83.
Main cue: rhythmic vertical acceleration, 2-20 Hz.
- *Normalisation:* the plain session median fails when a mouse mostly rests (the median is then "asleep"). Median of moving windows instead.
- *Unsupervised split of motif 10* (k-means): 3 sub-states agree between halves of the mice (ARI 0.78): resting, calm, brisk. Brisk holds 84% of the climbs but is
  just as common on flat ground (51-55%), so splitting motif 10 doesn't isolate climbing.
- *Detector, round 1, unseen mice, 5 false windows per flat hour:* old 8 values find 15% of climbs, extended 49%, 85-90% right.

**Amendment 4, frozen test (commit d1bb7f6, `round2.json`).** First hour, 13 mice; mean detected climbs per hour: small flat 9, large flat 7, low 23, medium 56, high 55.

| climbs, log2(1 + per hour) | mean | mice | q | 6 new animals |
|---|---|---|---|---|
| 3D minus flat | +3.2 | 13/13 | 0.0007 | 6/6, p 0.031 |
| beyond arena size | +4.5 | 12/13 | 0.0007 | 5/6, p 0.062 |
| low to high, per step | +0.55 | 11/13 | 0.002 | 5/6, p 0.062 |

- Against the surface height: 52% of climbs found, 86% of detections right (round 1: 49%, 85%).
- Descents (secondary): 3D minus flat +3.2 (13/13, q 0.0007), beyond area 9/13 (q 0.017), no graded trend (q 0.65); 60% right, and more false alarms on flat than in
  round 1 (28-39 vs 7 per hour). Weaker than climbs.
- 011725_9 has 61 detections per hour on the large flat field. Not explained.
- Terrain can't be separated from arena order (always small, large, low, medium, high).
- *Not just more movement* (post hoc, `movecheck.py`): per hour of tracked locomotion, medians 10, 2, 41, 108, 101 (small, large, low, medium, high); 3D minus flat 11/13,
  p 0.001; beyond area 12/13, p 0.0005; graded 12/13, p 0.002. Time in locomotion is the same on the large field (54%) as in 3D (46-53%).

**What motif 10 is on flat ground (round 1 video, `video.py`; 74 of 96 blind side clips visible, one rater, Claude).** Of 35 clear motif-10 clips: 8 upright (rear or reaching up a
wall), 8 head up in place, 12 other stationary (crouching, turning, grooming), 7 walking. So a mixed bag, not one posture. The detector's false alarms: 14 of 20 clear clips are
walking or running, 2 upright, so the remaining error is vigorous locomotion, not rears (the "walls" caveat in amendment 4 matters little). Seen from above
(`gh` camera, 1,427 samples, 67% measured), mice aren't shorter during motif 10 than during motif 1, and are longer (stretched, x1.2) at false alarms.
The motif-1 clips meant as a walking reference were mostly stationary turning, so they aren't a walking reference.

**Next candidates.** (1) Side-view pose tracking to label head raise, rear, climb and peer-down directly. (2) Separate motifs that don't depend on the sensor's tilt:
refit on session-relative extended features. (3) A second human rater.

## Paper 1: refit on sensor-independent features. Not adopted by its rule, but its fine states find climbing unaided (2027-01-02)

Amendment 5 (rule 91abac0, evaluation f69a25c; `ac-out/paper1/fit_rel/resolution/rel/`, `ac-out/paper1/rel/test.json`). Round 1 only, 42 fits, 3.2 h with 16 workers. Round 2 not labelled.

**Decision: the old dictionary stays.** Two of the conditions fail.
| criterion | old | new | |
|---|---|---|---|
| split-half ARI at kinematic n* | 0.78 at 14 groups | 0.94 at **2** groups | too coarse: fails the minimum of 7 |
| same motifs after a 14 deg tilt (ARI) | 0.40 | 1.00 | 8/8, p 0.008, passes |
| climb vs raised head, same posture (AUC, kinematic motifs) | 0.66 | 0.52 | 0/8, fails |

- At 14 groups the new ARI is 0.44. K* 24 (0.52; old 16, 0.65). So the whole partition is less reproducible, and the kinematic grouping only separates two broad classes.
- The guard on the number of groups was added after a throwaway smoke model showed the hole, before any fit result (SPEC). Criterion 3 fails without it, so it didn't decide the outcome.

**The old motifs depend on the sensor more than we knew.** A 14 deg tilt, the SD between mice, leaves ARI 0.40 (15 motifs) and 0.22 (37 states). Comparisons between mice with the old
dictionary carry this; comparisons within a mouse do only as far as the sensor sits the same in every session.

**Exploratory, after the decision** (`rel/dev/explore.py`, `state9.py`; round 1, so the states were picked and described on the same mice).
- *Fine states separate climbing much better.* Same AUC with the vocabulary states: 0.91 (23 states) against 0.78 (37), 8/8 mice, p 0.008.
- *One state is climbing.* State 9 (model K 48, seed 1): 19% of climb windows, 0.2% of moving level windows, 15-24% and 0.1-0.5% in every one of the 8 mice. Split-half Jaccard 0.81. No height, arena or
  label was used to make it. 55% of climbs have it within 0.6 s and 67% of its bouts rise >= 50 mm within 0.6 s (trained detector on unseen round-1 mice: 49% and 85%, at a threshold set from flat arenas).
- *Not one lucky fit.* All 24 half-models with K >= 48 have a state with >= 5% of the climbs at >= 20 times its share of level movement; none of the 42 old ones has (best K: median 7 times).
- Bouts per hour, whole sessions, means: small flat 7, large flat 16, low 60, medium 101, high 103. 3D minus flat 8/8, p 0.008; beyond arena size 6/8, p 0.18; low to high 6/8, p 0.24.
- *Mice look more alike.* Composition differs between mice by 10% of moving time (old 26%), no state belongs mostly to one mouse (old 5 of 37). Partly because there are fewer states.

**Reading.** The features are right and the level was wrong. Climbing is rare, so it is a small, sharp state; merging states that are kinematically close buries it, and a criterion averaged over
all time (ARI) can't see it. Clusterwise stability (the vocabulary rule, J >= 0.6) is the level that fits. That is a conclusion from these results, so it needs its own rule before round 2.

**Next candidate.** Amendment 6: the new vocabulary's 23 states as the motif level, state 9 = climbing, fixed on round 1, then labelled and tested once on round 2. Round 2 has confirmed climbing
by other means (amendments 3 and 4), so this would test the motif, not the behaviour.
