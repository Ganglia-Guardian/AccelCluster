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

### C — saturation (running, started 2026-11-03 19:23, `~/ac-out/saturation.sh`, log `~/ac-out/saturation.log`)
- Method: A + A+B on nested fractions 0.125 / 0.25 / 0.5 / 1 of full (blocks in a fixed random order); K ∈
  {8, 16, 24, 32, 48}, 3 seeds; commit 08b75f1. Estimate ~14 h.
- Question: do K\*, kinematic n\* and transition n\* level off as N grows (28k → 227k windows)?
- Results: _pending_.

## Open
- Force-push of the rewritten history (user).
- If levels are stable across N: adopt two-level output (fine HMM states + ~10 kinematic / 3–4 transition groups),
  add within-group kinematics as readouts, and run a video review of the kinematic groups.
- Session accuracy drop with whole sessions (full vs dev30): within-session drift (rest periods?) not yet tested.
- Video features (centroid speed, rotation) not yet added; ≥ 2 raters for review.
