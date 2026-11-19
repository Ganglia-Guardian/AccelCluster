# Benchmarks and metrics

Goal: every change to the pipeline is judged by the same automated numbers, on the same datasets,
recorded with the git commit. Human review answers the question the numbers can't: are the clusters real behaviours?

## Datasets

| name | what | windows | built by |
|---|---|---|---|
| `mini5` | mouse 021125_20, 5 min from the middle of each of the 7 parts | 6,961 | `scripts/make_mini_dataset.py --minutes 5` |
| `dev30` | mouse 021125_20, 30 min from the middle of each part | 41,762 | `scripts/make_mini_dataset.py --minutes 30` |
| `full` | mouse 021125_20, all parts (about 19 h) | 226,724 after cleaning (227,606 raw) | — |

`mini5` is small enough for exact AP (dense, about 2.1 GB peak, about 100 s on vega), so every approximation can be
compared against the exact answer on it.

All metrics below are computed by `evaluate.py` on labels per video frame, subsampled to a 0.3 s grid, so
methods with different native time steps are compared on the same footing.

## How to run

```
ac-decode  --data-root ~/lab-data-mini5/021125_20 --out ~/ac-out/mini5
ac-windows --out ~/ac-out/mini5 [--highpass legacy_manual --medfilt legacy_shrink]
ac-bench   --out ~/ac-out/mini5 --grid mini         # appends rows to ~/ac-out/mini5/bench/results.jsonl
ac-review  --out ~/ac-out/mini5 --tag exact_full     # human review page
```

Each grid config runs in its own process (peak RSS is per run). Rows carry `git`, `config`, timings and metrics.
Configs already present in `results.jsonl` are skipped unless `--rerun`.

## Metrics

| group | metric | definition | reading |
|---|---|---|---|
| cost | `cluster_seconds`, `peak_rss_mb` | wall time of clustering + assignment; process max RSS | lower is better; compare on the same machine with nothing else running |
| speed vs original | Octave stage timings (`scripts/parity_octave.py`) | same input, original .m code under Octave 8.4 | Octave is a proxy: MATLAB is usually faster than Octave on loops. No MATLAB timings exist except `Matlab code/Combined_Results/RAM_report.txt` (stitching only) |
| fidelity | `ari`, `nmi` vs reference run | adjusted Rand / normalised MI against `exact_full` | must be read against the **seed ceiling**: ARI of exact AP vs itself with another noise seed |
| size | `K`, `K_effective`, `largest_share`, `tiny_clusters`, `singletons` | K_effective = exp(entropy of cluster usage) | K alone is set by the AP preference, not discovered; report with K_effective |
| cohesion | `within_emd_mean/median`, `within_emd_sq_sum`, `exemplar_sep_median`, `cohesion_ratio` | emd of each window to its exemplar; exemplar to nearest other exemplar | `within_emd_sq_sum` is the AP objective without preferences |
| separation | `silhouette_emd` | silhouette with the pipeline's emd metric, 5k stratified sample | in [-1, 1]; higher = better separated |
| temporal | `bout_ratio`, `entropy_rate_bits` vs null | mean run length of identical consecutive labels ÷ same under within-part label shuffle | > 1: clusters persist across 0.3 s windows more than chance; real behaviours last longer than one window |
| external | `centroid_speed.eta2` vs `eta2_null_p99` | variance of video-tracked centroid speed explained by cluster label; speed from the track with tracker jumps removed (`tracking.clean_track`) since 2026-11-17, raw track before | video tracking is independent of the IMU; eta² above the permutation null = clusters carry locomotion information. Results logged before 2026-11-17 used the raw track and are 3–15× too low (see "centroid-speed cleanup") |
| sensitivity | `js_ratio` | mean Jensen–Shannon distance between 30 s usage vectors of different arenas ÷ within the same part | > 1: arenas differ more than within-session variation |
| sensitivity | `session_bal_acc` vs `session_bal_acc_null_p95`, `_p` | logistic regression on CLR usage of 30 s chunks; train on first halves of parts, test on second halves (and vice versa); balanced accuracy at naming the part; null = chunk-label permutation | primary criterion with one mouse. Arena-level CV is not reported: with one mouse a classifier can learn session identity, so any arena labelling is learnable (synthetic null p95 = 0.89) |
| human | `coherent_rate` (cluster vs decoy) | blind ratings from the review page (`review.score_ratings`) | decoy rate is the raters' false-positive rate; real − decoy is the signal |

### Traps

- **K confounds almost everything.** Silhouette, bout length and eta² all shift with K. Compare methods at matched K
  (calibrate the preference) or plot metrics against K. Never rank configs with different K on one number.
- **ARI needs a ceiling.** AP is sensitive to its tie-breaking noise, so two exact runs don't agree perfectly.
  An approximation is "as good as exact" when its ARI vs exact reaches the exact-vs-exact ARI.
- **Timing under load is invalid.** Don't run other jobs on vega during a bench grid.

## Human review protocol

1. `ac-review --tag <run>` writes `clusters/<run>/review/`: `index.html`, `clips/*.mp4`, `key.json` (truth, kept
   out of the page). Per cluster: 3 clips nearest the exemplar + 5 random clips, round-robin across parts. Each clip
   is the bout ± 0.5 s; an orange border marks in-cluster frames.
2. Decoy blocks (default 3) mix clips from different clusters. Blocks get anonymous ids in random order.
3. Serve from vega: `python3 -m http.server 8765 -d <review dir>` → open `http://192.168.1.207:8765`.
4. Raters choose coherent / mixed / not-coherent / cannot-tell and add a name. **Export CSV**.
5. `review.score_ratings(key.json, ratings.csv)` gives the coherent rate for real clusters vs decoys.
   Use ≥ 2 raters to report agreement.

## Results log

Raw rows: `bench/results.jsonl` under each output dir. Decisions: `DEVIATIONS.md`.

### mini5, 2026-11-02 (vega, toolbox filters, commit 0606121)

| run | K | K_eff | s | RSS MB | silhouette | bout ratio | η² speed (null p99) | ARI vs exact |
|---|---|---|---|---|---|---|---|---|
| exact_full (seed 0) | 24 | 19.2 | 101 | 2136 | 0.187 | 1.38 | 0.011 (0.006) | — |
| exact_full seed 1 / 2 | 24 / 24 | 19.2 | 101 | 2136 | 0.187 | 1.38 | 0.011 | 0.995 / 0.993 |
| exact_lowertri (MATLAB) | 26 | 20.2 | 161 | 2136 | 0.156 | 1.38 | 0.011 | 0.390 |
| clara_500 / 1k / 2k / 4k (sample-min pref) | 6 / 9 / 14 / 16 | 4.4–13.3 | 1–150 | 436–862 | 0.28–0.20 | 2.48–1.50 | ≤ 0.010 | 0.23 / 0.31 / 0.51 / 0.57 |
| clara_scaled 500 / 1k / 2k / 4k | 28 / 26 / 26 / 24 | 19.9–21.7 | 1–138 | 436–982 | 0.16–0.19 | 1.32–1.41 | 0.010–0.014 | 0.45 / 0.39 / 0.50 / 0.60 |

Entropy rate of the exact_full label sequence: 2.74 bits vs 4.13 bits under shuffle.

### mini5, 2026-11-02 — method interface, frame-grid evaluation (commits 6cc0943, 3a4a932)

Sensitivity = session distinguishability on 70 chunks of 30 s; null p95 ≈ 0.20–0.23 for every run (chance 0.14).
Binomial SE at 0.4 with 70 chunks ≈ 0.06, so differences under ~0.15 are **not** resolvable on mini5.

| run | K | fit s | RSS MB | bout ratio | η² speed | JS ratio | session acc | ARI vs ap_exact_p1 |
|---|---|---|---|---|---|---|---|---|
| ap_exact pref×0.25 / 0.5 / 1 / 2 / 4 | 55 / 35 / 24 / 16 / 10 | 64–146 | ~2490 | 1.24–2.01 | 0.013–0.020 | 1.20–1.32 | 0.44 / 0.39 / 0.36 / 0.40 / 0.36 | 0.34 / 0.45 / — / 0.48 / 0.34 |
| ap_exact seed 1 | 24 | 100 | 2490 | 1.39 | 0.014 | 1.26 | 0.36 | **1.000** |
| ap_exact lower-triangle (MATLAB) | 26 | 161 | 2487 | 1.36 | 0.016 | 1.27 | 0.37 | 0.40 |
| ap_clara scaled n=2000 | 26 | 32 | 429 | 1.33 | 0.015 | 1.27 | 0.40 | 0.50 |
| hmm K = 12 / 24 / 36 (κ=100) | 12 / 24 / 36 | 5 / 30 / 63 | ~270 | 2.28 / 1.71 / 1.56 | 0.013–0.017 | 1.25 | 0.36 / 0.43 / 0.43 | 0.29 / 0.32 / 0.26 |
| hmm K=24 κ = 0 / 1000 | 24 | 30 / 20 | ~272 | 1.62 / 1.87 | 0.016 | 1.25 | 0.46 / 0.36 | 0.28 / 0.31 |
| hmm K=24 seed 1 | 24 | 22 | 272 | 1.76 | 0.021 | 1.24 | 0.40 | 0.30 |

Reproducibility: ap_exact seed 0 vs 1 ARI 1.000 (labels by nearest exemplar remove AP's tie-break noise);
hmm K=24 seed 0 vs 1 ARI **0.52** (EM local optima → needs restarts); ap_clara vs ap_exact 0.50.
hmm K=36 and κ=0 hit the 200-iteration cap.

Findings: (1) all methods are equally sensitive within mini5's resolution, so mini5 can't rank them on the primary
criterion. Needed: CIs on sensitivity, and a larger dev set (e.g. 30 min/part) for sensitivity ranking; mini5 stays the
exact-reference set. (2) HMM: ~10× less memory, linear scaling, longer bouts at matched K, but unstable across seeds.
(3) Sampled AP keeps the session information of exact AP (0.40 vs 0.36) despite ARI 0.50 against it; matching exact
labels may be the wrong bar.

### mini5, 2026-11-02 — sensitivity CIs and HMM restarts (commit c6caf2f)

`ac-compare` re-scores saved runs on identical chunks: 95% CI by bootstrapping test chunks within each part
(predictions fixed), and a paired bootstrap of the difference against a reference. Chunks within a part are
autocorrelated and 13 runs are compared, so these intervals are optimistic.

| run | session acc [95% CI] | diff vs ap_exact_p1 [95% CI] |
|---|---|---|
| ap_exact_p1 | 0.357 [0.271, 0.457] | — |
| ap_exact pref×0.25 | 0.443 [0.343, 0.543] | +0.086 [−0.014, +0.200] |
| ap_clara scaled 2000 | 0.400 [0.314, 0.500] | +0.043 [−0.029, +0.114] |
| hmm K24 κ100 | 0.429 [0.329, 0.514] | +0.071 [−0.015, +0.171] |
| hmm K24 κ0 | 0.457 [0.357, 0.557] | +0.100 [0.000, +0.200] |
| all other runs | 0.357–0.400 | intervals include 0 |

No run is resolvably better than the baseline on mini5, which confirms the need for a larger ranking set.

HMM K=24 κ=100 with 8 EM restarts (best log-likelihood kept), n_iter 500, seeds 0/1/2:

| | single init (before) | 8 restarts |
|---|---|---|
| seed-pair ARI | 0.52 (0 vs 1) | 0.68 (0 vs 1), 0.75 (0 vs 2), 0.68 (1 vs 2) |
| fit s | 22–30 | 190–260 |
| restarts hitting iteration cap | — | 0 / 24 |
| session acc | 0.40–0.43 | 0.40 / 0.44 / 0.43 |

Best log-likelihoods across seeds: −82189 / −82096 / −82352, while restarts within a seed span about 6,000. So restarts
find comparably good optima that are different partitions: the likelihood surface has many near-equivalent solutions at
K=24. Restarts help (0.52 → ~0.7) but don't make the HMM as reproducible as exact AP (1.00). Options to test: fewer
states, a consensus/merge across restarts, or full covariance on fewer PCA dimensions. The 30 min/part set will tell
whether more data makes the optimum sharper.

### dev30, 2026-11-02 — ranking set (7 parts × 30 min, 41,762 windows, 413 chunks; commit f36675c)

Exact AP doesn't fit (≈90 GB extrapolated from 2.5 GB at 7k windows; vega has 30 GB), so the reference is
sampled AP. The paired difference (`ac-compare`) is against ap_clara_scaled_2000_seed0.

| run | K (eff) | fit s | RSS MB | bout ratio | η² speed | session acc [95% CI] | diff vs ref [95% CI] |
|---|---|---|---|---|---|---|---|
| ap_clara n=2000 seed 0 | 71 (60) | 38 | 496 | 1.22 | 0.023 | 0.426 [0.379, 0.471] | — |
| ap_clara n=2000 seed 1 | 71 (58) | 43 | 496 | 1.22 | 0.022 | 0.417 [0.369, 0.460] | −0.010 [−0.060, +0.038] |
| ap_clara n=5000 | 69 (59) | 248 | 1457 | 1.23 | 0.023 | 0.431 [0.388, 0.476] | +0.005 [−0.043, +0.050] |
| hmm K12 κ100 ×4 init | 12 (7) | 77 | 393 | 2.67 | 0.013 | 0.317 [0.279, 0.362] | **−0.110 [−0.164, −0.057]** |
| hmm K24 κ100 ×4 init | 24 (20) | 830 | 417 | 1.74 | 0.022 | 0.457 [0.412, 0.500] | +0.031 [−0.021, +0.083] |
| hmm K24 κ100 ×4 init seed 1 | 24 (19) | 668 | 425 | 1.74 | 0.021 | 0.471 [0.429, 0.519] | +0.045 [−0.005, +0.098] |
| hmm K24 κ0 ×4 init | 24 (20) | 966 | 420 | 1.73 | 0.021 | 0.436 [0.388, 0.481] | +0.010 [−0.043, +0.062] |
| hmm K36 κ100 ×4 init | 36 (29) | 1945 | 399 | 1.57 | 0.025 | 0.464 [0.419, 0.510] | +0.038 [−0.019, +0.093] |

Null p95 0.17–0.18 for all runs. The CI half-width is ~0.045 (mini5: ~0.10).

Reproducibility: ap_clara seed 0 vs 1 ARI **0.35**; hmm K24 seed 0 vs 1 ARI **0.84** (NMI 0.89), up from 0.68–0.75 on
mini5 with twice the restarts, so more data sharpens the HMM optimum. hmm K24 vs K36 ARI 0.51. No restart hit the
500-iteration cap.

Findings:
1. The HMM at K ≥ 24 matches or slightly beats sampled AP on sensitivity, with 1/3 of the clusters. The +0.03–0.05
   difference doesn't clear zero, but it is consistent across both seeds and K36. K12 is resolvably worse, so
   granularity matters below about 20 states.
2. The HMM partition is now much more reproducible than sampled AP (0.84 vs 0.35), and its bouts are longer
   (1.74 vs 1.22 × shuffle).
3. Stickiness κ=100 vs 0 does not change sensitivity resolvably (+0.02) or bout length (1.74 vs 1.73) at this
   window size. The data's own temporal structure dominates the prior.
4. Cost: HMM fits take 11–32 min vs <1 min for sampled AP; memory is lower (~0.4 GB). Fit time scales with K and
   restarts. Full data (227k windows) needs measuring before it is scheduled on the lab machines.

### full, 2026-11-03 — scale-up (7 parts, about 19 h, 226,724 windows, 2,276 chunks; commit ec1d3cd)

Run overnight on vega, nothing else running (`~/ac-out/overnight-full.sh`). Decode 12 s (1.66 GB RSS), windows 11 s
(2.08 GB). Paired difference against ap_clara_scaled_2000.

| run | K (eff) | fit s | RSS MB | bout ratio | η² speed (null p99) | JS ratio | session acc [95% CI] | diff vs ref [95% CI] |
|---|---|---|---|---|---|---|---|---|
| ap_clara n=2000 | 230 (180) | 85 | 764 | 1.16 | 0.024 (0.001) | 1.04 | 0.332 [0.310, 0.352] | — |
| hmm K24 κ100 ×4 init seed 0 | 24 (20) | 3612 | 970 | 1.83 | 0.021 (0.0002) | 1.08 | 0.319 [0.299, 0.340] | −0.014 [−0.039, +0.011] |
| hmm K24 κ100 ×4 init seed 1 | 24 (19) | 4551 | 972 | 1.81 | 0.019 (0.0002) | 1.07 | 0.296 [0.276, 0.316] | **−0.037 [−0.061, −0.011]** |

Null p95 0.15–0.16. No HMM restart hit the 500-iteration cap (best runs: 173 and 294 iterations).

Scaling (dev30 → full, 5.4× the windows):

| | dev30 | full | ratio |
|---|---|---|---|
| ap_clara n=2000 fit s / RSS MB / K | 38 / 496 / 71 | 85 / 764 / 230 | 2.2× / 1.5× / 3.2× |
| hmm K24 ×4 fit s / RSS MB | 668–830 / 417–425 | 3612–4551 / 970–972 | about 5.5× / 2.3× |
| hmm K24 seed 0 vs 1 ARI (NMI) | 0.84 (0.89) | **0.61 (0.80)** | |

Findings:
1. The HMM's lead on dev30 doesn't hold on full data. Seed 0 is level with sampled AP, seed 1 is resolvably worse. Sampled
   AP has ~10× as many clusters here (230 vs 24), so this isn't a comparison at matched granularity.
2. Session accuracy drops for every method (0.30–0.33 vs 0.42–0.47 on dev30). Whole sessions are harder to tell
   apart than their middle 30 minutes, plausibly because behaviour drifts within multi-hour sessions (e.g. rest
   periods); not tested yet.
3. HMM reproducibility *falls* with more data at fixed K (0.84 → 0.61), the opposite of mini5 → dev30. At K24 the
   full data admit several near-equivalent partitions; K should be chosen by stability (SPEC, "Resolution
   selection"), not fixed.
4. Sampled AP's K keeps growing with N (26 → 71 → 230; DEV-003). Cost: HMM fit time is linear in N (about 1 h for
   K24 ×4 on 19 h of data), memory under 1 GB; sampled AP stays under 1.5 min.

### dev30, 2026-11-03 — resolution selection (SPEC "Resolution selection"; commit b2fc210)

**A. Split-half stability** (`ac-stability`, hmm_windows κ100 ×4 init, 500 iter; interleaved 5-min blocks, ~20.9k
windows per half; 3 seeds; 10 fits in parallel, so fit times are not benchmarks; 2 h 30 min wall, 0.55 GB peak RSS
per worker):

| K | 8 | 12 | 16 | 20 | 24 | 32 | 40 | 48 | 64 |
|---|---|---|---|---|---|---|---|---|---|
| ARI A vs B, mean ± SE | **0.66 ± 0.07** | 0.56 ± 0.09 | 0.61 ± 0.03 | 0.51 ± 0.01 | 0.58 ± 0.02 | 0.58 ± 0.02 | 0.50 ± 0.01 | 0.50 ± 0.03 | 0.50 ± 0.01 |
| per seed | 0.71 / 0.52 / 0.75 | 0.71 / 0.38 / 0.60 | 0.55 / 0.66 / 0.62 | 0.54 / 0.50 / 0.51 | 0.58 / 0.62 / 0.53 | 0.59 / 0.60 / 0.53 | 0.49 / 0.49 / 0.51 | 0.55 / 0.46 / 0.50 | 0.51 / 0.49 / 0.50 |

1-SE rule → **K\* = 16** (best K = 8). The curve is shallow: K16–32 can't be told apart, and stability drops to ~0.50
from K40. Seed variance at K ≤ 12 is large (EM optima), so with 3 seeds the choice of 16 over 24/32 is fragile.
4 of the 108 restarts (K48, K64) hit the iteration cap.

**B. Markov-stability grouping** (`ac-groups --evaluate`; 51 Markov times 10⁻²–10³, 20 restarts, 50 bootstraps) on
full-dev30 fits at K16 (K\*) and K24. Session accuracy is reported, never used for selection (null p95 0.15–0.17).

| run | fine session acc | transition-graph levels (groups: acc) | kinematic-graph levels (groups: acc) |
|---|---|---|---|
| hmm K16 | 0.37 | 15, 14, 13, 10: 0.34–0.38; 5: 0.22; 3: 0.21; **2: 0.20** (plateau 15 of 51 times) | 10: 0.28; 8: 0.25; 4: 0.17 |
| hmm K24 | 0.46 | 21: 0.46; 5: 0.24; 3: 0.23; **2: 0.19** (plateau 16) | 19: 0.36; **12: 0.32** (plateau 5); 9: 0.30; 6: 0.23; 5: 0.23; 4: 0.22 |

Cross-check: two independent fits (K16 and K24) labelling the same windows, ARI after grouping (post hoc, not
used for selection):

| level | ARI K16 vs K24 |
|---|---|
| fine states (16 vs 24) | 0.54 |
| transition 2 / 3 / 5 groups | 0.76 / **0.81** / 0.67 |
| kinematic 10 vs 12 / 8 vs 9 / 4 vs 4 groups | 0.77 / **0.86** / 0.59 |

Findings:
1. **Intermediate levels reproduce across models better than the fine states.** About 8–12 kinematic groups and 3
   transition groups reach ARI 0.77–0.86 between independently fitted K16 and K24 models, vs 0.54 for the fine
   states. The data support a mid-level vocabulary of ~8–12 behaviours more firmly than any fine K.
2. The 2-group transition split is slow vs fast states (median centroid speed 12.7 vs 23.3 px/s at K16;
   13.2 vs 20.0 at K24). The 4-group kinematic level is degenerate (one group has 73–84% of windows, one <1%).
3. The bootstrap VI is ~0 for most transition-graph plateaus (413 chunks make every bootstrap graph close to the
   pooled one), so the robust-level rule passes too many levels (7 at K16). Plateau length and cross-model agreement
   discriminate; bootstrap VI mostly doesn't at this data size.
4. Coarse levels lose session information (2–5 groups: 0.19–0.24; 8–12 kinematic groups: 0.25–0.32; fine: 0.37–0.46),
   as expected from fewer usage dimensions. Kinematics *within* groups (Berezhnoi 2025) are the readout to add
   at coarse levels.
5. The transition scan returns to K singletons at t ≳ 10²: B(t) → 0 there and Louvain stops at singletons (numerical
   floor; excluded by the < K rule). The kinematic scan doesn't reach 2 groups by t = 10³ (heavy self-loops); extend
   the range for that graph.

**A+B. Level stability** (`ac-level-stability`, SPEC amendment 2026-11-03; commit 08b75f1; the 54 half-models of A,
grouped without bootstrap; ARI between halves per group count n, pooled over K and seeds):

| graph | best n (ARI ± SE, pairs) | n\* (1-SE, ≥ 3 pairs) | per-K best n, K = 12 / 16 / 20 / 24 / 32 / 40 / 48 / 64 |
|---|---|---|---|
| kinematic | 10 (0.78 ± 0.04, 12) | 13 (0.76 ± 0.03, 7) | 8 / 8 / 7 / 9 / 10 / 4 / 10 / 7 |
| transition | 3 (0.72 ± 0.03, 24) | 3 | 2 / 3 / 3 / 3 / 4 / 4 / 4 / 4 |

Fine-state ARI for comparison: 0.50–0.66. The most reproducible levels (~8–13 kinematic groups, 3–4 transition
groups) are nearly invariant to the fine K, and more reproducible than any fine vocabulary. Run time 28 s.

### full, 2026-11-04 — saturation (SPEC "Resolution selection" C; commit 08b75f1)

`ac-stability` (hmm_windows κ100 ×4 init; K 8–48, 3 seeds) + `ac-level-stability` + `scripts/fine_clusters.py` on
nested fractions of the full data (blocks in a fixed random order). 10 fits in parallel; 1.27 GB peak RSS per worker.

| fraction (windows) | wall | fine ARI K 8 / 16 / 24 / 32 / 48 | K\* | kinematic n\* (best, ARI ± SE) | transition best n | stable states (J ≥ 0.75) K16 / K48 |
|---|---|---|---|---|---|---|
| 0.125 (28k) | 0:43 | 0.63 / 0.49 / 0.45 / 0.46 / 0.42 | 8 | 9 (8, 0.78 ± 0.03) | 2 | 4.3 / 2.3 |
| 0.25 (57k) | 1:29 | 0.53 / 0.56 / 0.57 / 0.52 / 0.52 | 24 | 12 (11, 0.77 ± 0.04) | 3 | 7.7 / 5.7 |
| 0.5 (113k) | 3:26 | 0.62 / 0.57 / 0.53 / 0.54 / 0.52 | 8 | 11 (11, 0.79 ± 0.03) | 2 | 8.7 / 8.7 |
| 1 (227k) | 6:07 | 0.69 / 0.75 / 0.69 / 0.59 / 0.57 | 16 | 11 (11, 0.87 ± 0.02) | 2 | 13.0 / 14.7 |

The kinematic level saturates at ~11 groups; K\* doesn't settle; reproducible fine states keep growing with N.
Details and caveats: LABNOTES iteration 3, C.

### dev30, 2026-11-04 — world-frame features (LABNOTES 4d; commit e0b4cca)

`ac-windows --feature-set world` (8 features, 8 quantile bins each) ± `--medfilt none`; `ac-stability` K 8–64,
3 seeds; `ac-level-stability`; `scripts/fine_clusters.py`. Wall 1:28 (world) / 1:14 (no median) at 10 workers;
0.61 GB peak RSS per worker.

| features | fine ARI K 8 / 16 / 24 / 32 / 48 / 64 | K\* | stable states K24 (windows) | kinematic best n (ARI) |
|---|---|---|---|---|
| legacy | 0.66 / 0.61 / 0.58 / 0.58 / 0.50 / 0.50 | 16 | 8.0 (25%) | 10 (0.78) |
| world, median 7 | 0.54 / 0.66 / 0.67 / 0.61 / 0.55 / 0.53 | 24 | 8.3 (40%) | 23 (0.64, 3 pairs) |
| world, no median | 0.44 / 0.63 / 0.71 / 0.63 / 0.58 / 0.51 | 24 | 11.0 (51%) | 23 (0.67, 3 pairs) |

### dev30 + hold-out, 2026-11-05 — median filter, rhythm features, hold-out confirmation (LABNOTES 4e; commit 887fbcc)

Hold-out = full minus the dev30 span of every part (`--exclude-from`, 184,949 windows). Vertical states = K64 states
with vertical share > 1/3 and Jaccard ≥ 0.6, mean over 3 seeds (the pre-registered selection score).

| variant | data | wall (10 workers) | fine ARI K 16 / 24 / 64 | stable states K64 | vertical states |
|---|---|---|---|---|---|
| legacy | dev30 | 2:30 (K 8–64, 9 values) | 0.61 / 0.58 / 0.50 | 6.3 | 7.3 |
| legacy, no median | dev30 | 1:49 | 0.51 / 0.44 / 0.43 | 4.0 | 4.7 |
| rhythm | dev30 | 2:02 | 0.55 / 0.49 / 0.43 | 1.7 | 2.7 |
| legacy | hold-out | 7:04 (K 16/24/64) | 0.62 / 0.54 / 0.59 | 17.3 | **8.3** |
| legacy, no median | hold-out | 7:23 | 0.52 / 0.53 / 0.51 | 14.3 | 6.7 |


### full, 2026-11-06 — fine K 64–96 and fine-where-stable vocabulary (LABNOTES iteration 5; commit 13016eb)

`ac-stability` K 64 / 80 / 96 × 3 seeds, legacy features, full data (227k windows); `ac-level-stability`;
`scripts/fine_clusters.py --vertical-k 96`; `scripts/vocabulary.py`. Wall 31:53 at 10 workers; 2.0 GB peak RSS per
worker; one half-model fit takes 8–26 h at K96.

| K | fine ARI (mean ± SE) | states J ≥ 0.6 | states J ≥ 0.75 | windows in J ≥ 0.75 states |
|---|---|---|---|---|
| 64 | 0.53 ± 0.03 | 22.7 | 10.7 | 13% |
| 80 | 0.52 ± 0.02 | 34.0 | 18.7 | 13% |
| 96 | 0.51 ± 0.03 | 38.7 | 18.3 | 11% |

Kinematic n\* = 16 (0.93, 4 pairs); transition n\* = 4 (0.88). Vocabulary: K_v = 96, V = 45, 14 vertical states,
10.1% of windows.

### mini5 + full, 2026-11-17 — HMM forward-backward: log vs scaling (lab PC, container; `scripts/hmm_impl_bench.py`)

Where an hmm_windows fit spends its time (mini5, K24, 1 init, cProfile): hmmlearn's C `forward_log` 25%,
`backward_log` 25%, `compute_log_xi_sum` 24%, Gaussian log-density 13%. Each fit below is single-threaded in its own
process, both implementations from the same initialisation (same seed), both models scored with the log
implementation. Rows: K, seed; time per EM iteration (log → scaling); same iteration count, log-likelihood
difference, ARI between the window labels.

| data | config | log s/iter | scaling s/iter | speedup | log-lik diff | ARI |
|---|---|---|---|---|---|---|
| mini5 | K24 seed 0 / 1 | 0.130 / 0.138 | 0.049 / 0.053 | 2.65 / 2.60 | ≤ 9e-9 | 1.0 / 1.0 |
| mini5 | K64 seed 1 | 0.717 | 0.211 | 3.40 | 9e-9 | 1.0 |
| full (227k windows) | K24 seed 0 / 1, to convergence (112 / 119 iterations, both) | 3.30 / 3.29 | 1.39 / 1.38 | 2.38 / 2.39 | 3e-6 / 1e-6 (of 2.77 M) | 1.0 / 1.0 |
| full | K96 seed 0, 5 iterations | 60.9 | 25.5 | 2.39 | 5e-4 (of 1.97 M) | 1.0 |

These are from one run with 14 fits in parallel on 32 threads; an earlier, less loaded run gave 3.1× (mini5 K24)
and 2.6× (full K96, 53.7 → 20.5 s/iter) for hmmlearn's plain scaling.

- **Plain hmmlearn scaling fails on real data:** full K24 seed 0 stopped with "forward pass failed with underflow"
  (some windows are so unlikely under every state that exp() of the whole frame is 0). `hmm_scaling.
  NormalizedScalingGaussianHMM` divides each frame's emission probabilities by their maximum and adds the offsets
  back to the log-likelihood; that is exact (the constants cancel in the scaled lattices, posteriors and xi), so it
  matches the log implementation (table; `tests/test_hmm_scaling.py`).
- mini5 K64 seed 0 fails in **both** implementations ("startprob_ must sum to 1 (got nan)", most likely an emptied
  state: 64 states on 6,961 windows). Not caused by scaling. Resolved 2026-11-18: an emptied restart is now replaced
  by the next restart seed and EM stops at the first NaN (SPEC, MitoPark protocol amendment 1); this fit then
  converges from restart seed 1 (265 iterations, 34 s including the stopped restart).
- Adopted: `implementation="scaling"` (the underflow-safe class) is the hmm_windows default from this commit on;
  `"log"` reproduces earlier runs and gives the same labels. GPU deferred (LABNOTES, compute).

### mini5 / dev30 / full, 2026-11-17 — centroid-speed cleanup (lab PC; `tracking.clean_track`, `scripts/rescore_speed.py`)

The video tracker swaps to another blob for a few frames: single-frame steps of 200–1,700 px in arenas ~1,000 px
across (≥ 50 px steps: 32 in the restricted arena, 7,630 = 1.8% of frames in 3D arena L), and in two arenas a
two-blob flicker forms a separate bump in the step histogram (restricted 13–25 px, 3D arena M 40–50 px). Real
movement decays smoothly and ends at 20–35 px/frame. Per recording: threshold T = end of the smooth decay of the
log step histogram (12.6–39.8 px/frame), a speed gate (a frame is valid within T × frames since the last valid one;
the radius grows, so the track re-locks), linear interpolation over gaps ≤ 15 frames (0.5 s), longer gaps unknown.

Full data, per part (frames rejected 0.4–2.1%):

| part | T px | rejected | unknown | window speed p99 / max px/s, raw → clean | IMU movement vs speed, Pearson r raw → clean | Spearman |
|---|---|---|---|---|---|---|
| restricted | 12.6 | 1,277 | 0 | 157 / 3,928 → 134 / 249 | 0.18 → 0.36 | 0.67 → 0.67 |
| open 1h45 | 31.6 | 2,423 | 1,095 | 5,394 / 25,713 → 248 / 434 | −0.01 → 0.36 | 0.40 → 0.42 |
| open 2h15 | 31.6 | 4,942 | 2,466 | 6,780 / 29,626 → 247 / 437 | −0.01 → 0.43 | 0.46 → 0.49 |
| 3D L | 39.8 | 9,270 | 897 | 5,887 / 26,100 → 289 / 1,188 | −0.03 → 0.14 | 0.45 → 0.49 |
| 3D M | 39.8 | 9,084 | 2,759 | 3,653 / 21,546 → 288 / 1,193 | 0.09 → 0.22 | 0.58 → 0.59 |
| 3D H part 1 | 31.6 | 5,149 | 3,581 | 3,646 / 26,087 → 124 / 355 | 0.06 → 0.37 | 0.47 → 0.47 |
| 3D H part 2 | 31.6 | 541 | 290 | 159 / 19,746 → 129 / 305 | 0.07 → 0.40 | 0.62 → 0.62 |

IMU movement = mean |body acceleration| per 0.3 s window; the IMU is independent of the video, so the rise in
Pearson r (rank correlation was already robust to the jumps) is the check that the removed steps were tracking errors.

Centroid-speed η² of every saved run, raw → clean (permutation null p99 unchanged, ≤ 0.012):

| data | runs | η² raw | η² clean |
|---|---|---|---|
| mini5 | AP exact p1 (K24) / pref×0.25 (K55) / p4 (K10); HMM K12 / K24 / K36 | 0.014 / 0.020 / 0.013; 0.013 / 0.016 / 0.017 | 0.182 / 0.223 / 0.118; 0.131 / 0.237 / 0.241 |
| dev30 | AP clara n=2000 (K71) seeds 0/1; HMM K12 / K24 / K24 seed 1 / K24 κ0 / K36 | 0.023 / 0.022; 0.013 / 0.022 / 0.021 / 0.021 / 0.025 | 0.125 / 0.128; 0.060 / 0.104 / 0.095 / 0.132 / 0.156 |
| full | AP clara (K230); HMM K24 seeds 0/1 | 0.024; 0.021 / 0.019 | 0.094; 0.074 / 0.054 |

All 31 runs: `ac-out-vega/rescored_speed_2026-11-17.tsv` (lab PC). η² rises with K (compare at matched K, Traps).
Bout ratio and entropy rate don't use speed and are unchanged.

### wildtype rounds 1 + 2, 2026-11-18 — mounting test (LABNOTES 4i; `scripts/mounting_test.py`)

Leave-one-animal-out arena classification (5 arenas, chance 0.2) from 30 s chunks: F = mean window histograms, V = usage
of an hmm_windows K24 vocabulary (25% of 5-min blocks, 2 inits, scaling); A = ARI between vocabularies fitted on
disjoint halves of the animals (3 splits). Mean ± SE over held-out animals (F, V) or splits (A).

| variant | R1 F | R1 V | R1 A | R2 F | R2 V | R2 A |
|---|---|---|---|---|---|---|
| legacy | 0.283 ± 0.011 | 0.315 ± 0.027 | 0.572 ± 0.029 | 0.284 ± 0.017 | 0.303 ± 0.018 | 0.578 ± 0.032 |
| legacy-animal | 0.291 ± 0.016 | 0.332 ± 0.023 | 0.607 ± 0.042 | 0.313 ± 0.017 | 0.327 ± 0.016 | 0.529 ± 0.020 |
| legacy-recording | 0.296 ± 0.020 | 0.282 ± 0.021 | 0.609 ± 0.044 | 0.306 ± 0.013 | 0.307 ± 0.013 | 0.545 ± 0.018 |
| world | 0.286 ± 0.012 | 0.248 ± 0.020 | 0.358 ± 0.011 | 0.383 ± 0.021 | 0.317 ± 0.016 | 0.526 ± 0.015 |

Round 1: 18 mice, 3.52 M windows (~293 h); round 2: 13 mice. Wall time: round 1 75 min, round 2 63 min (28 fits each,
12 workers). No variant passes the pre-registered rule in either round; legacy stays. Results JSON:
`ac-out/wt1/mounting_test.json`, `ac-out/wt2/mounting_test.json` (lab PC).

### mini5 / dev30 / full, 2026-11-19 — sparse kNN affinity propagation (DEV-003; commit fef454e)

`ap_knn`: AP with messages only on the k-nearest-neighbour emd graph plus self (Frey & Dueck 2007, sparse form;
memory O(N·k)), MATLAB preference rule (global min similarity; from 2 M random pairs when N is large), damping 0.9,
≤ 1000 iterations, sklearn's exemplar refinement, labels = nearest exemplar. `levels: 2` runs exact AP on the
level-1 exemplars. `ac-bench --grid knn_mini / knn_dev / knn_full` (lab PC, container; `ac-out/knn-ap/`). Until 07:20
the MitoPark refit ran alongside (load average up to 68 on 32 threads), so fit times are upper bounds. ARI is against
exact AP on mini5 (seed ceiling 0.993); dev30 and full have no exact AP, so there it is against sampled AP (CLARA
n = 2000, itself seed ARI 0.35 on dev30): agreement with a noisy reference, not fidelity.

| set (N windows) | k | K | ARI vs reference | converged | fit s | peak GB | session acc |
|---|---|---|---|---|---|---|---|
| mini5 (6,961) | 10 / 30 / 100 / 300 | 636 / 272 / 100 / 41 | 0.04 / 0.08 / 0.19 / 0.41 | k10 no, rest yes | 5–41 | 1.6 | 0.53 / 0.44 / 0.47 / 0.46 |
| mini5 | 1000 (N/7) | 25 | **0.90** | yes | 75 | 1.7 | 0.39 |
| mini5 | 6960 (complete graph) | 25 | **0.91** | yes | 668 | 4.9 | 0.34 |
| mini5 | exact AP (reference) | 24 | 1 | | 100 | 2.4 | 0.36 |
| dev30 (41,762) | 30 / 100 / 300 / 1000 | 1642 / 597 / 231 / 106 | 0.05 / 0.12 / 0.23 / 0.33 | none (cap) | 99 / 272 / 674 / 2278 | 1.6–4.3 | 0.46 / 0.45 / 0.43 / 0.45 |
| full (226,724) | 100 / 300 | 3410 / 1315 | 0.09 / 0.15 | none (cap) | 1654 / 2794 | 3.2 / 6.9 | 0.37 / 0.40 |

Also: k100 with seed 1 gives the same K (mini5 97, dev30 597); preference × 4 / × 16 at k100 on mini5 gives K 99 / 101
(unconverged). Two levels with the MATLAB preference collapse: K 4 / 2 (mini5 k30 / k100), 5 / 4 (dev30 k100 / k300),
17 / 7 (full); a level-2 preference × 0.1 / × 0.03 on mini5 gives K 8 / 19 with ARI vs exact AP 0.31 / 0.42.

**Split-half stability** (`ac-stability --knob k`, dev30, interleaved 300 s blocks as the HMM curve above, 3 seeds,
27 min wall):

| k | K of the half-models | ARI A vs B, mean ± SE | HMM at about the same K |
|---|---|---|---|
| 1000 | 49–73 | 0.44 ± 0.01 | K48 0.50 ± 0.03 |
| 600 | 66–70 | 0.40 ± 0.01 | K64 0.50 ± 0.01 |
| 300 | 111–118 | 0.39 ± 0.01 | — |

Findings:
1. **K is set by k, not by the preference.** K·k/N stays between 0.9 and 1.8 for k ≤ 300 on all three sets (3.6 at
   mini5 k1000): an exemplar can only
   collect windows that have it among their k neighbours. So the number of clusters is a graph parameter and grows
   with N at fixed k, like sampled AP's.
2. **Fidelity to exact AP comes back only as k approaches N/K** (k300 0.41, k1000 = N/7 0.90). For a vocabulary of
   K 24–96 at MitoPark design B size (428k windows) that means k of at least 7,000–27,000 (K·k/N ≥ 1.5), i.e.
   3–11 × 10⁹ edges at ~32 bytes each (90–370 GB; arithmetic, not run). The N² cost returns.
3. At feasible k on dev30 and full, no fit converged within 1000 iterations, and the one-level partitions share little
   with sampled AP (≤ 0.33) or the HMM (≤ 0.20). Session sensitivity at matched K is no better than the HMM's (dev30 K106
   0.45; HMM K24 0.46–0.47).
4. Two-level AP needs a second preference with no rule to set it; tuned on mini5 it lands as far from exact AP (0.42)
   as exact AP at another preference is (p0.5 vs p1: 0.45; p2 vs p1: 0.48).
5. Split-half ARI 0.39–0.44 at K 50–115, below the HMM's 0.50 at K 48–64.
