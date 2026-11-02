# Benchmarks and metrics

Goal: every change to the pipeline is judged by the same automated numbers, on the same datasets,
recorded with the git commit. Human review answers the question the numbers can't: are the clusters real behaviours?

## Datasets

| name | what | windows | built by |
|---|---|---|---|
| `mini5` | mouse 021125_20, 5 min from the middle of each of the 7 parts | 6,961 | `scripts/make_mini_dataset.py --minutes 5` |
| `full` | mouse 021125_20, all parts | 227,606 (raw count) | — |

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
| external | `centroid_speed.eta2` vs `eta2_null_p99` | variance of video-tracked centroid speed explained by cluster label | video tracking is independent of the IMU; eta² above the permutation null = clusters carry locomotion information |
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
