# Literature: unsupervised behaviour from continuous kinematics, and disease-vs-control comparisons

Compiled 2026-11-02 for the AccelCluster Python port. Goal context: how behaviour space changes longitudinally
in a disease model (MitoPark-type progressive dopamine loss) vs controls. "Verified" means the claim was checked
against the source in this session. Everything else is marked as from memory.

## 1. Where this pipeline comes from

**Klaus et al. 2017, Neuron 95:1171** ("The spatiotemporal organization of the striatum encodes action space",
Costa lab; Paixão is an author, and the MATLAB clustering utilities are "(C) Vitor B. Paixão, 2017, Champalimaud").
Verified from the paper text:
- Features: (1) body acceleration (BA; movement vs rest), (2) gravitational acceleration along the
  anterior-posterior axis (GAAP; posture, e.g. rearing), (3) **video** rotation angle φ (body/head orientation).
- Binned at 300 ms, discretised into per-bin histograms, earth mover's distance (Rubner et al. 2000),
  affinity propagation (Frey & Dueck 2007).
- Some clusters were labelled by eye (e.g. rearing, rest); others were "difficult to fully describe".

Our current features: −x_GA (≈ GAAP), −z acceleration, −gyro z (replaces video φ), log total BA. The video-derived
rotation feature of the original method is gone; that may relate to locomotion mixing in large clusters
(first review round, 2026-11-02).

The Champalimaud Foundation lists a project "Behavior phenotyping using motion sensors" in **MitoPark** mice
(movement + sleep, biomarkers of progressive DA-neuron loss; no group or publications named on the page).

## 2. Method families

| family | examples | how | time structure | scales to many animals/sessions | notes |
|---|---|---|---|---|---|
| window histograms + exemplar clustering | Klaus 2017; **this pipeline** | fixed 300 ms windows → feature histograms → EMD → affinity propagation | none (windows independent) | no: O(N²) memory | K set by AP preference, not learned |
| state-space / HMM | MoSeq (Wiltschko 2015, depth video AR-HMM); **keypoint-MoSeq** (Weinreb 2024 Nat Methods 21:1329); HMMs for accelerometers (Leos-Barajas 2017 MEE 8:161) | latent discrete states with (auto-regressive) emissions; durations from data | explicit | yes (linear in data) | keypoint-MoSeq reports better transition detection than B-SOiD, VAME, MotionMapper (verified, full text: §6.1); a "stickiness" prior sets the timescale |
| change points + mixture | DISSeCT (Fayat 2025 PLoS Biol; head IMU only, verified: §6.2) | kernel change-point segments of variable length → 240 features → PCA → GMM (BIC) → optional categorical HMM on the cluster sequence | segments of variable length; HMM over clusters | yes (CPU, ~5 min for 8.6 h) | first unsupervised rodent mapping from IMU alone; validated by blind video labels and in a 6-OHDA/L-DOPA mouse model |
| embed then cluster | MotionMapper (Berman 2014; wavelets → t-SNE → watershed, from memory); B-SOiD (Hsu & Yttri 2021 Nat Commun; UMAP → HDBSCAN → random forest for all frames, verified); VAME (Luxem 2022 Commun Biol; RNN-VAE → motifs, verified) | non-linear embedding, density clustering, then a classifier/encoder to label everything | via wavelets / RNN | yes, through the classifier/encoder | B-SOiD: >90% agreement of the RF with HDBSCAN labels on held-out frames (verified) |
| supervised / active learning | A-SOiD, SimBA, DeepEthogram (from memory) | train on labelled examples | varies | yes | use when target behaviours are known |

Accelerometer-specific: Leos-Barajas et al. 2017 argue HMMs are the main tool for the serial dependence in
accelerometer data (supervised and unsupervised; shark and eagle case studies). They warn that unsupervised states need
not map to named behaviours (verified). I did not find a rodent IMU study using MoSeq-style AR-HMMs, so applying one to
our IMU would be new and needs its own validation. The closest rodent precedent is DISSeCT (§6.2): change-point
segments of head IMU data clustered with a Gaussian mixture, not an AR-HMM.

## 3. Disease-model and group-comparison applications

- **Berezhnoi et al. 2025, eNeuro** (bioRxiv Dec 2024): keypoint-MoSeq in 6-OHDA and **MitoPark** mice (verified).
  Syllable *usage* and *kinematics* both changed. Syllable **velocity was the more sensitive measure**: fast syllables
  were affected first, at early stages. L-DOPA restored velocity but not usage or transition probabilities. Not
  confirmed whether the design followed the same animals longitudinally.
- **Wiltschko et al. 2020, Nat Neurosci 23:1433**: MoSeq on ~700 mice across a drug panel (verified). Syllable-usage
  signatures distinguished almost all drugs/doses better than standard measures. Used in an autism model to find on- and
  off-target effects.
- **Luxem et al. 2022 (VAME)**: motif usage distinguished APP/PS1 (Alzheimer) from wild type when human observers
  could not (verified, preprint wording). Follow-up: Miller et al. 2024 Cell Reports (App knock-in models).
- Group statistics in the MoSeq lineage: per-syllable usage tests (Mann–Whitney U + Benjamini–Hochberg), plus
  classifiers/LDA on usage vectors (verified in a 2024 PNAS MoSeq study; exact paper not pinned down).
- MitoPark course: motor deficits begin around 12–14 weeks and become severe by 16–24 weeks (one source, verified).

## 4. Implications for this project

1. **One shared vocabulary.** For longitudinal disease-vs-control comparisons, all methods above fit one model (or one
   classifier) on data pooled across animals, genotypes and time points, then label everything with it. Clusters fit
   per session or per group can't be compared. For us: the library must be fit on a sample balanced by **animal ×
   genotype × time point × arena**, not only by recording part. It must be stable, and our sampled AP currently isn't
   (DEV-003).
2. **Report kinematics within clusters, not just usage.** In the closest disease study (MitoPark/6-OHDA), velocity
   within syllables changed earlier than usage. Our pipeline should output per-cluster kinematic summaries (e.g. body
   acceleration intensity, angular velocity) per session.
3. **Model time explicitly.** Our label sequence has strong temporal structure (entropy rate 2.74 vs 4.13 bits under
   shuffle). State-space models use it and learn durations; fixed 300 ms windows don't. An HMM/AR-HMM on our features is
   a precedented candidate (HMMs: accelerometer literature; AR-HMM: MoSeq) to benchmark against AP.
4. **Restore an orientation/locomotion signal.** Klaus 2017 used a video rotation feature. Video centroid tracking exists
   for every frame of our data, so adding a video-derived feature has precedent in the method this pipeline is based on.
5. **Statistics for a longitudinal design** (standard statistics, not drawn from the papers above): usage vectors are
   compositional (sum to 1), so analyse log-ratio (CLR) transformed usage. Use mixed-effects models with an animal random
   effect and genotype × age (+ arena) fixed effects, BH correction across clusters, and leave-animal-out cross-validated
   classifiers to track separability over age. I found no paper using CLR + mixed models on MoSeq-type usage, so this
   would be our choice and must be justified as such.
6. **Confounds.** Arena type changes behaviour (restricted / open / 3D arenas in our data), and sessions differ in
   length and data loss. Keep the protocol identical across time points or model arena as a covariate.

## 5. Choosing K and grouping clusters (added 2026-11-03)

Question: should the number of behaviours stop growing with recording length, and can the level of detail be found
algorithmically rather than chosen by hand? Context: our sampled AP gave K = 26 / 71 / 230 on mini5 / dev30 / full
(DEV-003, BENCHMARKS "full").

### 5.1 Why K grows with N

- **MoSeq says it outright.** Wiltschko 2015 (Neuron 88:1121, verified): "as the amount of data fed to the algorithm
  increases, the number of discovered modules necessarily rises." They report "~60 reliably-used behavioral modules";
  "51 modules explained 95 percent of imaging frames, and 65 modules explained 99 percent". Model-free changepoint blocks
  had a mean of 358 ms (SD 495 ms), and module durations were *compared* with them afterwards, not fitted to them
  (verified).
- **Keypoint-MoSeq doesn't fix this either; it reports at a fixed resolution.** κ was "adjusted separately for each dataset to ensure a
  median state duration of 400 ms", and "we excluded rare states (frequency < 0.5%) from downstream analysis" (Weinreb
  2024, verified). Both the duration target and the usage cut-off are set by hand.
- **MotionMapper:** >100 stereotyped behaviours in flies (Berman 2014, J R Soc Interface 11:20140672, verified at
  abstract level). The count follows from the embedding's density smoothing (from memory).
- **Klaus 2017** (verified, Methods): AP "with the preference parameter set to 0.5 (similar results were obtained over a
  wide range tested; the particular value was chosen to maximize the accuracy of cluster separation … while maintaining
  a stable number of behavioral clusters)". So in the original method the resolution was tuned by hand, and partly on the
  outcome.
- **Why it happens:** any objective with a fixed per-cluster cost (AP's preference) gains more by splitting a common
  behaviour as N grows. A Dirichlet-process prior expects K ≈ α·log N (Antoniak 1974, standard result, from memory).
  Likelihood criteria (BIC) keep adding states on real data, because real data are never exactly a finite mixture (from
  memory). Our `scaled` preference (sample min × n/N, `cluster.py`) also shrinks the per-cluster cost with N, which adds
  further growth.

Reading: the repertoire of *distinct* behaviours should level off, but methods measure "distinguishable at this
resolution", which keeps rising with data. Rare behaviours also appear in longer recordings (long tail). A fair test is
a K-vs-N saturation curve at fixed resolution, on nested subsamples of the full data.

### 5.2 Grouping clusters

Two kinds of grouping exist, and they answer different questions:

- **By kinematics (what it looks like).** Klaus 2017 (verified) computed a cluster×cluster "behavioral similarity" from the
  mean histograms of the clusters with the same EMD similarity and showed it correlates with striatal ensemble similarity.
  Our `ac-results` stage ports this matrix (`Cluster2MotionJT2`). In Berezhnoi 2025 (§3), within-syllable velocity was the
  earliest MitoPark readout, so a cluster's kinematic profile is also a measurement.
- **By transitions (when it happens).** Berman 2016 (PNAS 113:11943, verified): an information bottleneck on the
  transition matrix that predicts behaviour τ steps ahead groups 117 behaviours for K = 2–25. The partitions are tree-like
  ("new clusters largely result from subdividing existing clusters"), and the groups come out "spatially contiguous in the
  behavioral map", so transition groups are also kinematically similar. They don't choose a single K: Fig. 1 uses 6
  clusters without justification. Wiltschko 2015 sorts modules by spectral clustering of the transition matrix (verified).
  VAME groups motifs into "communities" on the transition graph (from memory, not verified).

### 5.3 Data-driven resolution criteria

None of these is parameter-free. Each swaps a hand-set resolution for a stated criterion, which can be fixed before
looking at the outcome.

| criterion | idea | source | what it would choose for us |
|---|---|---|---|
| stability under resampling | fit on two halves/subsamples, transfer labels, compare; choose K where agreement is highest relative to a random-labelling baseline | Ben-Hur et al. 2002 (PSB); Lange et al. 2004 (Neural Comput 16:1299) — verified at abstract level | K of the fine vocabulary |
| persistence across scales + robustness | sweep a continuous resolution (Markov time) on a graph; keep partitions that stay optimal over a long range of the scale **and** are reproducible across optimiser runs (low variation of information) | Markov stability: Delvenne et al. 2010 (PNAS 107:12755); Lambiotte et al. 2014 (IEEE TNSE); Schaub et al. 2012 (PLoS ONE 7:e32210) — verified at abstract level | coarse groups of fine clusters, on a kinematic-similarity graph or on the transition graph; can return several robust levels |
| timescale separation | eigen-spectrum of the transition matrix; an isolated slow eigenvalue marks a split into metastable groups, found by thresholding the slow eigenvector | Costa et al. 2024 (PNAS, *C. elegans*) — verified | coarse behavioural states from the HMM/cluster transition matrix |
| density persistence | build the full density hierarchy; select the clusters with the most "excess of mass" (persistence) | HDBSCAN, Campello et al. 2013 (PAKDD) — verified from secondary sources | flat clusters directly; still needs `min_cluster_size` |

Caveats from the sources: Costa 2024 is "mostly data-driven" but stops subdividing "for interpretability" (verified), and
PCCA+ (Deuflhard & Weber 2004) assumes the user gives the number of metastable sets (verified from secondary sources).
A data-driven method may also find **several** robust levels rather than one; the honest output is a hierarchy with
its robust levels marked.

### 5.3b Clusterwise stability (added 2026-11-03)

Hennig 2007 (Comput Stat Data Anal; via the fpc::clusterboot documentation, verified): per-cluster stability =
mean Jaccard similarity of a cluster to its best match in resampled data. ≥ 0.75 stable; 0.6–0.75 "patterns in the
data, but which points exactly should belong to these clusters is highly doubtful"; < 0.6 not to be trusted. ≤ 0.5 as
"dissolved" is from Hennig 2008. The docs warn that stable is not the same as valid. Use: judge fine clusters one by one
instead of the whole partition, so a small reproducible cluster survives among unstable neighbours.

### 5.4 Implications

1. Choose resolution by a criterion fixed in advance (stability, persistence, timescale gap), **never** by maximising
   session, arena or genotype discrimination. That would be circular, which Klaus 2017's preference choice partly was.
2. Two-level design: a fine vocabulary (K by resampling stability) → coarse groups (Markov-stability or spectral
   robust levels on the kinematic and transition graphs) → report usage and within-cluster kinematics at every robust
   level.
3. Validate with a K-vs-N saturation curve at fixed criterion; levelling off is evidence the vocabulary describes the
   behaviour and not the recording length.

## 6. Full-text reviews: keypoint-MoSeq, DISSeCT, Leos-Barajas 2017 (added 2026-11-19)

All three read in full; local copies in the work folder's `papers/`. Everything in §6.1–6.3 is verified against the
full text unless marked otherwise.

### 6.1 Keypoint-MoSeq (Weinreb et al. 2024, Nat Methods 21:1329)

**Method.**
- Model: a switching linear dynamical system. Discrete syllables (sticky HDP prior, weak-limit truncation N = 100,
  γ = 1,000, α = 100) drive an AR(3) process on a low-dimensional pose (PCA of egocentric keypoints, PCs to 90% of
  variance: 4–6). Pose plus latent centroid and heading generate the keypoints through a heavy-tailed (Student-t) noise
  model, whose per-frame, per-keypoint scale prior is set from the tracker's confidence.
- Why the hierarchy: keypoint jitter (frame-to-frame errors about as large as the spread between human labellers) made
  plain AR-HMM MoSeq on keypoints flicker. Low-pass, median and Gaussian smoothing did not fix it, and smoothing also
  blurred real transitions.
- Fitting: Gibbs sampling in two stages. First an AR-HMM on fixed PCA trajectories (keypoints with confidence < 0.5
  interpolated, small uniform noise added), then the full model initialised from it, run for 500 iterations. Takes
  30–60 min per 5 h of data on a consumer GPU; cost is linear in data.
- Timescale and number of syllables: κ is tuned per dataset to a median syllable duration of 400 ms (depth MoSeq's
  changepoint timescale), and states used < 0.5% of the time are dropped.
  - About 25 syllables from 2D keypoints and about 50 from depth video.
  - 3D keypoints split rears and turns more finely, but transition timing stays the same.
- Run-to-run variability: seeds give different segmentations. Runs are ranked post hoc by an expected marginal
  likelihood (EML): the mean log-likelihood of the other runs' pose trajectories under one run's AR parameters.
  - EML is lowest for outlier runs and correlates with a run's mean NMI to the other runs (P = 0.005), so it picks the
    run closest to the consensus.
  - The alternative they offer: analyse the whole ensemble.
  - Held-out likelihood is intractable for this model.

**Validation (the part most relevant to us).** There is no single accuracy number; instead there are several
orthogonal checks, each repeated over 20 model fits:
- **Changepoint alignment.** A model-free change score (z-scored frame-to-frame speed of the smoothed, egocentric
  keypoints) is averaged around state onsets.
  - Keypoint-MoSeq onsets sit on change-score peaks; B-SOiD, VAME and MotionMapper onsets don't.
  - Median state duration is 33–100 ms for those three methods vs about 400 ms for keypoint-MoSeq.
- **Head IMU as the independent signal.** Setup: 5 mice, 52 sessions, 50 h; tethered BNO055 at 100 Hz; synced to
  video by IR LED codes.
  - Jerk (rate of change of acceleration smoothed with a 50 ms Gaussian) and angular speed peak at keypoint-MoSeq
    onsets, and they change asymmetrically: different before vs after the onset.
  - Around the other methods' onsets these signals rise and fall symmetrically or don't change.
  - IMU signals were centred per session "to control for implant geometry and chip calibration".
- **Rears**, defined from depth height: keypoint-MoSeq has about 2 transitions per rear (in and out); B-SOiD has 5–10.
- **Content.** All four methods decode coarse kinematics (height, speed, turning) about equally well from the state
  sequence (spline + ridge regression, 5-fold CV). The methods differ in their boundaries, not their content.
- **Dopamine** (dLight in DLS; data from Markowitz 2023): dopamine rises at keypoint-MoSeq onsets. For the other
  methods, dopamine aligned to state onsets looks like dopamine aligned to random times within the state.
- **Human labels.** Two labelled datasets, scored by NMI, homogeneity, ARI and purity; keypoint-MoSeq scores higher,
  but the advantage is "modest overall".
  - The DeepEthogram open-field set (Bohnslav 2021): 20 videos labelled locomote / rear / face groom / body groom,
    **video only**.
  - The CalMS21 social set.
- **Caveat on the statistics:** P values are Mann–Whitney tests over model fits of the same recordings. They measure
  how much the method varies, not variation between animals.

**Limits the authors state:** one timescale only (no nested levels); the output is probabilistic, not one fixed
description; rare behaviours may be missed.

### 6.2 DISSeCT (Fayat et al. 2025, PLoS Biol 23:e3003431)

The authors call it the first unsupervised rodent behaviour-mapping pipeline that uses inertial data alone. They list
our pipeline's origin, IMU + video features with affinity propagation (Klaus 2017; Alcacer et al., Costa lab,
dyskinesia), as one of only two earlier unsupervised IMU approaches.

**Method.**
- Data:
  - Rats: 4 animals, wired MPU-9250 at 300 Hz (±2 g, ±1000 °/s), 8 h 38 min, with 5-camera 3D pose for validation.
  - Mice: 16 CD-1 (8 male, 8 female), wireless WEAR v2.1 board from the Champalimaud hardware platform (MPU-9250,
    200 Hz, ±2 g, ±1000 °/s).
- Pre-processing:
  - Accelerometer and gyro offsets are calibrated for each board (50 static positions on a robot arm).
  - Head tilt (gravity) comes from an extended-Kalman-filter attitude estimate that combines accelerometer and gyro.
    This is their earlier, validated method (Fayat 2021), not a high-pass split.
  - Movement acceleration = measured acceleration minus the gravity estimate.
- Stage 1, segmentation:
  - Kernel change-point detection (Gaussian RBF kernel, PELT, linear time) on z-scored gravity and angular velocity.
    It detects changes in the whole distribution, not only the mean or variance.
  - The penalty is set by hand for a median segment of about 350–377 ms (MoSeq's timescale): λ = 14 for rats, 9 for
    mice.
  - Rats: 44,322 segments (median 377 ms, mean 701 ms) in about 5 min on a CPU.
- Stage 2, clustering:
  - 240 features per segment: signal statistics, tilt and azimuth changes, wavelet power of angular velocity and
    movement acceleration.
  - Then z-score → PCA (30 PCs, chosen by cross-validation) → outlier removal.
  - Outliers: robust z > 35, i.e. long immobility, vigorous movements and wet-dog shakes; 1.7% of segments.
  - Then a GMM with covariance type and K (5–100) chosen by BIC, 10 initialisations each: 48 clusters in rats, 33 in
    sham mice.
  - Three high-variance "sparse" components absorb rare vigorous movements.
- Fixed windows vs change points. The comparison used 700 ms fixed windows with the same downstream steps.
  - With immobility included, fixed windows had the higher GMM log-likelihood: immobility splits into many windows that
    are easy to model.
  - After removing immobility, change-point segments fit better.
  - My caveat: likelihoods over different segmentations are not strictly comparable.
- A post hoc categorical HMM on the cluster sequence (hmmlearn, BIC → 16 states) does two things:
  - merges left/right mirror-image clusters;
  - splits clusters by context, e.g. rearing vs head-up with front paws down.

**Validation.**
- **Blind video labels.** An observer labels video snippets (≥ 7 frames) from two samples: the 100 segments with the
  highest posterior per cluster, and a random 10% of segments. Purity is the share of the most common label.
  - Top-100 sample: every non-sparse cluster ≥ 0.5, and two-thirds > 0.8.
  - Random sample: lower purity (more ambiguity near cluster boundaries).
- **Against keypoint-MoSeq on the same rats** (κ tuned to a 367 ms median, best of 6 fits by EML): ARI 0.19.
  - DISSeCT resolves head-centred behaviours more finely: orienting, grooming components, scratching, wet-dog shakes.
  - Keypoint-MoSeq resolves locomotion more finely, using trajectory information.
- **Cost:** DISSeCT on a CPU ran about 5× faster than keypoint-MoSeq on a GPU. By their estimate, keypoint-MoSeq at IMU
  sampling rates would cost ≥ 50× more.

**Disease model: unilateral 6-OHDA in the medial forebrain bundle; 12 PD mice, 4 sham.**
- Schedule: weekly 30-min sessions in weeks 2–4. Daily L-DOPA from week 5; sessions in weeks 5–6 ran from 10 min before
  to 60 min after injection.
- A GMM fitted to **sham mice only** labels every mouse.
- **Score under sham model (SUSM):** a mouse's mean segment log-likelihood under the sham GMM. Each sham mouse is scored
  by a model trained on the other shams (leave-one-out).
  - Before L-DOPA, SUSM is only slightly lower in PD mice. During dyskinesia it is much lower.
  - It correlates with rotations (r = −0.89), and SUSM before L-DOPA predicts later dyskinetic rotations (r = −0.71).
- **Cluster usage:**
  - PD mice overuse an immobility cluster and a slow olfactory-exploration cluster with turns toward the lesion side.
  - Under L-DOPA, five clusters of turns away from the lesion side take over.
  - Within an upward-pitch cluster, PD segments shift along head roll: a subtle change inside a single cluster.
- **Model-free IMU metrics used alongside:** immobility (smoothed gyro norm < 20 °/s), turns per minute, a ~10 Hz
  sniffing score.
- **Generalisation (authors' view):**
  - The GMM depends on IMU placement and orientation, so "consistent sensor placement is therefore critical" across
    animals.
  - Behaviour in new conditions can be forced onto an old model's clusters; check with cross-likelihood and retrain if
    needed.
- Code (Zenodo) and the rat IMU + 3D pose data (EBRAINS, doi 10.25493/8ATR-V87) are public.

### 6.3 Leos-Barajas et al. 2017 (Methods Ecol Evol 8:161)

A review of HMMs for animal accelerometer data, with two unsupervised examples:
- Eagle: a 2-state HMM on minimum specific acceleration, with wind driving the transition probabilities.
- Shark: a 2-state HMM on 1 s ODBA with nonparametric emissions, with time of day and tide driving the transitions.

Points that apply to us:
- **Serial dependence.** Classifying windows as if they were independent and then running statistics on the labels
  overstates how much information the labels carry, and can give spurious results.
- **Interpretation.** Unsupervised states "may not map to specific behaviours", and what they mean depends on the metrics
  fed in. Posture from static acceleration is the most directly interpretable metric.
- **Number of states:**
  - Information criteria "tend to favour models with more states than would be expected based on biological
    intuition".
  - Extra states often absorb structure the model leaves out: individual differences, covariates, within-day variation,
    outliers, violations of the Markov assumption.
  - Advice: don't follow AIC/BIC blindly; compare the plausible models and see what the extra states capture.
- **Multistage analyses** (decode states, then regress them on covariates) carry two problems:
  - uncertainty in the states isn't propagated;
  - decoded states are serially correlated.
  - They prefer joint models: covariates on the transition probabilities (multinomial logit) and random effects for
    individuals.
- **Practice and extensions:**
  - Check models with pseudo-residuals, and start the likelihood maximisation from several points.
  - Hidden semi-Markov models allow non-geometric dwell times (e.g. long rests).
  - Hierarchical HMMs model composite behaviours.

### 6.4 What this means for us

Nothing here argues for changing the pre-registered MitoPark analysis. What the three papers add (none of it run):

1. **Test whether our state boundaries are behavioural transitions, not just whether states persist.** Bout ratio only
   measures persistence; none of our metrics tests the boundaries themselves. Keypoint-MoSeq's main validation is an
   independent change signal averaged around state onsets, plus an asymmetry score. Our version:
   - Average two signals around HMM state onsets, compared with random times within the same states and with sampled
     AP:
     - **Video centroid speed and heading change:** an independent sensor, and the cleaned track already exists.
     - **200 Hz gyro norm and jerk:** same sensor, but the histogram features can't see order within a window.
   - Our transitions sit on the 300 ms window grid, so expect smearing of up to ±150 ms.
   - The check is genotype-blind and cheap.
2. **Seed dependence is expected, and the published answers are consensus or ensemble.** Keypoint-MoSeq ranks runs by
   a consensus-like score (EML) or analyses the whole ensemble; DISSeCT kept the best of 6 keypoint-MoSeq fits by EML.
   For design B this is precedent for two options:
   - (a) average the readout over seeds and eligible models;
   - (b) choose one model by a consensus criterion stated in advance (e.g. highest mean ARI to the other seeds), instead
     of the current "most stable states".
   - Leos-Barajas's point about propagating state uncertainty favours (a). Either has to be fixed before unblinding.
3. **Every method sets its timescale by hand.**
   - Keypoint-MoSeq tunes κ to 400 ms; DISSeCT tunes a change-point penalty to about 350–377 ms; ours comes from the
     fixed 300 ms window.
   - Our κ = 100 adds about 100 pseudo-counts to each diagonal entry of the transition prior (MAP EM, `HMMWindows`).
     That is small next to the transition counts at our data sizes (my inference), consistent with κ 0 vs 100 giving
     the same bout ratio (1.73 vs 1.74; BENCHMARKS). So at κ = 100 our timescale comes from the window size and the
     data.
   - This isn't a problem for the protocol, but descriptions shouldn't suggest that κ sets our timescale.
4. **Likelihood as a deviation score and a QC score.**
   - DISSeCT's score under a control-only model (mean log-likelihood, leave-one-animal-out for controls) is one global
     readout of "how unlike healthy behaviour". For MitoPark it needs genotype, so it could only be an exploratory
     amendment after unblinding.
   - The genotype-blind version: each session's mean per-window log-likelihood under the vocabulary model. This is the
     novelty flag in HANDOFF item 6 (and the student's rejection option), and it might flag board-off sessions
     automatically.
   - Test: do 021626_2_mitop week 8 and 042425_2lc week 14 score as outliers?
   - Caveat: DISSeCT's PD signal before L-DOPA was small, and its strongest signal (rotation) comes from a unilateral
     lesion. MitoPark loss is bilateral and progressive.
5. **Mounting and tilt.**
   - DISSeCT calibrates each board's offsets and estimates tilt with an attitude filter that uses accelerometer and
     gyro.
   - Our 0.5 Hz high-pass split can't separate tilt changes faster than about 0.5 Hz from movement: fast head rotations
     (e.g. rear onsets) partly appear as body acceleration, and the pitch estimate lags. This is a standard filter
     property, not measured on our data, and our vertical readout rests on that pitch.
   - DISSeCT also stresses that cluster models depend on sensor placement. That agrees with our mounting rule
     (per-animal alignment, never per-session z-scoring). Keypoint-MoSeq centred IMU signals per session only for
     validation; doing that to our features would remove real posture changes.
   - A candidate for a future feature iteration, not for the pre-registered run.
6. **Video review design.** Take DISSeCT's protocol: two samples per state (most probable windows and a random sample),
   blind labels, purity per state, and expect lower purity on the random sample. Show bouts with context, since one
   300 ms window is only 9 video frames.
7. **Number of states.** DISSeCT's BIC choice and Leos-Barajas's warning against information criteria both support
   choosing by stability rather than likelihood. Leos-Barajas's explanation (extra states absorb differences between
   individuals) suggests a genotype-blind check of the MitoPark vocabulary: states whose windows come mostly from one
   animal, i.e. mounting or individual states.
8. **Agreement across sensors is low even for good methods.** DISSeCT vs keypoint-MoSeq on the same rats: ARI 0.19. If
   our IMU states are ever compared with video-based labels, compare transition timing or behaviour categories, not
   partition ARI.
9. **Labelled data.**
   - Keypoint-MoSeq's labelled open-field benchmark is video only (DeepEthogram).
   - The only public rodent IMU + video set among these papers is DISSeCT's rats. It differs from ours (wired, 300 Hz,
     ±2 g, different mounting), so our fixed bin edges won't transfer directly.
   - Not checked: whether their snippet labels are public.
10. **AR-HMM on raw IMU (SPEC candidate 3).** Keypoint-MoSeq's AR-HMM stage is the template. Given DISSeCT's ≥ 50× cost
    estimate at IMU rates and our ~890 h, cost is the first question. DISSeCT's change points + per-segment features +
    mixture is the cheaper IMU-native alternative.
11. **Leads, not read:**
    - Alcacer et al. (Costa lab): Klaus-style IMU + video AP clustering of L-DOPA dyskinesia, cited by DISSeCT.
    - Mimica et al.: rat pose mapping that uses IMU head orientation.

## 7. Precedent for the vertical measure (added 2026-12-25)

Read in full text unless marked. Search: web plus Europe PMC / PMC open texts; a targeted search, not a systematic review.

**Vertical behaviour declines early in MitoPark mice.**
- **Galter et al. 2010** (Genes Brain Behav 9:173): "vertical movements decline earlier and faster than horizontal
  movements". Beam breaks 7.5 cm above the floor, 60 min, 7–8 littermate pairs per age. MitoPark vs control, vertical /
  horizontal: 12 weeks ~50% / 75%; 24 weeks ~25% / 50%; 40 weeks ~10% / 25%. At 6 weeks both were *higher* than controls.
  Age × genotype for vertical F(4,65) = 7.41, P < 0.0001. Read as axial, postural impairment. **The main citation for
  why we measure this.** Separate animals per age as far as the text says; ours are followed over weeks.
- **Chen et al. 2019** (J Neurochem 150:56): open-field locomotion and rearing impaired from 10 weeks, rotarod only from 16.
- **Willard et al. 2015** (Neuroscience 301:254; abstract only): with gradual 6-OHDA depletion in mice, rearing fell linearly
  with dopamine, while locomotion held until ~70% was lost.

**Gravity on the head as posture.**
- **Klaus et al. 2017** (Neuron 95:1171), the pipeline's origin: GA_AP, gravity along the anterior-posterior axis of a head-mounted
  accelerometer (0.5 Hz low-pass), "captures changes in posture, e.g., during rearing". Checked against vertical head
  position in video: R² = 0.72–0.76, n = 2 mice. **The same quantity as ours**; a fixed cutoff and levelling are our additions.
- **Fayat et al. 2025, DISSeCT** (§6.2): head pitch separates behaviours: rapid head rotations in grooming at head pitch
  **< −45°**, in rearing > 0°, sniffing locomotion ~40° down. Supports pitch as readout, and **warns that "pitched down" includes
  grooming and floor sniffing**, as our video shows.
- **Venkatraman et al. 2010** (J Neurophysiol 104:569; abstract only): rearing, grooming, eating and rest recognised from a
  head-mounted accelerometer in mice (neural network on scored video, no angle).
- **Pasquet et al. 2016** (Sci Rep 6:35689), **Fayat et al. 2021** (Sensors 21:6318): head tilt from head IMUs in rats; with
  offset calibration and a tuned attitude filter, < 1.5° mean error against motion capture. Their filters use the gyro; ours
  is accelerometer-only.

**Levelling per animal.**
- **Kawatsu et al. 2010** (EURASIP J Adv Signal Process, 732586; title and search summary only): attachment angles of loggers on
  sharks estimated per animal and corrected. **Gunner et al. 2021** (Anim Biotelemetry 9; abstract and search summary only): dead-reckoning
  code that rotates tag data by pitch/roll/yaw offsets. **Shepard et al. 2008** (Endang Species Res 10:47; abstract only): static
  acceleration as posture. So correcting the attachment angle is standard practice in biologging; no rodent head-IMU
  paper found that levels on flat-floor walking as we do.

**Vertical exploration beyond rearing.**
- **Wexler, Benjamini & Golani 2018** (R Soc Open Sci 5:180069): with a climbable wall, mice treat the vertical as its own
  dimension of exploration (rearing, then ascents). Supports counting climbing with rearing.
- Peering down: the nearest named behaviour is **head dipping** (elevated plus maze, hole board), usually read as exploration
  or risk assessment. Seen in search summaries only; needs a primary reference before citing.

**Not found:** a published fixed pitch cutoff for rearing on a head IMU, or a combined up + down measure. ±45° and
`vertical_time` are our definitions: state them as such and show the 35–55° sensitivity.

**What to do with it.** Cite Galter and Chen for the question, Klaus and DISSeCT for the signal. Their "vertical activity" is
rearing, so **`pitched_up_time` is the readout comparable with the literature**; down and the union are new and should be
reported beside it, not only as a sum (down is 3 times as frequent and would dominate).

## Sources

- Klaus et al. 2017 — https://ctn.zuckermaninstitute.columbia.edu/sites/default/files/content/Publications/2017/Klaus%2C%20The%20Spatiotemporal%20Organization%20of%20the%20Striatum%20Encodes%20Action%20Space.pdf
- Champalimaud project — https://fchampalimaud.org/projects/behavior-phenotyping-using-motion-sensors
- Keypoint-MoSeq (Weinreb 2024) — https://pmc.ncbi.nlm.nih.gov/articles/PMC11245396
- Berezhnoi et al. 2025 — https://www.eneuro.org/content/early/2025/07/18/ENEURO.0014-25.2025 ; https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12333470/
- Wiltschko et al. 2020 — https://pmc.ncbi.nlm.nih.gov/articles/PMC7606807
- B-SOiD (Hsu & Yttri 2021) — https://pmc.ncbi.nlm.nih.gov/articles/PMC8408193/
- VAME (Luxem 2022) — https://www.biorxiv.org/content/10.1101/2020.05.14.095430v2.full ; https://edspace.american.edu/openbehavior/project/vame/
- Leos-Barajas et al. 2017, Methods Ecol Evol 8:161 (doi 10.1111/2041-210X.12657) — https://arxiv.org/pdf/1602.06466
- Fayat et al. 2025, DISSeCT, PLoS Biol 23:e3003431 — https://doi.org/10.1371/journal.pbio.3003431 ; code
  https://zenodo.org/records/17077913 ; data https://doi.org/10.25493/8ATR-V87
- Alcacer et al. (Costa lab), dyskinesia clustering — cited as ref. 91 in DISSeCT; not read
- Bohnslav et al. 2021, DeepEthogram, eLife 10:e63377 (keypoint-MoSeq's labelled open-field benchmark) — https://doi.org/10.7554/eLife.63377
- Gellhaar et al. 2015, Genes Brain Behav (chronic L-DOPA in MitoPark mice; motor-decline timeline) — https://pmc.ncbi.nlm.nih.gov/articles/PMC4405092
- Why new methods (BMC Biology 2019) — https://link.springer.com/doi/10.1186/s12915-019-0663-3
- Wiltschko et al. 2015, Neuron 88:1121 — https://pmc.ncbi.nlm.nih.gov/articles/PMC4708087
- Berman et al. 2014, J R Soc Interface 11:20140672 — https://pmc.ncbi.nlm.nih.gov/articles/PMC4233753
- Berman, Bialek & Shaevitz 2016, PNAS 113:11943 — https://pmc.ncbi.nlm.nih.gov/articles/PMC5081631 ; https://arxiv.org/abs/1605.03626
- Costa, Ahamed, Jordan & Stephens 2024, PNAS (doi 10.1073/pnas.2318805121) — https://pmc.ncbi.nlm.nih.gov/articles/PMC11317559/
- Delvenne, Yaliraki & Barahona 2010, PNAS 107:12755 — https://pmc.ncbi.nlm.nih.gov/articles/PMC2919907
- Lambiotte, Delvenne & Barahona 2014, IEEE TNSE — https://arxiv.org/abs/1502.04381
- Schaub, Delvenne, Yaliraki & Barahona 2012, PLoS ONE 7:e32210 — https://pmc.ncbi.nlm.nih.gov/articles/PMC3288079
- Ben-Hur, Elisseeff & Guyon 2002, Pacific Symposium on Biocomputing — https://modeldb.science/citations/82294
- Lange, Roth, Braun & Buhmann 2004, Neural Comput 16:1299 (doi 10.1162/089976604773717621) — https://mlanthology.org/neco/2004/lange2004neco-stabilitybased
- Campello, Moulavi & Sander 2013, PAKDD (LNAI 7819:160) — https://dm.cs.tu-dortmund.de/mlbits/cluster-density-hdbscan
- Deuflhard & Weber 2004, Linear Algebra Appl 398:161 (PCCA+) — https://www.ipam.ucla.edu/abstract/?tid=3687
- Hennig 2007 clusterwise stability (fpc::clusterboot docs) — https://search.r-project.org/CRAN/refmans/fpc/html/clusterboot.html
- Galter et al. 2010 — https://pmc.ncbi.nlm.nih.gov/articles/PMC4154513 (doi 10.1111/j.1601-183x.2009.00542.x)
- Chen et al. 2019 — https://pmc.ncbi.nlm.nih.gov/articles/PMC6592720 (doi 10.1111/jnc.14702)
- Willard et al. 2015 — https://pmc.ncbi.nlm.nih.gov/articles/PMC4527082 (doi 10.1016/j.neuroscience.2015.05.068)
- Venkatraman et al. 2010 — https://pmc.ncbi.nlm.nih.gov/articles/PMC2904210 (doi 10.1152/jn.00121.2010)
- Pasquet et al. 2016 — https://pmc.ncbi.nlm.nih.gov/articles/PMC5073323 (doi 10.1038/srep35689)
- Fayat et al. 2021 — https://pmc.ncbi.nlm.nih.gov/articles/PMC8472891 (doi 10.3390/s21186318)
- Wexler et al. 2018 — https://pmc.ncbi.nlm.nih.gov/articles/PMC5882751 (doi 10.1098/rsos.180069)
- Kawatsu et al. 2010 — https://doi.org/10.1155/2010/732586
- Gunner et al. 2021 — https://doi.org/10.1186/s40317-021-00245-z
- Shepard et al. 2008 — https://doi.org/10.3354/esr00084
