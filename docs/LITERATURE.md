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
| state-space / HMM | MoSeq (Wiltschko 2015, depth video AR-HMM); **keypoint-MoSeq** (Weinreb 2024 Nat Methods 21:1329); HMMs for accelerometers (Leos-Barajas 2017 MEE 8:161) | latent discrete states with (auto-regressive) emissions; durations from data | explicit | yes (linear in data) | keypoint-MoSeq reports better transition detection than B-SOiD, VAME, MotionMapper (verified, abstract level); a "stickiness" prior sets the timescale |
| embed then cluster | MotionMapper (Berman 2014; wavelets → t-SNE → watershed, from memory); B-SOiD (Hsu & Yttri 2021 Nat Commun; UMAP → HDBSCAN → random forest for all frames, verified); VAME (Luxem 2022 Commun Biol; RNN-VAE → motifs, verified) | non-linear embedding, density clustering, then a classifier/encoder to label everything | via wavelets / RNN | yes, through the classifier/encoder | B-SOiD: >90% agreement of the RF with HDBSCAN labels on held-out frames (verified) |
| supervised / active learning | A-SOiD, SimBA, DeepEthogram (from memory) | train on labelled examples | varies | yes | use when target behaviours are known |

Accelerometer-specific: Leos-Barajas et al. 2017 argue HMMs are the main tool for the serial dependence in
accelerometer data (supervised and unsupervised; shark and eagle case studies). They warn that unsupervised states need
not map to named behaviours (verified). I did not find a rodent IMU study using MoSeq-style AR-HMMs, so applying one to
our IMU would be new and needs its own validation.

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

## Sources

- Klaus et al. 2017 — https://ctn.zuckermaninstitute.columbia.edu/sites/default/files/content/Publications/2017/Klaus%2C%20The%20Spatiotemporal%20Organization%20of%20the%20Striatum%20Encodes%20Action%20Space.pdf
- Champalimaud project — https://fchampalimaud.org/projects/behavior-phenotyping-using-motion-sensors
- Keypoint-MoSeq (Weinreb 2024) — https://pmc.ncbi.nlm.nih.gov/articles/PMC11245396
- Berezhnoi et al. 2025 — https://www.eneuro.org/content/early/2025/07/18/ENEURO.0014-25.2025 ; https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12333470/
- Wiltschko et al. 2020 — https://pmc.ncbi.nlm.nih.gov/articles/PMC7606807
- B-SOiD (Hsu & Yttri 2021) — https://pmc.ncbi.nlm.nih.gov/articles/PMC8408193/
- VAME (Luxem 2022) — https://www.biorxiv.org/content/10.1101/2020.05.14.095430v2.full ; https://edspace.american.edu/openbehavior/project/vame/
- Leos-Barajas et al. 2017 — https://arxiv.org/pdf/1602.06466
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
