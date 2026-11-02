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
