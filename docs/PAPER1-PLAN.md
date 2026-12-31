# Paper 1 (terrain geometry atlas): analysis plan, DRAFT 2026-12-31

Outline: "Terrain Geometry Organizes Volumetric Action Space and Behavioral Sequences in Mice" (rev. 2026-06-18, from the
user). Wildtype mice, five arenas, one shared motif dictionary. Disease is excluded, so MitoPark is not in this paper.
Design accepted as a starting point on 2026-12-31; the frozen rules are in SPEC "Paper 1 protocol".

## Data (inventory 2026-11-17)
About 4 h per mouse per arena, one recording folder per arena and round, Harp IMU 200 Hz.

| | round 1 (Jan-Apr 2025) | round 2 (Apr-Aug 2025) |
|---|---|---|
| mice with all five arenas | 10 (of 18) | 13 (of 14) |
| camera | misaligned up to 2025-03-26 (lab PDF): flat, low, medium, part of high | aligned |
| missing camera timestamps / tracking video | 14 / 13 recordings (low, medium, open) | 0 / 1 |

- Folders misspelled `restriced_arena` (011625_2, 012125_14, round 2) are the restricted arena.
- Tracker marks 011625_4 round-2 open "Bad data?". Round-1 lacks: open for 4 mice, restricted for 021125_21.
- `restricted` = small open field (40 x 40 cm), `open` = large open field (1.5 x 1.5 m), confirmed by the user.
- Decoded with legacy features: `ac-out/wt1c`, `ac-out/wt2`. No five-arena dictionary for the paper exists yet.

## Main risk: arena order is fixed
Every mouse, both rounds: restricted -> open -> low -> medium -> high, over weeks. Arena is confounded with age, experience and
habituation; the low-medium-high trend is confounded completely. Statistics cannot separate them within a round.
- Partial check: round 2 restarts at the flat arenas after round-1 high 3D. A terrain effect should reverse there; an order effect
  should carry on. The gap between rounds and re-exposure limit it.
- Without counterbalanced data, "scales with complexity" has to be worded as an association.

## Terrain metrics (as-built models; panels 1C-1D)
Outline's fallback test passes: all rise low -> medium -> high.

| | low | medium | high |
|---|---|---|---|
| mean height (cm) | 15.3 | 18.8 | 26.4 |
| height SD (cm) | 2.6 | 6.2 | 15.3 |
| mean step between neighbouring hexagons (cm) | 2.8 | 3.4 | 5.2 |

Neighbour steps: hexagon row offset not checked, but both possible offsets agree within 0.06 cm. Radial slope still to do.

## Points in the outline to change before testing
1. **Circular test (3C, 4D).** Terrain classes are defined by 3D/flat enrichment, then the same data test whether 3D has more
   "volumetric" time. Define classes in one round (or leave the tested mouse out) and test in the other.
2. **Shared-motif-only control (5F) is not enough.** Motifs present in both can still change frequency, which changes entropy and JSD.
   Add a null that keeps each mouse's motif frequencies and shuffles order; claim sequence change only beyond it.
3. **JSD, entropy and n-gram counts depend on the number of bouts.** Match bout counts and show the within-arena split-half
   JSD as the floor.
4. **Pseudocount 1e-6** makes enrichment of rare motifs arbitrary. Set it from the data (e.g. one bout per session).
5. **Rest grows from ~14% to ~50% of time over a 4 h session** (LABNOTES, session drift). Compare matched time windows.
6. **TBA needs gravity removed**; tertiles are ranks, so they need no reference posture.
7. **Edge tests:** ~2,000 edges with 10-13 mice is weak. Test the whole matrix and the classes first; exact sign-flip
   (2^13 = 8,192) replaces 10,000 shuffles.
8. **Number of motifs.** Fine states reproduce moderately across mice (ARI 0.51-0.61), ~15 kinematic groups better (0.76).
   Main claims at the group level, fine states as support.
9. **The vertical readout on hold is not needed here:** terrain class comes from enrichment, effort from TBA.

## By figure
| Fig | Have | Missing |
|---|---|---|
| 1 | as-built L/M/H models, metrics, flat arena sizes, arena drawings on X: | order rationale, radial slope |
| 2 | pipeline, HMM dictionary method, clip export | five-arena fit, TBA per bout, human names for motifs |
| 3-4 | occupancy per state | enrichment, classes, area control, trend: code to write |
| 5-6 | transition groups, entropy rate | matrices per mouse, order null, JSD, centrality: code to write |
| 7 | overhead tracking, height maps | video-to-height-map registration, zones, motif names |

## Proposed order
1. Freeze the rules in SPEC before looking at any flat-vs-3D result (done 2026-12-31).
2. QC and matched time windows for both rounds; fit one dictionary across all five arenas.
3. Freeze terrain and effort classes on round 1; test on round 2 (Fig 3-4), including the order check.
4. Sequence statistics with the order null (Fig 5), network (Fig 6), then streams on the height map (Fig 7).

## Answers and open items (2026-12-31)
- `restricted` = small open field, 40 x 40 cm; large open field 1.5 x 1.5 m (area ratio 14). Wall height not needed.
- Design accepted for now: round 1 defines, round 2 tests; HMM dictionary. Rules: SPEC "Paper 1 protocol".
- Mouse table (sex, birth date, strain, housing, exclusions): the user will find it. Not needed to fit or test; needed for Methods
  and a sex check. The arena proposal (v56) describes C57BL/6J, both sexes, from ~8 weeks, but as a plan, not a record of these mice.
- 011625_4 round-2 open: the board was off from minute 7.6 of the last 1 h part (folder "only 8mins with accelerometer ON"). The 3 h
  part recorded first that day is normal, so the first hour is usable.
- Arena order: the group did one arena at a time (1-2 weeks each), then moved on. Checks: SPEC amendment 2.
- Still open: whether the 2024 reverse-order recordings exist.
- Documents found (copies in `data/paper1-docs/`): TBA effort-class note v2, combined manuscript package 04-27, arena proposal v56,
  Paper 2 plan. Not found: Manuscript Preparation Plan v7, Sequencing SOP v2/v3, "3D arena design and experimental details".
- Later: a person to name motifs from blinded clips.

## Recording history of the mice (checked 2026-12-31)
- Dates: folder dates, Harp file names and file times agree (2 folder names are off by 1-2 days). No other recordings of these
  mice on X:, Y:, Z: or D: (Harp inventory).
- Colony tracker of 2025-02-24 and spring-2025 weight sheet (copies in `data/paper1-docs/`): birth dates, sex per cage and implant for most mice.
  Wildtypes from several lines (WTxWT, Tfam, DAT-Cre, Shank3B, A2A/D2). Unclear: sex of 011725_7/_8 (born-female column, counted as
  male); 011625_4/5/6 and 011725_9 have two possible birth dates; 022825_22 isn't listed.
- A 2024 booking sheet plans the reverse order (high, mid, low, restricted, flat) for another ten mice, Aug-Oct 2024. Mice are filled in only
  for high. Of that group only scattered July-August 2024 recordings were found, not a usable set.
