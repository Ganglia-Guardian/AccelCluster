#!/bin/bash
# Vocabulary fits of the MitoPark protocol (SPEC "MitoPark longitudinal protocol", step 4), designs A and B in
# parallel. Run from WSL (each step runs in the container); inputs from scripts/mitopark_sets.py. Writes log.txt and,
# at the end, summary.txt into $O, so the results are readable without Claude. Genotype-blind.
#   bash scripts/mitopark_vocab.sh            # full run
#   KS="8" SEEDS="0" CFG='...' RUN=smoke bash scripts/mitopark_vocab.sh   # smoke test
set -u
SRC=${SRC:-/work/AccelCluster}  # a frozen copy of the repo for unattended runs (acrun.sh mounts its own repo at /src)
R="bash $SRC/env/acrun.sh"
O=${O:-/work/ac-out/mitopark}
RUN=${RUN:-hmm-vocab}  # not NAME: WSL sets NAME to the host name
KS=${KS:-96 80 64 48 32 24 16}  # largest first: the longest fits start first
SEEDS=${SEEDS:-0 1 2}
CFG=${CFG:-'{"method": "hmm_windows", "kappa": 100, "n_init": 2, "n_iter": 500}'}
JOBS_A=${JOBS_A:-4}  # ~3 GB (A) and ~5.5 GB (B) per worker; A and B run at once in two containers: ~55 GB
JOBS_B=${JOBS_B:-8}
LEVEL_ARGS=${LEVEL_ARGS:-}  # e.g. "--min-pairs 1" for a smoke test with one half-pair
log() { echo "[$(date '+%F %T')] $*" | tee -a "$O/$RUN.log.txt"; }
step() { local name="$1"; shift; log "START $name"; local s; s=$(date +%s)
         if "$@" >> "$O/$RUN.$name.out" 2>&1; then log "OK    $name ($(( $(date +%s) - s )) s)"
         else log "FAIL  $name ($(( $(date +%s) - s )) s), see $RUN.$name.out"; return 1; fi; }
design() {
  local d=$O/fit-$1 jobs=$2 res="$O/fit-$1/resolution/$RUN/frac1_block150"
  # shellcheck disable=SC2086
  step "stability_$1" $R ac-stability --out "$d" --config "$CFG" --knob n_states --values $KS --seeds $SEEDS \
       --block-s 150 --jobs "$jobs" --name "$RUN" &&
  # shellcheck disable=SC2086
  step "levels_$1" $R ac-level-stability --out "$d" --dir "$res" --jobs "$jobs" $LEVEL_ARGS &&
  step "fine_$1" $R python /src/scripts/fine_clusters.py --out "$d" --dir "$res" &&
  step "vocabulary_$1" $R python /src/scripts/vocabulary.py --out "$d" --dir "$res"
}
[ "${BUILD:-1}" = 1 ] && docker build -q -f "$SRC/env/Dockerfile" -t accelcluster:dev "$SRC" >> "$O/$RUN.build.out" 2>&1
design A "$JOBS_A" & pa=$!
design B "$JOBS_B" & pb=$!
wait $pa; sa=$?; wait $pb; sb=$?
[ "$sa" -eq 0 ] && [ "$sb" -eq 0 ] && touch "$O/$RUN.OK"  # mitopark_post.sh runs only after a full success
{
  echo "== log"; cat "$O/$RUN.log.txt"
  for x in A B; do
    res="$O/fit-$x/resolution/$RUN/frac1_block150"
    echo "== design $x: split-half stability"; tail -n 20 "$O/$RUN.stability_$x.out"
    echo "== design $x: level stability"; grep -E "^(kinematic|transition)" "$O/$RUN.levels_$x.out"
    echo "== design $x: vocabulary"; cat "$O/$RUN.vocabulary_$x.out"
    echo "== design $x: log-space fallbacks / restarts at the iteration cap / replaced restarts"
    grep -ho '"log_fallbacks": [0-9]*' "$res"/*.json | sort | uniq -c
    grep -ho '"restarts_hit_max_iter": [0-9]*' "$res"/*.json | sort | uniq -c
    grep -ho '"failed_restarts": [0-9]*' "$res"/*.json | sort | uniq -c  # emptied-state restarts replaced (SPEC amendment 1)
  done
} > "$O/$RUN.summary.txt" 2>&1
log "DONE"; touch "$O/$RUN.DONE"
