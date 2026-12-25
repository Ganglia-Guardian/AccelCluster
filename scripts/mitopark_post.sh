#!/bin/bash
# After scripts/mitopark_vocab.sh (SPEC "MitoPark longitudinal protocol"): label every window of every animal with each
# design's frozen vocabulary and compute the readouts (genotype-blind), then the pre-registered statistics (step 6;
# reads the genotype key $O/genotypes.csv; STATS=0 leaves it out). Run from WSL; writes $RUN.post.log.txt and $RUN.post.summary.txt into $O.
set -u
SRC=${SRC:-/work/AccelCluster}
R="bash $SRC/env/acrun.sh"
O=${O:-/work/ac-out/mitopark}
RUN=${RUN:-hmm-vocab}  # not NAME: WSL sets NAME to the host name
DATA=${DATA:-legacy}  # legacy-boardon: board-off periods removed (SPEC amendment 3)
ANA=${ANA:-analysis}
COHORTS="--cohort mp1=/work/ac-out/mp1/$DATA --cohort mp2=/work/ac-out/mp2/$DATA"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$O/$RUN.post.log.txt"; }
step() { local name="$1"; shift; log "START $name"; local s; s=$(date +%s)
         if "$@" >> "$O/$RUN.$name.out" 2>&1; then log "OK    $name ($(( $(date +%s) - s )) s)"
         else log "FAIL  $name ($(( $(date +%s) - s )) s), see $RUN.$name.out"; return 1; fi; }
[ -f "$O/$RUN.OK" ] || { log "vocabulary run $RUN did not finish both designs ($RUN.OK missing): nothing to label"
                          touch "$O/$RUN.post.DONE"; exit 1; }
[ "${BUILD:-1}" = 1 ] && docker build -q -f "$SRC/env/Dockerfile" -t accelcluster:dev "$SRC" >> "$O/$RUN.build.out" 2>&1
for x in A B; do
  # shellcheck disable=SC2086
  step "label_$x" $R python /src/scripts/mitopark_analysis.py label --fit "$O/fit-$x" --run "$RUN" $COHORTS \
       --sessions "$O/sessions.csv" --out "$O/$ANA-$x" --jobs 13
done
[ "${STATS:-1}" = 1 ] && for x in A B; do
  step "stats_$x" $R python /src/scripts/mitopark_analysis.py stats --design "$x" \
       --readouts "$O/$ANA-$x/readouts.csv" --genotypes "$O/genotypes.csv" --out "$O/$ANA-$x/stats" &
done
wait
{
  echo "== log"; cat "$O/$RUN.post.log.txt"
  for x in A B; do echo "== design $x: labels"; tail -n 2 "$O/$RUN.label_$x.out"
                   [ "${STATS:-1}" = 1 ] && echo "== design $x: statistics" && tail -n 4 "$O/$RUN.stats_$x.out"; done
} > "$O/$RUN.post.summary.txt" 2>&1
log "DONE"; touch "$O/$RUN.post.DONE"
