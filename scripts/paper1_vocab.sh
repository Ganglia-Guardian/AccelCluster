#!/bin/bash
# Paper 1: shared dictionary on round 1 (SPEC "Paper 1 protocol" 3). Run from WSL.
# Finished fits are kept, so it can be started again after an interruption. Touches $RUN.OK only if every step worked.
# The PC is shared: 10 workers, lowest priority, capped by acrun.sh. "smoke" = tiny test of the same steps.
O=${O:-/work/ac-out/paper1}
SRC=${SRC:-$O/src}  # frozen copy: git archive HEAD | tar -x -C ac-out/paper1/src
FIT=${FIT:-$O/fit}  # fitting set; METHOD=hmm_features uses its features.parquet (amendment 5, run name "rel")
RUN=${RUN:-dict}; METHOD=${METHOD:-hmm_windows}; KS="96 80 64 48 32 24 16"; SEEDS="0 1 2"; JOBS=${JOBS:-10}; LEVEL=()
CFG="{\"method\": \"$METHOD\", \"kappa\": 100, \"n_init\": 2, \"n_iter\": 500}"
if [ "${1:-}" = smoke ]; then
  RUN=smoke; KS=8; SEEDS=0; LEVEL=(--min-pairs 1); CFG="{\"method\": \"$METHOD\", \"kappa\": 100, \"n_init\": 1, \"n_iter\": 15}"
fi
export AC_NAS=""
R=(bash "$SRC/env/acrun.sh" nice -n 19)
res=$FIT/resolution/$RUN/frac1_block150
log() { echo "[$(date '+%F %T')] $*" | tee -a "$O/$RUN.log.txt"; }
step() { local name=$1 s; shift; log "START $name"; s=$(date +%s)
         if "$@" >> "$O/$RUN.$name.out" 2>&1; then log "OK    $name ($(( $(date +%s) - s )) s)"
         else log "FAIL  $name, see $RUN.$name.out"; exit 1; fi; }
rm -f "$O/$RUN.OK"
# shellcheck disable=SC2086
step stability "${R[@]}" ac-stability --out "$FIT" --config "$CFG" --knob n_states --values $KS --seeds $SEEDS \
     --block-s 150 --jobs "$JOBS" --name "$RUN"
step levels "${R[@]}" ac-level-stability --out "$FIT" --dir "$res" --jobs "$JOBS" "${LEVEL[@]}"
step fine "${R[@]}" python /src/scripts/fine_clusters.py --out "$FIT" --dir "$res"
step vocabulary "${R[@]}" python /src/scripts/vocabulary.py --out "$FIT" --dir "$res"
touch "$O/$RUN.OK"; log DONE
