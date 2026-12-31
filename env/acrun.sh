#!/bin/bash
# Run a command in the AccelCluster container (docs/ENVIRONMENT.md). From WSL or any Linux host with Docker:
#   bash env/acrun.sh ac-decode --data-root /work/data/<mouse> --out /work/ac-out/<name>
# The container is only the environment; everything is read and written through mounts that use the same paths
# inside and outside, so absolute symlinks resolve identically:
#   /work         = $AC_WORK (default /work), read-write: data copies, outputs, reports
#   /src          = this repo (live code; the image's editable install points here)
#   /mnt/nas_<d>  = each drive letter in $AC_NAS (default "x y z"; empty = none), READ-ONLY.
#                   Refuses to run if any of them is not mounted read-only (see env/wsl-setup.sh).
# Env: AC_IMAGE (default accelcluster:dev); AC_GPU=1 adds --gpus all.
#      AC_CPUS (default 16) and AC_MEM (default 64g) cap EACH container: this PC is shared. Raise them only when it is free,
#      and set the number of workers to match (an HMM worker needs up to ~5.5 GB on the pooled MitoPark set).
set -euo pipefail
WORK="$(readlink -f "${AC_WORK:-/work}")"
SRC="$(readlink -f "$(dirname "$(readlink -f "$0")")/..")"
[ -d "$WORK" ] || { echo "refusing: work folder $WORK does not exist (set AC_WORK)" >&2; exit 1; }
args=(-v "$WORK:/work" -v "$SRC:/src")
for d in ${AC_NAS-x y z}; do
    mp="/mnt/nas_$d"
    case ",$(findmnt -no OPTIONS "$mp" 2>/dev/null)," in
        *,ro,*) args+=(-v "$mp:$mp:ro") ;;
        *) echo "refusing: $mp is not mounted read-only (run env/wsl-setup.sh)" >&2; exit 1 ;;
    esac
done
[ "${AC_GPU:-0}" = 1 ] && args+=(--gpus all)
[ -t 0 ] && args+=(-t)
exec docker run --rm -i --shm-size=8g --cpus="${AC_CPUS:-16}" --memory="${AC_MEM:-64g}" --memory-swap="${AC_MEM:-64g}" "${args[@]}" -w /work "${AC_IMAGE:-accelcluster:dev}" "$@"
