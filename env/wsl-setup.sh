#!/bin/bash
# One-time, idempotent WSL setup for running AccelCluster in Docker on a Windows host (docs/ENVIRONMENT.md).
# Run as root inside the WSL distro that Docker Desktop integrates with:
#   wsl -d Ubuntu -u root --exec bash env/wsl-setup.sh "/mnt/c/Users/<me>/Desktop/<work folder>"
# - Each Windows NAS drive letter in $AC_NAS (default "x y z") is mounted READ-ONLY at /mnt/nas_<d> (drvfs, uses the
#   Windows login, no password) and listed in /etc/fstab so it returns on every WSL start. Aborts if a mount isn't ro.
# - /work -> the work folder (read-write), the path env/acrun.sh mounts into the container.
set -euo pipefail
WORK="${1:?usage: wsl-setup.sh <work folder as a WSL path, e.g. /mnt/c/Users/me/Desktop/work>}"
[ -d "$WORK" ] || { echo "no such folder: $WORK" >&2; exit 1; }

for d in ${AC_NAS-x y z}; do
    mp="/mnt/nas_$d"
    D=$(echo "$d" | tr a-z A-Z)
    mkdir -p "$mp"
    grep -q "^$D: $mp " /etc/fstab || echo "$D: $mp drvfs ro,noatime 0 0" >> /etc/fstab
    mountpoint -q "$mp" || mount "$mp"
    case ",$(findmnt -no OPTIONS "$mp")," in
        *,ro,*) echo "$mp  read-only  ($(ls "$mp" | wc -l) entries)" ;;
        *) echo "ERROR: $mp is not read-only; unmounting" >&2; umount "$mp"; exit 1 ;;
    esac
done

if [ -L /work ]; then [ "$(readlink /work)" = "$WORK" ] || ln -sfn "$WORK" /work; else ln -s "$WORK" /work; fi
echo "/work -> $(readlink /work)"
