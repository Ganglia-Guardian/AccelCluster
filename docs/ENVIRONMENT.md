# Environment: one Linux container on every host

The pipeline runs in one Linux image (`env/Dockerfile`, dependencies from `uv.lock`), so a Windows host runs the
same code as vega or a lab Linux box. The container holds no data: the work folder and the NAS are mounted at
fixed paths, the same inside and outside, so absolute symlinks resolve identically. Set up and measured on the lab
PC on 2026-11-17 (128 GB RAM, i9-13900K 32 threads, RTX A4500, Windows 10, WSL2 Ubuntu 22.04, Docker Desktop 4.35).

## Rules
- **The NAS is read-only.** It is mounted read-only in WSL and in the container, and `env/acrun.sh` refuses to run
  if any NAS mount isn't. Nothing is ever moved off it.
- **Work on local copies.** Copy the raw files a step needs into the work folder with `scripts/stage_data.py`
  before running anything (the NAS is too slow to run from; see I/O below). Copies are plain reads of the source.
- **Keep disk free.** `stage_data.py` refuses a copy that would leave less than `--reserve-frac` (default 20%) of
  the current free space, or less than `--min-free-gb`. Don't stage the full-frame videos (`gh_*.avi`, 11–27 GB;
  `bf_*.avi`) unless a step needs them.

## Paths
| path | what | mode |
|---|---|---|
| `/work` | the work folder (data copies in `data/`, outputs in `ac-out/`, reports) | read-write |
| `/src` | this repo; the image's editable install points here, so code edits are live | read-write |
| `/mnt/nas_x`, `/mnt/nas_y`, `/mnt/nas_z` | NAS drives X:, Y:, Z: | read-only |

## Windows host setup (once)
1. `%USERPROFILE%\.wslconfig`: WSL2 and Docker Desktop share one VM, capped at 50% of RAM by default.
   ```
   [wsl2]
   memory=112GB
   processors=32
   ```
2. Docker Desktop → Settings → Resources → WSL integration: enable the distro (here `Ubuntu`, 22.04). Turn off
   Resource Saver: when it paused the idle engine it failed to wake it ("no route to host" to 192.168.65.7) and
   the next run hung.
3. `wsl -d Ubuntu -u root --exec bash env/wsl-setup.sh "/mnt/c/Users/<me>/Desktop/<work folder>"`: read-only
   drvfs mounts of the NAS drive letters (Windows login, no password; added to `/etc/fstab`) and `/work`.
4. `docker build -f env/Dockerfile -t accelcluster:dev .` from the repo root (about 40 s; 1.9 GB).

Restart order that works: quit Docker Desktop, `wsl --shutdown`, start the distro and let systemd finish booting,
then start Docker Desktop. Starting Docker while the distro is still booting made its integration agent exit
("distro proxy … exit status 1"), and force-quitting Docker while WSL ran once broke the engine until a full restart.

## Use
```
uv run scripts/stage_data.py --src Y:/3darena_behavior/<cohort>/<mouse> --dst <work>/data/<mouse> --min-free-gb 340
wsl -d Ubuntu -u root --exec bash /work/AccelCluster/env/acrun.sh \
    ac-decode --data-root /work/data/<mouse> --out /work/ac-out/<name>
```
`stage_data.py` runs natively on Windows (fastest SMB path). Everything else runs through `acrun.sh`. On a Linux host
without NAS drive letters, set `AC_NAS=""` and `AC_WORK=<work dir>`. `AC_GPU=1` passes the GPU through. `AC_CPUS` (16) and `AC_MEM` (64g) cap each container; the PC is shared.

## I/O (lab PC, full mouse 021125_20: 7 parts, 19 h, 590 MB of raw input)
| path | decode | windows |
|---|---|---|
| native Windows, NAS (Y:) | 12.6 s | 11.3 s |
| container, NAS through WSL drvfs | 35 s | 111 s |
| container, local copy (`stage_data.py`, 10.7 s at 55 MB/s) | 17 s | 11 s |

Reading the centroid CSVs ran at 1.6 MB/s through drvfs and 8 MB/s natively from the NAS. The work folder
through the container mount was fast (seven motion Parquets read in 0.8 s; 54 MB written in 0.1 s). Outputs are
identical on every path (`hist.npy` and `windows.parquet` byte-equal to the native Windows run). Native Windows also
works (`bench._peak_rss_mb` replaced the Unix-only `resource` import), but the container is the supported path.
