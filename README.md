Initial commit for the AccelCluster repo

## Python pipeline (branch `mk-main`)

Turns raw IMU recordings of mice into behaviour clusters. One command runs all of it; raw data are only read.

```
# one animal, fit a new model
ac-run --data-root <mouse folder> --out <output folder> --name run1
# every mouse folder in a cohort, one shared model, coarse groups, a 60 s video per group
ac-run --data-root <cohort folder> --cohort --out <output folder> --name run1 --kinematic 14 --clips-seconds 60
# label new animals with a model fitted earlier
ac-run --data-root <mouse folder> --out <output folder> --name run1 --model <model.pkl>
```

On the lab PC, put `wsl -d Ubuntu -u root --exec bash /work/AccelCluster/env/acrun.sh` in front and use `/work/...` paths
(setup: `docs/ENVIRONMENT.md`). Copy recordings off the NAS first (`scripts/stage_data.py`); **never write to the NAS.**

A second run skips every stage whose input, settings and code are unchanged (`--force` reruns all).

| stage | command | writes (in the animal's output folder) |
|---|---|---|
| list recordings | `ac-discover` | `discover.manifest.json` |
| read Harp logs | `ac-decode` | `decoded/<part>/*.parquet` |
| data quality: lost samples, board off the animal | `ac-preprocess` | `preprocess.manifest.json` |
| features in 0.3 s windows | `ac-windows` | `windows.parquet`, `hist.npy` |
| posture and movement per window | `ac-kinematics` | `kinematics.parquet` |
| clustering | `ac-cluster` | `clusters/<name>/` |
| results | `ac-results` | `results/<name>/cluster_detail_results.csv`, `cluster_library.csv`, `qc_report.json` |
| videos per cluster | `ac-clips` | `results/<name>/clips/` |

`ac-run` doesn't choose the number of clusters (default 24 states). For that: `ac-stability`, `ac-level-stability`.
Design and protocol: `SPEC.md`. Findings: `docs/LABNOTES.md`. Current state: the newest `docs/HANDOFF-*.md`.
