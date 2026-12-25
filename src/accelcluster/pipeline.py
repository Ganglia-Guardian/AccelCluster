"""``ac-run``: the whole pipeline, from raw recording folders to results tables (and videos).

    ac-run --data-root <mouse folder> --out <dir> --name <run>                      # one animal, fit a new model
    ac-run --data-root <folder of mouse folders> --cohort --out <dir> --name <run>  # all animals, one shared model
    ac-run ... --model <model.pkl> [--levels <levels.pkl>]                          # apply a frozen model instead

Per animal: discover, decode, preprocess (data loss, board off the animal), windows, kinematics. Then, over all
animals: cluster (or load ``--model``), coarse groups (``--kinematic`` / ``--transition``), results, clips
(``--clips-seconds`` > 0). Cohort outputs are in ``<out>/<mouse>/``, shared ones in ``<out>/clusters`` and
``<out>/results``. Raw data are only read.

A stage is skipped when nothing it depends on has changed: every stage's key (its parameters + the key of the stage
before it, starting from the names and sizes of the raw files) is kept in ``run.json``. ``--force`` reruns everything.
The number of states is not chosen here (SPEC "Resolution selection": ac-stability, ac-level-stability).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import stages
from .features import ProcessingOptions

DEFAULT_CONFIG = {"method": "hmm_windows", "n_states": 24, "kappa": 100.0, "n_init": 4, "n_iter": 500}
CODE_FILES = {  # a change in these reruns the stage (and everything after it)
    "decode": ["harp.py", "discover.py"], "preprocess": ["sensor_off.py", "features.py"],
    "windows": ["features.py", "axes.py", "tracking.py"], "kinematics": ["kinematics.py"],
    "cluster": ["methods.py", "cluster.py", "distance.py", "hmm_scaling.py"], "levels": ["resolution.py"],
    "results": ["results.py", "dataset.py"], "clips": ["clips.py"]}


def _hash(x: object) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


class Stages:
    """Runs stages of one output directory in order, skipping those whose key and output are already there."""

    def __init__(self, out: Path, start: object, force: bool = False):
        self.f = out / "run.json"
        self.done: dict[str, str] = json.loads(self.f.read_text()) if self.f.exists() else {}
        self.key, self.force, self.log = _hash(start), force, []
        out.mkdir(parents=True, exist_ok=True)

    def run(self, name: str, params: object, output: Path, fn: Callable[[], object]) -> bool:
        code = [_file_hash(Path(__file__).parent / c) for c in CODE_FILES[name.split(":")[0]]]
        self.key = _hash([name, params, code, self.key])
        if not self.force and self.done.get(name) == self.key and output.exists():
            self.log.append(f"{name}: up to date")
            return False
        self.done.pop(name, None)  # an interrupted stage must not count as done
        self.f.write_text(json.dumps(self.done, indent=1))
        fn()
        self.done[name] = self.key
        self.f.write_text(json.dumps(self.done, indent=1))
        self.log.append(f"{name}: done")
        return True


def run_animal(data_root: str, out: str, opt: ProcessingOptions, connection_map: dict[str, str], arena_auto: bool,
               force: bool) -> tuple[str, str, list[str]]:
    """Stages 1-4 and kinematics for one animal. Returns (name, final key, log)."""
    from .kinematics import write_kinematics

    o = Path(out)
    info = stages.run_discover(Path(data_root), o)
    raw = [(p["part_id"], p["harp_bin"], Path(p["harp_bin"]).stat().st_size, p["centroid"], p["gh_trackcrop"])
           for p in info["parts"]]
    s = Stages(o, raw, force)
    # run_decode keeps parts it has already decoded; a changed decoder must redo them
    code = _hash([_file_hash(Path(__file__).parent / c) for c in CODE_FILES["decode"]])
    redo = force or s.done.get("decode_code", code) != code
    s.run("decode", {}, o / "decode.manifest.json", lambda: stages.run_decode(Path(data_root), o, force=redo))
    s.done["decode_code"] = code
    s.run("preprocess", {}, o / "preprocess.manifest.json", lambda: stages.run_preprocess(o))
    s.run("windows", [opt.__dict__, connection_map, arena_auto], o / "windows.parquet",
          lambda: stages.run_windows(o, opt, connection_map=connection_map, arena_auto=arena_auto))
    s.run("kinematics", {}, o / "kinematics.parquet", lambda: write_kinematics(out))
    return o.name, s.key, s.log


def nearest_level(levels: dict, graph: str, n: int) -> int:
    """The available group count nearest ``n`` (ties to the smaller)."""
    avail = sorted(levels["graphs"].get(graph, {}))
    if not avail:
        raise SystemExit(f"no {graph} levels for this model")
    return min(avail, key=lambda k: (abs(k - n), k))


def run_pipeline(data_root: Path, out: Path, name: str, *, cohort: bool = False, opt: ProcessingOptions | None = None,
                 connection_map: dict[str, str] | None = None, arena_auto: bool = False, config: dict | None = None,
                 model: Path | None = None, levels: Path | None = None, kinematic: int | None = None,
                 transition: int | None = None, clips_seconds: float = 0.0, jobs: int = 4, force: bool = False) -> Path:
    from .bench import run as fit
    from .clips import make_clips
    from .resolution import _model_levels
    from .results import write_results

    if out.resolve().is_relative_to(data_root.resolve()):
        raise SystemExit(f"refusing: --out {out} is inside the raw data folder {data_root}")
    if levels and not model:
        raise SystemExit("--levels belongs to a frozen --model")
    mice = sorted(p for p in data_root.iterdir() if p.is_dir() and any(p.rglob("Harp-Motion*.bin"))) if cohort else []
    if cohort and not mice:
        raise SystemExit(f"no mouse folders with Harp logs in {data_root}")
    opt = opt or ProcessingOptions()
    todo = [(str(m), str(out / m.name)) for m in mice] or [(str(data_root), str(out))]
    extra = (opt, connection_map or {}, arena_auto, force)
    keys = []
    with ProcessPoolExecutor(max_workers=min(jobs, len(todo))) as ex:
        for mouse, key, log in ex.map(run_animal, *zip(*todo, strict=True), *([x] * len(todo) for x in extra)):
            keys.append([mouse, key])
            print(f"[{mouse}] " + "; ".join(log), flush=True)

    s = Stages(out if not cohort else out / "shared", keys, force)
    levels_path = levels
    if model:
        model_path = model
        s.key = _hash([s.key, _file_hash(model), _file_hash(levels) if levels else None])
    else:
        cfg = {**(config or DEFAULT_CONFIG), "tag": name}
        d = out / "clusters" / name
        model_path = d / "model.pkl"
        if s.run(f"cluster:{name}", cfg, model_path, lambda: fit(out, cfg)):
            (d / "model_levels.pkl").unlink(missing_ok=True)  # _model_levels caches by path, not by model
    if (kinematic or transition) and levels_path is None:
        if model:
            raise SystemExit("--kinematic / --transition with a frozen --model need its --levels")
        levels_path = model_path.with_name("model_levels.pkl")
        s.run(f"levels:{name}", {}, levels_path, lambda: _model_levels(str(out), str(model_path), 61, 20))
    if levels_path:
        lev = pickle.loads(levels_path.read_bytes())
        kinematic = nearest_level(lev, "kinematic", kinematic) if kinematic else None
        transition = nearest_level(lev, "transition", transition) if transition else None
    res = out / "results" / name
    s.run(f"results:{name}", [kinematic, transition], res / "cluster_detail_results.csv", lambda: write_results(
        out, name, model=model_path, levels=levels_path, kinematic=kinematic, transition=transition))
    if clips_seconds > 0:
        col = "kinematic_group" if kinematic else "ClusterIdx"
        s.run(f"clips:{name}", [clips_seconds, col], res / "clips" / col / "segments.csv",
              lambda: print(make_clips(out, name, col, clips_seconds)))
    print("[shared] " + "; ".join(s.log) + f"\nresults: {res}", flush=True)
    return res


def main(argv: list[str] | None = None) -> None:
    from .axes import load_connection_map

    p = argparse.ArgumentParser(description="Raw recordings to cluster results, skipping stages that are up to date")
    p.add_argument("--data-root", type=Path, required=True, help="mouse folder; with --cohort, a folder of them")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--name", required=True, help="name of this run: clusters/<name>, results/<name>")
    p.add_argument("--cohort", action="store_true", help="every mouse folder in --data-root, one shared vocabulary")
    p.add_argument("--connection", choices=["wireless", "wired"], default="wireless")
    p.add_argument("--connection-map", type=Path, help='JSON {"regex on recording name": "wired"|"wireless"}')
    p.add_argument("--arena", choices=["3d", "of_sb", "auto"], default="3d", help="legacy variant; auto = from name")
    p.add_argument("--config", type=json.loads, help=f"method to fit, default {json.dumps(DEFAULT_CONFIG)}")
    p.add_argument("--model", type=Path, help="label with this fitted model.pkl instead of fitting")
    p.add_argument("--levels", type=Path, help="coarse groups of --model's states (levels pickle)")
    p.add_argument("--kinematic", type=int, help="add kinematic groups (nearest available number)")
    p.add_argument("--transition", type=int, help="add transition groups (nearest available number)")
    p.add_argument("--clips-seconds", type=float, default=0.0, help="also cut one video of this length per cluster")
    p.add_argument("--jobs", type=int, default=4, help="animals processed at once")
    p.add_argument("--force", action="store_true", help="rerun every stage")
    a = p.parse_args(argv)
    if a.model and a.config:
        p.error("--model and --config exclude each other")
    opt = ProcessingOptions(connection=a.connection, arena="3d" if a.arena == "auto" else a.arena)
    run_pipeline(a.data_root, a.out, a.name, cohort=a.cohort, opt=opt,
                 connection_map=load_connection_map(a.connection_map), arena_auto=a.arena == "auto", config=a.config,
                 model=a.model, levels=a.levels, kinematic=a.kinematic, transition=a.transition,
                 clips_seconds=a.clips_seconds, jobs=a.jobs, force=a.force)


if __name__ == "__main__":
    main()
