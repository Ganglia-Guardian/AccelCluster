"""Re-point an output folder copied from another machine: path prefixes in its manifests and absolute symlinks.

    python scripts/relocate_outputs.py --root /work/ac-out-vega \
        --map /home/ahmad/ac-out=/work/ac-out-vega --map /home/ahmad/lab-data=/work/data [--dry-run]

Rewrites every string in ``*.manifest.json`` that equals an old prefix or starts with ``<old>/`` (longest prefix
wins), keeping the original once as ``*.manifest.json.orig``. Re-creates symlinks whose absolute target starts with
an old prefix: relative when the new target is under ``--root``, absolute otherwise. Other files (``metrics.json``
"out" fields, logs) stay as the historical record. Run where the new paths exist (WSL or the container); new paths
that don't exist are listed.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path


def remap(s: str, maps: list[tuple[str, str]]) -> str:
    for old, new in maps:  # sorted longest first
        if s == old or s.startswith(old + "/"):
            return new + s[len(old):]
    return s


def rewrite(obj, maps, changed: list[str]):
    if isinstance(obj, dict):
        return {k: rewrite(v, maps, changed) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rewrite(v, maps, changed) for v in obj]
    if isinstance(obj, str):
        new = remap(obj, maps)
        if new != obj:
            changed.append(new)
        return new
    return obj


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--map", action="append", required=True, metavar="OLD=NEW")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    maps = sorted((tuple(m.split("=", 1)) for m in a.map), key=lambda m: -len(m[0]))
    root = a.root.resolve()
    n_files, n_strings, missing = 0, 0, []
    for mf in sorted(p for p in root.rglob("*.manifest.json") if not p.is_symlink()):
        changed: list[str] = []
        new = rewrite(json.loads(mf.read_text()), maps, changed)
        if not changed:
            continue
        n_files += 1
        n_strings += len(changed)
        missing += [c for c in changed if not os.path.lexists(c)]
        if not a.dry_run:
            orig = mf.with_name(mf.name + ".orig")
            if not orig.exists():
                shutil.copy2(mf, orig)
            mf.write_text(json.dumps(new, indent=1, default=str))
    links = []
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames + filenames:
            p = Path(dirpath) / name
            if not p.is_symlink():
                continue
            target = os.readlink(p)
            new_t = remap(target, maps) if target.startswith("/") else target
            if new_t == target:
                continue
            nt = Path(new_t)
            rel = os.path.relpath(nt, p.parent) if root in nt.parents else new_t
            links.append((str(p.relative_to(root)), rel, os.path.lexists(nt)))
            if not a.dry_run:
                p.unlink()  # removes the link only, never its target
                p.symlink_to(rel, target_is_directory=nt.is_dir())
        dirnames[:] = [d for d in dirnames if not (Path(dirpath) / d).is_symlink()]  # don't descend into links
    print(f"{'would rewrite' if a.dry_run else 'rewrote'} {n_strings} paths in {n_files} manifests; "
          f"{len(links)} symlinks {'to re-create' if a.dry_run else 're-created'}")
    for p, rel, ok in links:
        print(f"  link {p} -> {rel}{'' if ok else '  (TARGET MISSING)'}")
    kinds: dict[str, int] = {}
    for m in missing:
        k = Path(m).name.split("_20")[0].split("20")[0] or Path(m).name
        kinds[k] = kinds.get(k, 0) + 1
    print(f"new paths that don't exist: {len(missing)}" + (f" by kind {kinds}" if missing else ""))


if __name__ == "__main__":
    main()
