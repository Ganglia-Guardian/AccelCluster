# AccelCluster — working rules

## Commits
- Use Conventional Commits (checked with `convco`): `<type>(<scope>): <description>`, imperative, lower-case, no period.
  - types: feat, fix, docs, test, refactor, perf, build, ci, chore, style, revert; breaking change: `!` after the
    type/scope plus a `BREAKING CHANGE:` footer.
  - scopes (by module/area): harp, discover, features, distance, cluster, methods, evaluate, bench, review, cli,
    dataset, scripts, octave, docs, deps.
  - e.g. `feat(methods): add EM restarts to hmm_windows`, `docs(bench): record dev30 ranking results`.
- If `convco` is installed, run `convco check origin/main..HEAD` before pushing.
- Branch: `mk-main` (ours; do not push to `main`). Commit identity: Mohammad Khan <mohammmmmadkhan@gmail.com>.
- Before every commit: `uv run ruff check`, `uvx ty check src`, `uv run pytest`.
- Heavy compute runs on vega or the lab machines, never on the Mac.
