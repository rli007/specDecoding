# Voyager run provenance

Every new Voyager compiler run must be attributable to the exact compiler,
repository state, model/configuration, and software environment that produced
it. The shared implementation lives in `tools/voyager_common.py`.

## Current version boundary

- Previous local compiler revision: `2fc1428b0348da5397243cc458338642b5c49501`
- Current compiler revision after the 2026-08-31 update:
  `4c6579f57b460d8e0a957482861ce87aaf2ab861`
- Upstream: `https://github.com/jeffreyyu0602/voyager-compiler.git`, branch
  `main`

The update spans 70 commits and changes export, lowering, tiling, memory
planning, and latency reporting. Results produced at the two revisions are
separate modeling generations. Do not merge or compare their cycle counts as
if only the experiment configuration changed; rerun the comparison points at
the new revision first.

The parent `StanfordAccelerate/voyager` repository was force-rewritten
upstream. Its old local `main` cannot be fast-forwarded safely. The active
Python compiler submodule is independently current and is the checkout used by
this project.

## Files written by each run

Compiler entry points write `run_config.json` before compilation, update it as
points finish, and mark it `complete` at normal completion. A normal exception
or interpreter exit marks an unfinished manifest `failed_or_interrupted`.

The manifest records:

- full CLI argument list and shell form;
- model IDs, precision, context, tree/position sweep, and output paths;
- every resolved compiler/hardware option exposed by the CLI;
- exact SpecDecoding, selected Voyager, and actually imported Voyager Git
  commits, branches, remotes, commit timestamps, dirty state, and status paths;
- Python executable, host/platform, and relevant safe environment flags;
- Python, PyTorch, TorchAO, Transformers, NumPy, and Voyager package versions;
- start/update/finish timestamps and incrementally completed points.

Sweep CSVs also include `voyager_commit` and `voyager_dirty` on every row so a
detached table retains its compiler identity.

## Required practice

1. Use a new output directory for a new compiler commit.
2. Preserve `run_config.json` beside every CSV, workbook, trace, and summary.
3. Never backfill a compiler version from memory. Mark legacy provenance as
   inferred when the original run did not capture it.
4. Compare old and new Voyager behavior with a small fixed canary set before
   launching the full campaign.
5. Keep generated compiler caches out of Git; preserve compact CSV/JSON
   evidence and intentionally selected reports instead.
