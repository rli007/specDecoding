# Legacy provenance note

This campaign predates automatic per-run Git/package capture.

- The Voyager compiler revision is **inferred** as
  `2fc1428b0348da5397243cc458338642b5c49501`: that was the clean active
  compiler checkout observed immediately after the campaign and before it was
  updated to `4c6579f`.
- The exact package versions and imported module path were not captured at run
  time and must not be retroactively presented as measured provenance.
- `context_sweep.csv` preserves all 18 aggregate rows, but seven referenced
  BF16 raw `decode_sweep.csv` artifacts are absent: all context-128 and
  context-1024 points plus context-2048/N=1.

Treat these results as a legacy, internally consistent finding. Rerun the
canary/full context sweep with the new automatic `run_config.json` manifests
before using it in a cross-version performance claim.
