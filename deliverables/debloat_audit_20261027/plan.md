# Repo debloat plan — 2026-10-27

Read-only audit: 8 area auditors, one skeptical verifier per area, and one completeness critic.
Nothing has been changed yet. The raw evidence for every item (importers, grep hits, and the
`file:line` blockers to fix) is in `audit_evidence.json` in this folder.

## The picture in one table

| What | Now | After | How |
|---|---|---|---|
| Tracked bytes | 1.41 GB / 3,050 files | ~0.14 GB / ~1,250 files | Untrack regenerable compiler output (files stay on disk) |
| `tools/` | 88 scripts | ~45 | Archive one-shot campaign scripts |
| Live code lines (tools/decoders/scripts/archive) | ~31k | ~17k | Archive/delete ~13.5k, trim ~550, merge ~1.2k |
| `docs/` + root markdown | 53 files, ~435 KB | ~31 files | Archive ~22 superseded docs (~65k tokens) |
| `CLAUDE.md` (auto-loaded every session) | 52 KB ≈ 13k tokens | ≤ 12 KB ≈ 3k tokens | Move history out; fix stale claims |

`.git` stays at 463 MB unless history is rewritten (`git filter-repo`). That is optional,
high-risk, and **not** recommended now.

## Two bugs found along the way (fix regardless of debloat)

1. **`.gitignore:21` `data/` ignores every folder named `data`**, including
   `deliverables/{sd_acceptance_20261013,eagle_acceptance_20261013,eagle_branch_analysis_20261014}/data`
   (6.8 MB). Committing those deliverables would silently leave their data behind. Fix: `/data/`.
2. **`scripts/run_on_modal.py:290` uploads the whole repo** except a few dirs. The 1.0 GB
   `scratch/eagle3_tree_replay/*.safetensors` (plus scratch/, deliverables/, research*/) would ship
   to Modal on the next run. Fix: extend the `ignore=` list (same in `run_quantized_sd_on_modal.py:50-60`).

## Execution order

### 0. Safety (before anything)
- Back up `run_logs/` (441 MB, gitignored, **no backup**; kept code reads it by path).
- Commit the active work: `tools/eagle3_{quantization,search,tree_replay}.py` and the Oct deliverables
  (after the `/data/` fix; leave out the four large research-map index JSONs).
- `git tag pre-debloat-20261027`. Every deletion below is then recoverable with
  `git checkout pre-debloat-20261027 -- <path>`.

### A. Untrack regenerable compiler output (~1.27 GB, ~1,800 files; zero loss)
`git rm --cached` + `.gitignore` rules. Files stay on disk. Ripgrep (and the agent Grep tool)
then skips them.
- `*.perfetto.json` (446 MB). Exception: keep `voyager_out/milestone1_64gbs_current/` traces,
  which are the only input for the Medusa 1.87x number.
- `*.xlsx` (162 MB), `voyager_out/**/model.txt` + `layers.txt` (297 MB), `voyager_out/**/*.svg` (73 MB).
- `scratch/pdf_audit/` — swift build cache (194 MB, tracked despite the ignore rule) + page renders (98 MB).
- `scratch/sphinx_specdecoding_mentor_update/` (10 MB). First `git mv` the deck source
  (`src/`, `package.json`, `scratch/assets/`) into `archive/mentor_deck_20260814/`.
- `research/specmquant_20260929/`: third-party paper PDFs/figures, `*.log`, `*_selected_pages.txt`.
- `deliverables/research_map_20261027/{file_inventory,artifact_metadata,report_index,source_index}.json`
  (3.6 MB of generated indexes that every grep hits).
- Add a `.ignore` (ripgrep-only) for `archive/` and the large JSON indexes.

### B. Delete (tracked, no unique value; recoverable from the tag)
- `archive/` May-era contents: 2,818 lines of pasted HF/Voyager source (`archive/reference/*.txt`),
  894 lines of greedy-SD prototypes and HF-tracing tools, and 4 empty files. `archive/decoders/__init__.py`
  also shadows the real `decoders` package, so two of these tools no longer import at all.
  First move the untracked `archive/reference/sample_speculative_trace.txt` to `run_logs/archive/`.
- `tools/repro_voyager_multilayer_export_bug.py`: the bug was fixed in `0f774ef` (2026-08-14).
- `scripts/medusa_gpu_suite/` (6 files) and `tools/judge_openrouter_mtbench.py`. `run_on_modal.py`
  supersedes the suite; the judge was never run, and canonical judgments live in ~/Desktop/FastChat.
- `docs/plots/isscc_sd_comparison_table.tex` (known-wrong table).
- Duplicate or failed result folders: `voyager_out/{m1_quick, milestone1_64gbs_n128, milestone3_64gbs,
  medusa_p1_bf16_N64_ctx512_20260813-223309, medusa_p1_bf16_sweep_ctx512_20260813-225955,
  sphinx_quantized_selected_comparison_ctx512_20260813-235547, …-235640,
  llama_assisted_sphinx_ctx512_20260814_smoke}`, `scratch/qwama_voyager_smoke/`.
- `research2/specmquant_20260929/briefing/part{1,3,4,6}_*.md` and `part2_schedule.md`: these are verbatim
  copies of `briefing.md` (~94 KB). Keep `part2_all_kernels.md` and all `.html`. Retarget `briefing.md:5`.

### C. Archive completed campaigns → `archive/<campaign>/{tools,scripts,docs}`
Fix each campaign's doc links in the same commit. Superseded *results* go to `voyager_out/_superseded/`
so the untrack patterns still match.
- **Aug Medusa / Vicuna / EAGLE-1:** `run_voyager_medusa_p1_latency`, `run_voyager_medusa_p1_modal`,
  `run_voyager_vicuna_bf16_decode`, `run_sphinx_quantized_selected_comparison`,
  `voyager_milestone3_medusa_heads`, `summarize_voyager_medusa`, `run_eagle_mtbench`,
  `voyager_eagle_drafter_sweep`, `run_official_medusa2_mtbench`, `run_ngram_mtbench`,
  `plot_output_fidelity`, `run_llama_assisted_k_sweep`, `scripts/run_followups_on_modal.py`.
- **Sep 1–8 draft sweeps:** `summarize_llama2_draft_sweep`, `summarize_llama2_throughput_breadth`,
  `summarize_llama31_draft_breadth`, `summarize_llama31_instruct_draft_breadth`,
  `summarize_qwama_k_sweep`, `scripts/run_qwama_on_modal.py`.
- **Sep 7 search reporting:** `summarize_standard_sd_search`, `report_standard_sd_search`,
  `report_standard_sd_tree_search`, `report_eagle3_search`, `report_repo_efficiency`,
  `account_standard_sd_spend`, `analyze_sd_output_position`, `prepare_standard_sd_tree_costs`,
  `check_eagle3_quantized_mask`, `run_standard_sd_cost_sweep`, `run_eagle3_cost_sweep`,
  `scripts/run_standard_sd_stopping_on_modal.py`.
- **Sep 23 research probes:** `research_precision_branches`, `research_layer_precision_probe`,
  `research_precision_memory`, `research_commit_refinement_sd`, `report_research_novelty`,
  `report_sd_research_probes`, `render_sd_research_statement`, `render_research_novelty_brief`.
  Keep `research_sd_quant_hardware.py` live (E30 grid; the notebook cites it).
- **Oct 5 probes:** `future_feature_probe` (+ test), `shared_backbone_probe`.

### D. Docs
- To `archive/history/`: `LESSON.md`, `NOTES_FOR_MENTOR.md`, `VOYAGER_BUG_REPORT.md` (prepend a status
  block: issue 1 fixed in 0f774ef, issue 3 resolved, issue 2 open), `specdecoding_learning_map`,
  `paper_study_deck_2026-07-31`, `paper_talk_notes`, `progress_deck_2026-07-31`,
  `repo_efficiency_audit_2026-09-07`, `repo_review_throughput_2026-09-07`,
  `sd_quant_hardware_novelty_{brief,followup}` + `research_statement` (and their PDFs),
  `qwama_llama31_results_2026-09-08`, `llama2_draft_sweep_results_2026-09-01`.
- Merge `fixed_vanilla_sd_two_qconfig_tables` → `fixed_vanilla_sd_matrix`, and
  `all_configs_and_isscc_comparison` into the current results docs.
- Correctness banners: `voyager_medusa_results_2026-08-12` (legacy basis), `eagle1_sphinx_results`
  (corrected 2.74x / 1.63x from the draft-schedule overcharge), EAGLE-1 plot `.tex` files, and the
  notebook's reproduction commands (`:176-182`).
- Rewrite `README.md` (it still says Llama-3.1-8B + 3.2-1B assisted decoding is the active work;
  315 → ~80 lines) and `requirements.txt` (floors far below the transformers 5.x / torch 2.11 the code needs).
- Add `docs/README.md`: one row per doc with date, hardware basis, ledger id, and status.

### E. Slim CLAUDE.md (52 KB → ≤ 12 KB)
- **Keep:** who you are + how to communicate; the no-`generate()` rule; the gotchas (§5); environment
  and Modal commands (fold in the `MODAL_PROFILE` memory note); directory one-liners; pointers to the
  hardware doc, research map, ledger, and current results.
- **Move:** §4 Medusa walkthrough → `docs/medusa_implementation_notes.md`, anchored by function name
  rather than line number. §6 roofline, §7 Voyager milestones, §10 update log, and the superseded EAGLE-1
  paragraphs → `archive/history/claude_md_history_2026-10.md`.
- **Delete:** §8 next steps (all done).
- **Fix stale auto-loaded claims:** "Active work: Medusa"; "NEW BLOCKER — multi-layer export bug" (fixed
  0f774ef); a repo map missing scripts/, research*/, deliverables/, voyager_out/; the Modal version pins.
- Memory: rewrite `first-author-tradeoff-project` (stale framing) and `weight-ingest-bound…` (dead
  paths); fold the EAGLE-1 overcharge correction into the doc.

### F. Low-risk code merges (verify with `tools/smoke_algorithm_decoders.py` + `pytest tools/test_*.py`)
- `first_principles_speculative_decoder.py`: drop ~550 dead lines (an uncached draft loop + CLI whose
  only callers were the broken archive tools) and keep the shared utilities.
- `stripped_down_llama_assisted_decoder.py`: import its 8 duplicated helpers (~60 lines) instead of redefining them.
- Fold `run_quantized_assisted_mtbench` into `run_quantized_sd_two_phase` (~417 lines), move the
  `run_llama_assisted_sphinx_comparison` helpers into `voyager_common` (~390 lines), and fold 3 Aug plot
  scripts into `generate_latency_breakdown_plots`.
- `run_on_modal.py`: drop ~150 lines of dead pair configs.

## Gated: owner judgment, one at a time
- **Sep-29 cost-basis files** are sha256-pinned in `research/specmquant_20260929/provenance.json`:
  `profile_standard_sd_cost`, `profile_standard_sd_tree_cost`, `profile_eagle3_cost`,
  `voyager_eagle3_drafter_sweep`, `profile_spec_verify`. Edit them only if N1/N8/N60 `summary.json`
  outputs stay byte-identical.
- **Files the Oct-13/14 deliverables hash** (`eagle3_search`, `spare_rows_search`, `eagle3_tree_replay`,
  `standard_sd_*`, `run_official_eagle_mtbench`): defer edits until those bundles are committed, then
  rerun their `analyze.py`.
- EAGLE/Medusa slow-verify dedupe (~100 lines) would edit the stable Medusa decoder.
- `research_compiler_sensitivity.py` and `run_voyager_vicuna_bf16_decode.py`: archive unless you plan
  to rerun on the August hardware basis.

## Checked and kept (verifiers rejected removal)
`research_scale_state_sharing` (+ test); the producer chain `check_standard_sd_codegen →
profile_repo_efficiency → profile_eagle3_target_cost`, which kept docs cite; the Medusa tree presets;
`run_standard_sd_tree_on_modal`; the local EAGLE-1 decoder (add a banner saying its acceptance is invalid);
the 9-launcher Modal helper merge and the deliverables report-helper merge (too little shared code).

## Finalize
Regenerate the research map (`build_inventory.py → build_ledger.py → build_code_atlas.py →
validate_report.py`), clear `__pycache__`, and run the smoke and test pass. Then this folder can itself be archived.
