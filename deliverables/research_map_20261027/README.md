# Research map: speculative decoding, quantization, and accelerator design

Prepared October 27, 2026 from the saved workspace. This is a documentation and evidence audit; no inference, compiler, training, RTL, or cloud experiments were launched.

The research question in your notes is: **Given an accelerator and a serving workload, which decoding method, precision assignment, and execution schedule minimize time per committed token at an explicit output-quality constraint—and which hardware changes improve that optimum?** The immediate objective is to explain the bottlenecks on Sphinx, then use that explanation to guide a small, validated design-space exploration (DSE).

## Read in this order

1. [Current testbench and parameters](current_testbench.md): what actually runs, hardware generations, model dimensions, precision/cache choices, and latency accounting.
2. [Experiment ledger](experiment_ledger.md): 49 campaign families, including completed, failed, superseded, and counterfactual studies, with results and evidence locations.
3. [Code and tensor-shape atlas](code_and_shapes.md): 58 exact source excerpts for each experiment family, with shapes and implementation explanations.
4. [Proposed experiments](experiment_plan.md): staged experiments, controls, metrics, decision criteria, representative hardware points, and figures.
5. [Hardware reading guide](hardware_reading_guide.md): compiler-to-HLS path, controllers, matrix/vector engines, and the remaining SoC integration questions.
6. [Artifact inventory](artifact_inventory.md): all 65 indexed result-folder groups; [coverage map](ledger_coverage.md) connects every group to the ledger.

## What the evidence currently supports

- The workspace contains substantial acceptance profiling and compiler cost modeling. Its headline tokens/second results are generally **measured or replayed acceptance divided by modeled accelerator time**. They are not measured Sphinx silicon performance or a batched GPU serving benchmark.
- Several historical configurations coexist. In particular, the September 7 searches use 32 GB/s and 1.75 MiB scratchpad; the controlled September 29 profiles use 64 GB/s and 2 MiB with other changes. Older context-512 results are a third basis. Use a saved manifest, not the current CLI default, to identify a run.
- Conventional SD, EAGLE, and the layer-precision diagnostics do not all use the same target, quantizer, or KV representation. Standard-SD searches used KIVI2 with a residual buffer; the EAGLE study retained a BF16 cache. Their headline rates are not a matched algorithm comparison.
- The quantized EAGLE study found live tree-verification disagreements in all six tested cases. Oracle proposal replay remains useful for studying acceptance, but it does not establish a correct deployed quantized decoder.
- One old notebook overstates the roofline grid as 192 points; the saved JSON and source contain **48**. The ledger records that discrepancy.
- Voyager already has a single-row/matrix-vector route and the local hardware checkout contains a dedicated matrix-vector unit. The new research question is how multiple ready vectors can share weight delivery, how dispatch should choose that route versus the systolic array, and what resource/traffic limits prevent reuse.
- Existing four-bit experiments are not evidence of native NVFP4 execution. Per-layer quality, KV4/8, serving batches, context scaling, and matched GPU/TPU comparisons remain major unfinished axes.

## The next useful sequence

First reproduce and validate one numerical and one hardware baseline. Then characterize chain/tree failure modes and per-layer sensitivity. Next measure the mapping knees and multi-vector weight reuse. Only after these are understood should the study expand to KV precision, batching, and three coherent hardware configurations. [The plan](experiment_plan.md) spells out the smallest useful screens and the conditions for moving on.

## Machine-readable evidence and reproducibility

- [experiment_ledger.json](experiment_ledger.json): curated campaign-level results, evidence classes, limits, source paths, and code-atlas links.
- [file_inventory.json](file_inventory.json): 3,454 saved files under `voyager_out/`, `run_logs/`, `research/`, and `research2/`.
- [artifact_metadata.json](artifact_metadata.json): 339 bounded summary/manifest records with hashes.
- [report_index.json](report_index.json): 76 existing reports indexed by headings and tables.
- [source_index.json](source_index.json): 109 Python source files and their symbol locations.
- [cached_model_shapes.json](cached_model_shapes.json): ten locally cached model configurations with their snapshot paths.
- [snippet_manifest.json](snippet_manifest.json): exact source locations and hashes for the atlas.
- [inventory_manifest.json](inventory_manifest.json): scope and repository status when the inventory was collected.
- [report_validation.json](report_validation.json): local-link, source-excerpt, and folder-coverage checks.

These counts describe local evidence, not independent experiments. The ledger groups related sweeps and repeated analyses into families. Some historical jobs are represented only by partial logs; some training traces/checkpoints remain on a remote results volume. File presence is never treated as success. `scratch/` compiler snapshots and selected audits are linked explicitly where relevant; the generic file census does not recursively inventory that directory.

Rebuild the reports from this directory with `python build_inventory.py`, `python build_ledger.py`, and `python build_code_atlas.py`, then check them with `python validate_report.py`. These scripts inspect saved files and write documentation only. The prose in the testbench, plan, and hardware guide is curated separately. Existing research drafts and raw results are preserved.

