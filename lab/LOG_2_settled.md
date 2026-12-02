# Research log, part 2: settled on the current cost basis

Results on the calibrated November cost model that are known and are not driving work now: knobs that are tuned out, ideas that did not work (each with the condition for trying again), tooling and write-ups. Search it before framing an idea: `grep -i -n -E "keyword|keyword" lab/LOG_*.md`. Entries are short on purpose: the README named under Where has the detail. A number tied to a file cell is listed in `LOG_checks.txt` and tested by `python3 lab/check.py`; any other number comes from that README, so open it before quoting.

## The hardware cost model

### EAGLE-3 costs and speedup at 32 GB/s, where NF4 matches the array (2026-11-12, positive)

- **Asked:** What do verification cost and EAGLE-3 speedup look like when memory bandwidth is 32 GB/s, where NF4 weights arrive no faster than the array loads …
- **Did:** Recompiled the checkpoint family (BF16, NF4, INT8 and NVFP4 at 1, 16, 32, 64 and 96 rows) and the EAGLE-3 drafter passes at 32 GB/s into runs_bw32, then ran the same join with the … *Basis:* Llama-3.1-8B-Instruct with EAGLE-3; BF16, NF4/INT6, INT8 and NVFP4; 32 GB/s; Voyager compiler db08440. *Evidence:* projection.
- **Found:** At this bandwidth verifying 32 rows on NF4 costs 1.15 times a plain one-token step, against 1.84 times at 64 GB/s. EAGLE-3 then gives 3.11x over plain NF4 decoding and 10.92x over plain BF16 decoding at the same bandwidth, the best of the sizes tried.
- **Takeaway:** When NF4 weights arrive exactly as fast as the array loads them, a tree costs little more to verify than a plain step, so speculation keeps most of its gain on top of quantization. The best tree is smaller here than at 64 GB/s because each added row costs more.
- **Caveat:** The folder holds only generated tables for this run, with no written interpretation. Absolute tokens per second are lower than at 64 GB/s; the gain is in the ratio.
- **Where:** `research/fig2_sphinx_calibrated_20261103/runs_bw32`, `research/fig2_sphinx_calibrated_20261103/out_checkpoints_bw32/summary.md`

### Wider arrays (iso-area) at 32 GB/s (2026-11-12, negative)

- **Asked:** Does a wider array still help when memory bandwidth is 32 GB/s?
- **Did:** Recompiled the widened arrays at 32 GB/s for 1 to 96 rows (40 compiles, with and without a faster weight feed) and ran the same comparison script as at 64 GB/s. *Basis:* Llama-3.1-8B-Instruct with EAGLE-3; NF4/INT6 on 64x128 and 64x256, INT8 on 64x128, NVFP4 on 64x256, BF16 on 64x64; 32 GB/s. *Evidence:* hypothetical.
- **Found:** For NF4 the best speedup over plain BF16 decoding at the same bandwidth is 10.92x on the 64x64 array, 11.12x on 64x128 and 10.65x on 64x256, each at 32 rows. NVFP4 gets worse on its wider array (4.79x down to 4.12x).
- **Takeaway:** When memory already limits the array, a wider array has almost nothing to speed up: the large gain seen at 64 GB/s shrinks to about two percent. Widening the array is only worth studying together with more memory bandwidth.
- **Reopen if:** Worth another look for trees beyond 64 rows, where the wider array helps more, or on a system whose memory outruns the array.
- **Where:** `research/fig2_sphinx_calibrated_20261103/out_isoarea_bw32/isoarea_summary.md`, `research/fig2_sphinx_calibrated_20261103/out_isoarea_bw32/isoarea_table.csv`

### Hypothetical doubled array weight feed for NF4 at 64 GB/s (2026-11-12, positive)

- **Asked:** If the array could load two weight rows per cycle through a wider bank port, how much of the NF4 two-row cost jump would go away?
- **Did:** Compiled the NF4 target at 1 to 128 rows, the DFlash drafter at two block sizes and the EAGLE-3 drafter passes with the array filling two weight rows per cycle through a 256-byte … *Basis:* Llama-3.1-8B-Instruct, DFlash and EAGLE-3 drafter shapes with seeded random weights; NF4/INT6; 64 GB/s. *Evidence:* hypothetical.
- **Found:** With the doubled feed a two-row NF4 pass costs 83.42 ms instead of 132.12 ms, and a 32-row pass 95.95 ms instead of 142.63 ms. The one-row cost is unchanged, and by 64 rows the gain is gone.
- **Takeaway:** Doubling how fast the array takes weights removes most of the NF4 jump for small and medium trees, which moves the best tree to fewer rows and brings speculation at 64 GB/s most of the way to its 32 GB/s level. It is a sensitivity for the hardware family, not a Sphinx result.
- **Caveat:** The patch is not calibrated against the chip's hardware description.
- **Where:** `research/fig2_sphinx_calibrated_20261103/runs_feed2`, `research/fig2_sphinx_calibrated_20261103/runs_feed2/target_nf4_n2_r256/summary.json`

### Tree depth and why rounds end at 64 rows, greedy matching (2026-11-10, mixed)

- **Asked:** Does a deeper EAGLE-3 tree at 64 rows raise throughput, and what ends a round?
- **Did:** Replayed saved BF16 features on a laptop CPU at 64 rows with 10 candidates per node and depths 5, 6, 7, 8 and 10. Classified how every depth-5 round ended. *Basis:* Llama-3.1-8B-Instruct with EAGLE-3, BF16 features; the 16 checkpoint questions (256-token cap, 3,185 tokens). *Evidence:* mixed.
- **Found:** Deepening the tree from depth five to depth seven raises tokens per round by 8.2% but throughput by only 1.2% (BF16 costs) to 1.4% (NF4 costs). At depth five, 41.8% of rounds end because the tree ran out of depth, and 38% end because the tree offered a continuation and the target chose a different token.
- **Takeaway:** Under exact greedy matching, extra depth is about break-even: deeper levels are reached rarely and each costs a drafter pass. Rounds mostly end at the depth cap or on a draft the target did not pick, which is what led to testing a relaxed acceptance rule next.
- **Reopen if:** Depth is worth revisiting when drafter passes get cheaper or acceptance is relaxed.
- **Where:** `research/fig2_sphinx_calibrated_20261103/acceptance_runs/depth_probe_20261110.md`, `research/fig2_sphinx_calibrated_20261103/acceptance_runs/probe_round_endings.py`

### Typical acceptance on EAGLE-3: first live BF16 probe, 16 questions (2026-11-10, positive)

- **Asked:** How many more tokens per round does a relaxed (typical) acceptance rule give EAGLE-3, and does it make deeper trees pay?
- **Did:** Ran EAGLE-3 with live tree verification on a Modal A100 GPU twice on the same questions: once with greedy matching (accept a drafted token only if it is the target's top choice) … *Basis:* Llama-3.1-8B-Instruct with the official EAGLE-3 drafter, BF16, live tree verification; the 16 checkpoint questions, 256-token cap. *Evidence:* measured for tokens per round.
- **Found:** Typical acceptance raised tokens per round from 5.187 to 6.057 at depth five (+16.8%) and from 5.569 to 6.891 at depth seven (+23.7%).
- **Takeaway:** The relaxed rule gives a clear but lossy gain and is what makes deeper trees pay. This 16-question probe overstated the gain; quote the 48-question sweep and its held-out check instead.
- **Caveat:** Superseded the same day by the 48-question sweep, which measured gains of 1.14 at depth 5 and 1.19 at depth 7.
- **Where:** `research/fig2_sphinx_calibrated_20261103/acceptance_runs/typical_probe_20261110.md`, `research/fig2_sphinx_calibrated_20261103/acceptance_runs/typical_probe.py`

### Best tree shapes under typical acceptance: 48-question screen plus held-out check (2026-11-10, positive)

- **Asked:** With typical acceptance on, which tree shape gives the most tokens per round and the most modelled throughput on each hardware line?
- **Did:** Screened 47 tree shapes under the typical rule and 6 greedy controls with live BF16 tree verification on 48 MT-Bench first turns, fixed the winners in a plan file, then checked … *Basis:* Llama-3.1-8B-Instruct with the official EAGLE-3 drafter, BF16, live tree verification. *Evidence:* mixed.
- **Found:** On the held-out questions the shape N64_D7_K10 accepts 6.79 tokens per round under the typical rule against 5.63 under greedy matching, a ratio of 1.21 (paired interval 1.16 to 1.25). Priced on the NF4 64x64 line with this borrowed BF16 acceptance, it reaches 8.67x plain BF16 decoding.
- **Takeaway:** The typical rule is a steady gain of about a fifth over greedy matching at any sensible shape, and it moves the best depth from 5 to between 7 and 9. Fine shape choices (four or more candidates per node, a reserved deep path) do not matter, and trees above 64 rows lose on the 64x64 array.
- **Caveat:** No judge model was run in this folder; the outputs were scored later in research/typical_quality_20261117.
- **Where:** `research/fig2_sphinx_calibrated_20261103/runs_typical`, `research/fig2_sphinx_calibrated_20261103/acceptance_runs/typical_arrangements_20261110.md`

### Typical acceptance with a live NF4/INT6 target and drafter (2026-11-10, positive)

- **Asked:** Does the typical-acceptance gain measured on BF16 hold when the target and drafter are quantized to the Sphinx NF4/INT6 mix?
- **Did:** Ran greedy and typical live tree verification with the NF4/INT6 target and INT6 drafter at the two winning shapes on 16 held-out questions, then repriced the NF4 hardware lines … *Basis:* Llama-3.1-8B-Instruct NF4/INT6 target with an INT6 EAGLE-3 drafter (quantization simulated on a GPU), live tree verification. *Evidence:* measured for acceptance.
- **Found:** At shape N64_D7_K10 the quantized run accepts 6.30 tokens per round under the typical rule against 4.83 under greedy matching, a ratio of 1.30. Priced with this measured acceptance, the NF4 64x64 line reaches 8.04x plain BF16 decoding. Live greedy output matched the quantized one-token-at-a-time baseline in 0 of 16 answers.
- **Takeaway:** The relaxed rule gains about as much on the quantized model as on BF16 (the difference is not resolved with 16 questions), so the lossy curve can use measured NF4 acceptance instead of borrowed BF16 acceptance. Quantized acceptance is lower than BF16 under both rules.
- **Caveat:** Only two shapes at depth 7 on 16 questions.
- **Where:** `research/fig2_sphinx_calibrated_20261103/acceptance_runs/typical_arrangements_20261110.md`, `research/fig2_sphinx_calibrated_20261103/out_typical/nf4_live/arrangements.md`

### Compile campaign tooling and the run folders that price every study (2026-11-03, infrastructure)

- **Asked:** How are Sphinx cost estimates produced and stored so that later studies can reuse them without recompiling?
- **Did:** Rewrote the September cost profilers so the compiler checkout is a parameter. *Basis:* Layer shapes of Llama-3.1-8B-Instruct, the Llama-3.2-1B draft model and the EAGLE-3 and DFlash drafters, with seeded random weights. *Evidence:* projection.
- **Found:** The main ledger records 223 jobs: 218 completed and 5 failed (the 160-row compiles under the default cache setting, later recompiled in a second run family). The ledger for the lower bandwidth records 80 jobs, all complete. Every completed run keeps a manifest, a summary and a log; the failed runs have no summary.
- **Takeaway:** Look in these run folders before asking for a new compile, and price through lab/price.py, which reads the summaries in runs, runs_bw32 and runs_feed2 directly. Do not move or rename the folders.
- **Where:** `research/fig2_sphinx_calibrated_20261103`, `research/fig2_sphinx_calibrated_20261103/README.md`

### Two-layer compile to check the one-layer cost scaling rule (2026-11-03, infrastructure)

- **Asked:** Is it safe to compile one decoder layer and scale it to 32 layers, given that the last layer is built differently?
- **Did:** Compiled the NF4 target with two decoder layers instead of one, at one row and at 24 rows, and compared the full-model estimates with the one-layer runs. *Basis:* Llama-3.1-8B-Instruct layer shapes with seeded random weights (cost only, no prompts); NF4/INT6; 64 GB/s; Voyager compiler db08440. *Evidence:* projection.
- **Found:** Compiling two layers instead of one gives the same full-model estimate for NF4: 77.61 ms at one row and 139.97 ms at 24 rows in both cases.
- **Takeaway:** The rule behind every cost in this folder (compile one layer, multiply the layer part by 32, add the rest) holds for the two cases tested. Only NF4 at two tree sizes was checked, and the result has no written note; it lives in the run summaries.
- **Where:** `research/fig2_sphinx_calibrated_20261103/runs/target_nf4_n1_layers2/summary.json`, `research/fig2_sphinx_calibrated_20261103/runs/target_nf4_n24_layers2/summary.json`

### First join of EAGLE-3 acceptance with calibrated costs at 64 GB/s (2026-11-03, mixed)

- **Asked:** Do the speedups from quantization and from EAGLE-3 speculation multiply on Sphinx?
- **Did:** Joined the compiled target and drafter costs with EAGLE-3 acceptance from saved replays (October tables plus new CPU replays) at 24 to 60 rows. *Basis:* Llama-3.1-8B-Instruct with the official EAGLE-3 drafter. *Evidence:* projection.
- **Found:** At 60 rows EAGLE-3 gives 3.46x over plain decoding on BF16 but only 1.92x on NF4. NF4 alone is 3.37x faster than BF16, so the total is 6.46x, against 11.68x if the two gains multiplied.
- **Takeaway:** At 64 GB/s, 4-bit quantization and speculation do not multiply, because the two-row jump makes every verification pass cost almost twice a plain NF4 step. This first join rests on 6 and 12 prompts from unmatched prompt sets.
- **Reopen if:** Nothing to rerun here. The conclusion changes only if the one-row feed price changes, because that rescales every NF4 ratio.
- **Where:** `research/fig2_sphinx_calibrated_20261103/summary.md`, `research/fig2_sphinx_calibrated_20261103/fig2_panel_c.csv`

### EAGLE-3 acceptance at 30 to 60 tree rows by offline CPU replay (2026-11-03, infrastructure)

- **Asked:** What does EAGLE-3 accept per round at the tree sizes of the reference paper's figure (30, 40, 50 and 60 rows), without new GPU runs?
- **Did:** Re-ran the official EAGLE-3 drafter on a laptop CPU over target features saved by the September 7 GPU runs, rebuilt trees at 30, 40, 50 and 60 rows (depth 5, with 10 and with 6 … *Basis:* Llama-3.1-8B-Instruct with the official EAGLE-3 drafter. BF16 basis: 6 MT-Bench questions, 128-token cap, 692 tokens. Quantized basis …. *Evidence:* oracle replay.
- **Found:** On the BF16 basis tokens per round (root included) rise from 4.465 at the smallest tree to 4.772 at the largest; on the quantized basis from 4.396 to 4.703. The wider candidate list won at every size. Replay at the recorded round boundaries matched 97.5% of BF16 rounds, and the quantized replay reads 2.9% below the recorded GPU run at the largest size.
- **Takeaway:** Read the label column of acceptance.csv before using a row: three rows once labelled BF16 were quantized-basis replays. The offline CPU replay is a cheap and near-exact tool on BF16 features and carries about a three percent error on quantized features. Larger trees add acceptance only slowly.
- **Where:** `research/fig2_sphinx_calibrated_20261103/eagle3_replay_rows_20261103.md`, `research/fig2_sphinx_calibrated_20261103/acceptance.csv`

### EAGLE-3 accepted length at six precisions and six tree sizes (2026-11-03, positive)

- **Asked:** How much accepted length does EAGLE-3 lose when the target and drafter are quantized, and how does it grow with tree size up to 160 rows?
- **Did:** On a Modal A100 GPU, ran each quantized target one token at a time and saved its output and features. *Basis:* Llama-3.1-8B-Instruct with the official EAGLE-3 drafter, target and drafter quantized alike: BF16, NF4/INT6 (the Sphinx mix), INT8, FP8 …. *Evidence:* oracle replay.
- **Found:** At 64 rows tokens per round (root included) are 5.145 for BF16 and 4.804 for NF4/INT6; INT8 and FP8 match BF16, and power-of-two FP4 collapses to 3.553. Growing the tree to 160 rows lifts BF16 only to 5.362.
- **Takeaway:** Eight-bit formats cost no acceptance. The Sphinx NF4/INT6 mix costs about a third of a token per round. Plain 4-bit floating point with coarse scales breaks the drafter. Acceptance flattens with tree size, so rows beyond 64 buy very little under exact matching.
- **Caveat:** This isolates how good the proposals are; it is not live tree verification of a quantized target, which is not lossless yet.
- **Where:** `research/fig2_sphinx_calibrated_20261103/acceptance_runs/README.md`, `research/fig2_sphinx_calibrated_20261103/acceptance_checkpoints.csv`

### Verification cost beyond 64 rows and best tree size at 64 GB/s (2026-11-03, positive)

- **Asked:** Where does a larger tree stop paying once measured acceptance is priced with compiled costs up to 160 rows?
- **Did:** Compiled the target at 1, 16, 32, 64, 96, 128 and 160 rows for five precisions, in a second run family with a larger cache chunk so that 160 rows compiles, and joined the costs … *Basis:* Llama-3.1-8B-Instruct with EAGLE-3; BF16, NF4/INT6, INT8, W4A16 and NVFP4 cost lines; 64 GB/s; Voyager compiler db08440; Sphinx 64x64 array. *Evidence:* projection.
- **Found:** The NF4 target pass costs 153.48 ms at 64 rows and 225.03 ms at the next size compiled, while acceptance barely grows. Speedup over plain BF16 decoding therefore peaks at 6.55x at 64 rows, and at 160 rows EAGLE-3 on NF4 is slower than plain NF4 decoding (0.94x).
- **Takeaway:** The array holds 64 rows. Past that the quantized target pass leaves its flat cost shelf and grows with every added row, while acceptance barely moves. Keep trees at 64 rows or fewer on this array; the best size is 32 to 64 rows for every precision.
- **Caveat:** Controller, tree-building and cache work are priced at zero, and quantized acceptance is oracle replay.
- **Where:** `research/fig2_sphinx_calibrated_20261103/acceptance_runs/README.md`, `research/fig2_sphinx_calibrated_20261103/out_checkpoints/summary.md`

## Methods compared, and answer quality

### EAGLE-3 typical acceptance (lossy) priced on the same seven bases (2026-11-13, mixed)

- **Asked:** How much more speedup would EAGLE-3 give on the accelerator model if it kept drafted tokens by the lossy typical-acceptance rule instead of exact …
- **Did:** make_figures.py took tokens per step from live A100 runs of EAGLE-3 with typical acceptance (a drafted token is kept when the target gives it enough probability, even if it is not … *Basis:* Llama-3.1-8B-Instruct with the EAGLE-3 drafter. Acceptance measured at BF16 on an A100 with EAGLE's system prompt (the greedy rows of the …. *Evidence:* mixed.
- **Found:** On BF16, typical acceptance commits 6.80 tokens per step on the larger tree, against 5.72 for the lossless greedy rule in the same live setup. Priced at each basis's fastest shape, that is 4.59x over plain decoding with BF16 at the higher bandwidth and an estimated 3.73x with NF4 at the lower bandwidth, where the best lossless method reads 3.36x.
- **Takeaway:** Typical acceptance lifts tokens per step by about a fifth at the same tree shape, enough to put it above every lossless method in this table, but it changes the output: keep it in a separate lossy column next to a quality score (the judge study of 2026-11-17 supplies one).
- **Reopen if:** Redo when typical acceptance has been run at NF4/INT6 on the same 16 questions with the same prompt template as the greedy rows.
- **Where:** `research/sphinx_vllm_methods_20261113/README.md`, `research/sphinx_vllm_methods_20261113/sphinx_numbers.csv` · CLAIMS.md A3

### vLLM GPU sweep of three speculative methods at four target precisions (2026-11-13, mixed)

- **Asked:** On a real GPU, how much do EAGLE-3, DFlash and standard speculative decoding speed up Llama-3.1-8B-Instruct, and does the gain survive a quantized …
- **Did:** scripts/vllm_harness.py ran plain decoding, EAGLE-3 (5 drafted tokens per step), DFlash (9) and standard speculative decoding with a separate Llama-3.2-1B-Instruct draft model (5) … *Basis:* Llama-3.1-8B-Instruct on one NVIDIA RTX PRO 6000 with vLLM 0.33.0: measured wall-clock speed, with no accelerator cost model and no …. *Evidence:* measured.
- **Found:** EAGLE-3 and DFlash chains both give 2.59x over plain decoding with a BF16 target, and 1.97x and 2.08x with an NVFP4 target. Standard speculative decoding gives 1.41x at BF16 and 0.58x at NVFP4, which is slower than plain decoding.
- **Takeaway:** On a GPU, EAGLE-3 and DFlash chains keep paying with a quantized target, but the multiplier shrinks by a fifth to a quarter, because the drafter's time per step stays fixed while the target pass gets shorter.
- **Reopen if:** Rerun when a GPU harness can verify trees, with more varied questions, repeated timings and quantized drafters.
- **Where:** `run_logs/vllm/sweep_20261113-101823`, `research/sphinx_vllm_methods_20261113/README.md` · CLAIMS.md A8

## DFlash and DDTree

### Chat template check: user-only prompt against EAGLE-3's system prompt (2026-11-13, mixed)

- **Asked:** Does DFlash + DDTree still beat EAGLE-3 when both run under EAGLE-3's default system prompt?
- **Did:** Reran the oracle replays of both methods on the 16 held-out prompts with the system prompt 'You are a helpful assistant.', at BF16 and at Sphinx NF4/INT6 (four Modal A100 runs). *Basis:* Target Llama-3.1-8B-Instruct. *Evidence:* projection.
- **Found:** Under the system prompt the unquantized comparison becomes a near-tie: 3.90x for DFlash + DDTree against 3.82x for EAGLE-3. On the balanced basis DFlash + DDTree still leads, 3.26x against 3.03x.
- **Takeaway:** Without quantization the DFlash lead shrinks to two or three percent under EAGLE-3's own system prompt, which 16 prompts cannot tell from a tie, so do not claim an unquantized DFlash lead and never compare the two methods across templates.
- **Reopen if:** If a claim needs the unquantized ranking or the exact 4-bit acceptance loss, rerun both templates on more prompts.
- **Where:** `run_logs/eagle3_matched_heldout16_system_20261113`, `research/dflash_ddtree_opt_20261112/README.md`

### Tree-building rules: plain DDTree against calibrated, fixed and per-round-size trees (2026-11-12, negative)

- **Asked:** Can a smarter way of choosing which candidate branches to verify beat plain DDTree?
- **Did:** Compared five rules offline on the saved candidate lists: the official single chain; DDTree, which ranks branches by the drafter's own probabilities; DDTree with those … *Basis:* Target Llama-3.1-8B-Instruct. *Evidence:* projection.
- **Found:** On the balanced basis with measured four-bit acceptance, the official chain gives 2.62x, plain DDTree 3.31x, recalibrated DDTree 3.30x, per-round tree sizing 3.29x and one fixed tree 3.03x. The README puts the effect of both smarter rules at about 0.5% either way. The fixed tree is worse on every basis.
- **Takeaway:** Do not spend more time on recalibrating the drafter's probabilities or on per-round tree sizing; what matters is building the tree afresh each round instead of using a chain or one fixed shape.
- **Reopen if:** A drafter whose probabilities are poorly calibrated (newly trained or more heavily quantized); a cost curve with a sharp step inside the useful tree sizes, where …
- **Where:** `research/dflash_ddtree_opt_20261112/README.md`, `research/dflash_ddtree_opt_20261112/table.csv`

### DFlash draft block size: 5, 8, 10, 13 or 17 tokens (2026-11-12, negative)

- **Asked:** Does a shorter or longer DFlash draft block give a better speedup than the block of 13 used first?
- **Did:** Ran the frozen drafter once per reference position on a Modal A100 GPU (402 seconds) to save its top-32 candidates for blocks of 5, 8, 10 and 17; block 13 already existed. *Basis:* Target Llama-3.1-8B-Instruct. *Evidence:* borrowed.
- **Found:** On the balanced basis (unquantized acceptance borrowed, because four-bit lists exist for two blocks only) plain DDTree gives 3.43x at block ten, 3.45x at thirteen, 3.39x at seventeen, 3.35x at eight and 2.99x at five. With measured four-bit acceptance the two middle blocks stay level. The drafter pass costs almost the same at every block size.
- **Takeaway:** Block size is not a lever from block ten to block seventeen (within two percent), and block eight gives up about three percent, so keep ten or thirteen. Very short blocks lose because an accepted path can never be longer than the block.
- **Reopen if:** A drafter trained for a different block length, or prompts with long predictable runs (code, copying) where a longer block could be accepted more often.
- **Where:** `research/dflash_ddtree_opt_20261112/README.md`, `research/dflash_ddtree_opt_20261112/table_bf16_acceptance.csv`

### INT8 target priced with borrowed BF16 acceptance (2026-11-12, mixed)

- **Asked:** How does an 8-bit target compare with the 4-bit one for DFlash + DDTree on Sphinx?
- **Did:** Priced the block-13 replays with compiled INT8 (8-bit) target and drafter costs at 32 and 64 GB/s. No INT8 acceptance run exists, so BF16 acceptance was reused. *Basis:* Target Llama-3.1-8B-Instruct. *Evidence:* borrowed.
- **Found:** At the faster memory speed the eight-bit system reaches 3.61x over its own plain decoding and 25.7 tokens per second, against 26.3 for the four-bit system with measured acceptance. At the slower memory speed it reaches 13.4 tokens per second against 22.4 for four-bit. Eight-bit acceptance was not measured; unquantized acceptance is reused.
- **Takeaway:** An 8-bit target gets a full speculation multiplier at 64 GB/s but still does not pass the 4-bit system in tokens per second, and it is far behind at 32 GB/s. Treat the INT8 rows as optimistic until INT8 acceptance is measured.
- **Reopen if:** Measure INT8 acceptance with one GPU run like the NF4 one if INT8 becomes a serious option, for example for answer quality.
- **Where:** `research/dflash_ddtree_opt_20261112/README.md`, `research/dflash_ddtree_opt_20261112/table.csv`

### Drafting over a 32k or 64k low-id vocabulary (FR-Spec style) (2026-11-12, negative)

- **Asked:** Can the drafter save time by scoring only a frequent-token subset of the 128k vocabulary without losing much acceptance?
- **Did:** Re-scored the saved candidate lists keeping only tokens whose id is below a cap of 32k or 64k. *Basis:* Target Llama-3.1-8B-Instruct; frozen z-lab DFlash drafter. Offline re-score of saved top-32 candidate lists. *Evidence:* oracle replay.
- **Found:** With the smaller cap, 7.6% of reference tokens cannot be drafted and acceptance falls by 11% to 14%. The output head takes 8.2 ms of the 27.9 ms drafter pass, so a smaller head could save at most about 4% of round time. No result file was saved; the acceptance numbers exist only in the README.
- **Takeaway:** Cutting the draft vocabulary by token id is a dead end: it loses several times more accepted tokens than the smaller output head could save in time.
- **Reopen if:** Only with a real corpus frequency table, as FR-Spec uses, instead of low token ids, and only if the output head becomes a much larger share of the round.
- **Where:** `research/dflash_ddtree_opt_20261112/README.md`, `tools/dflash_tree_policies.py`

### Saved DFlash candidate lists and the offline tree-policy search tool (2026-11-12, infrastructure)

- **Asked:** Can any DFlash tree rule, tree size and hardware basis be scored offline, without running the model again?
- **Did:** Saved the frozen drafter's top-32 candidates at every reference position: four more block sizes at BF16, blocks 10 and 13 at NF4/INT6, and both precisions again under the system … *Basis:* Target Llama-3.1-8B-Instruct. *Evidence:* oracle replay.
- **Found:** The BF16 lists cover 11,523 reference positions on the eighty prompts and the NF4/INT6 lists 11,565. One full search over every block, rule, tree size and basis takes about 36 seconds on a CPU. On the sixteen held-out prompts the block-thirteen chain gives 3.567 tokens per round, the value the earlier future-features study reported.
- **Takeaway:** Any new tree rule, tree size or cost table for this drafter can be scored in seconds from these lists, with no GPU run. Three studies dated 2026-11-30 already read them, yet they sit only in run_logs (ignored by git) and, according to the README, on the Modal results volume, so keep a copy.
- **Where:** `run_logs/dflash_topk_multi_20261112`, `tools/dflash_tree_policies.py`

### DFlash draft trees built from one drafter pass with the DDTree rule (2026-11-12, positive)

- **Asked:** If the single DFlash drafter pass is turned into a tree of alternatives instead of one chain, how many more tokens does each round keep, and what …
- **Did:** A cloud GPU job (Modal A100, 73 s) saved the drafter's 32 most likely tokens for each of its 12 draft positions at every position of the saved reference answers. *Basis:* Llama-3.1-8B-Instruct with the z-lab DFlash drafter (12 draft positions plus the root row). A row is one token position the target checks …. *Evidence:* mixed.
- **Found:** At the chain's own 13 rows a tree keeps 4.177 tokens per round against 3.567 for the official chain, and a 60-row tree keeps 4.955. Priced at 64 GB/s, the 60-row tree gives 2.14x over plain decoding at NF4 cost with BF16 acceptance borrowed (chain: 1.69x), and 3.85x at BF16.
- **Takeaway:** Submit a tree, not the official chain, whenever extra verify rows are cheap: it costs no extra drafter pass, though most of the gain is in by about 24 rows. The tree rule is published prior art (DDTree, arXiv 2604.12989), so it cannot be claimed as the new method.
- **Caveat:** Main caveat: acceptance is BF16 only and comes from replay, where the drafter always sees the reference answer's features rather than those a live tree verify would …
- **Where:** `research/dflash_tree_replay_20261112`, `research/dflash_tree_replay_20261112/README.md`

### DFlash tree against EAGLE-3 trees on the same 16 prompts (2026-11-12, positive)

- **Asked:** On identical prompts, does a DFlash tree keep more tokens per round than an EAGLE-3 tree of the same size, and which is faster on Sphinx?
- **Did:** A cloud GPU job (Modal A100, 138 s, about $0.11) replayed EAGLE-3 on the same 16 held-out prompts at five tree sizes from 24 to 60 rows, all at depth 5, which is priced as five … *Basis:* Llama-3.1-8B-Instruct. *Evidence:* mixed.
- **Found:** Acceptance is a tie at 24 rows (EAGLE-3 4.531 tokens per round, DFlash 4.548) and EAGLE-3 is ahead at 60 rows (5.062 against 4.955).
- **Takeaway:** With BF16 acceptance, DFlash with a tree leads EAGLE-3 because it drafts in one pass, not because it guesses better. Expect the lead to move with anything that changes drafting cost relative to verification cost, and with EAGLE-3's tree depth, so re-check the ranking on every new cost basis.
- **Caveat:** Main caveat: only 7 of the 16 reference answers are token-identical between the two software stacks, so each method is scored on its own greedy answer (the 7-prompt …
- **Where:** `research/dflash_tree_replay_20261112`, `research/dflash_tree_replay_20261112/README.md`

### Cost of one DFlash drafter pass across block size, precision and bandwidth (2026-11-12, positive)

- **Asked:** How does the cost of one DFlash drafter pass change with the number of rows it drafts, the context rows it carries over from the previous round …
- **Did:** Compiled the complete DFlash drafter (input projection, 5 layers, and the target's 128k-token output head with log-softmax) 26 times with random weights: blocks of 5, 8, 10, 13 … *Basis:* DFlash drafter for Llama-3.1-8B-Instruct, seeded random weights (cost only, no prompts). BF16 (16-bit floats), NF4 (4-bit weights, 6-bit …. *Evidence:* projection.
- **Found:** At 64 GB/s one drafter pass costs 27.9 ms at NF4 and 53.6 ms at BF16. Growing the block from 5 to 17 rows adds at most 6.7%, and changing how many context rows are carried adds at most 2.5%. Halving the bandwidth roughly doubles the BF16 pass but raises the NF4 pass only 13%, to 31.5 ms, because at 64 GB/s the NF4 pass is limited by compute, not by memory.
- **Takeaway:** Block size and carry are free choices on the drafting side, so pick them for acceptance: the pass is set by the weights it loads once per round (the drafter and the shared output head), not by the rows drafted.
- **Caveat:** Main caveat: these are compiler estimates with random weights.
- **Where:** `research/dflash_cost_sweep_20261112`, `research/dflash_cost_sweep_20261112/README.md`

### DFlash chain and tree speedup at 32 GB/s against 64 GB/s (2026-11-12, positive)

- **Asked:** What speedup does DFlash, as a chain and as a tree, give on Sphinx when memory bandwidth is 32 GB/s instead of 64 GB/s?
- **Did:** summarize.py joined the held-out DFlash acceptance from the tree replay with compiled target and drafter costs at both bandwidths, for the chain and for trees of 8 to 128 rows … *Basis:* Llama-3.1-8B-Instruct with the DFlash drafter. *Evidence:* borrowed for the NF4 and INT8 rows.
- **Found:** At NF4 cost with BF16 acceptance borrowed, the best DFlash tree gives 3.46x over plain decoding at 32 GB/s against 2.14x at 64 GB/s, and the best tree shrinks to 24 rows. The cause is the plain step: at 64 GB/s a 2-row verify costs 1.70 times a plain step, while at 32 GB/s it costs no more than one.
- **Takeaway:** Speculation pays most on a system where a plain one-token step is already as slow as a many-row verify, so state the bandwidth with every NF4 speedup and do not read a higher speedup as a higher token rate. For current numbers use the later tables built on measured NF4 acceptance.
- **Caveat:** Main caveat: the NF4 and INT8 rows borrow BF16 acceptance; research/dflash_ddtree_opt_20261112 and research/sphinx_vllm_methods_20261113 repeat the pricing with measured …
- **Where:** `research/dflash_cost_sweep_20261112`, `research/dflash_cost_sweep_20261112/README.md`

### Early comparison of standard speculative decoding, DFlash and EAGLE-3 at 64 GB/s (2026-11-12, mixed)

- **Asked:** How do standard speculative decoding, the DFlash chain, the DFlash tree and EAGLE-3 trees compare in tokens per round, round cost and speedup on …
- **Did:** make_figures.py recomputed tokens per round over the first 160 tokens of each answer for five methods (standard speculative decoding with a Llama-3.2-1B draft model and 7 draft … *Basis:* Llama-3.1-8B-Instruct for DFlash and EAGLE-3. Costs at BF16 and NF4 (4-bit weights, 6-bit activations), 64 GB/s, Voyager compiler commit …. *Evidence:* mixed.
- **Found:** At NF4 cost and 64 GB/s, with BF16 acceptance borrowed, the two 64-row trees are level (DFlash 2.14x over plain decoding, EAGLE-3 2.16x) and the DFlash chain gives 1.69x. EAGLE-3 with typical acceptance, which changes the output, reads 2.58x with no quality score attached. Standard speculative decoding is last at 1.20x, a row that was later retired.
- **Takeaway:** Use this folder only to trace old figures; research/sphinx_vllm_methods_20261113 replaces it.
- **Reopen if:** Do not redo it; the matched comparison of 2026-11-13 replaced it.
- **Where:** `research/method_comparison_20261112`, `research/method_comparison_20261112/numbers.csv`

## Rows: what they cost and how to make them pay

### Ceiling of perfect row selection for 64-row EAGLE-3 trees (2026-11-30, negative)

- **Asked:** If a 64-row EAGLE-3 tree always kept the right candidates, how many more tokens would each round commit?
- **Did:** Re-scored the saved EAGLE-3 candidate pools at depths 5, 7 and 9 (10 candidates per node): today's rule keeps the 63 candidates the drafter scores highest, while an oracle keeps … *Basis:* Llama-3.1-8B-Instruct with the EAGLE-3 drafter, which grows a candidate tree level by level. Main basis: NF4 target (4-bit weights, 6-bit …. *Evidence:* oracle replay for tokens per round.
- **Found:** On the NF4 target, perfect selection adds +6.5% tokens per round at the shallowest depth and +12.9% at the deepest; BF16 is slightly lower. At the shallowest depth it commits 5.04 tokens per round, and simply growing the tree fourfold reaches 5.03.
- **Takeaway:** Row choice is a small lever for EAGLE-3: even a selector that knew the answer would add only about a tenth more tokens per round, which the README puts down to EAGLE-3 already scoring each candidate given its parent.
- **Reopen if:** Reopen only if the drafter itself changes (depth, how many nodes are expanded, or candidates per node), since those set the ceiling.
- **Where:** `research/make_rows_pay_20261130`, `research/make_rows_pay_20261130/README.md` · CLAIMS.md A12

### Why accepted EAGLE-3 paths stop, today and under perfect selection (2026-11-30, positive)

- **Asked:** When the accepted path in a 64-row EAGLE-3 tree ends, what ended it, and what would end it if rows were chosen perfectly?
- **Did:** Sorted every round of the saved EAGLE-3 pools (depths 5, 7 and 9, 10 candidates per node, a pool of 510 candidates per round at depth 5) by why its accepted path stopped: depth … *Basis:* Llama-3.1-8B-Instruct with the EAGLE-3 drafter, which grows a candidate tree level by level. NF4 target (4-bit weights, 6-bit activations) …. *Evidence:* oracle replay.
- **Found:** Today, at the shallowest depth tested, 29.2% of rounds stop because the right token was drafted but cut by the row budget, and 32.8% at the depth limit; at the two deeper depths budget cuts are the most common reason.
- **Takeaway:** The row budget is a real but shallow limit: lift it and the path ends soon after for a reason only the drafter can fix. Under perfect selection at the deepest depth, more than half of the stops are nodes the drafter never expanded, so gains must come from the drafter and not from row choice.
- **Caveat:** Main caveat: 12 questions, one tree size and one setting of candidates per node, in an oracle replay scored at the saved runs' round starts.
- **Where:** `research/make_rows_pay_20261130`, `research/make_rows_pay_20261130/README.md` · CLAIMS.md A12

### Speedup available from removing the per-row verification cost (2026-11-30, mixed)

- **Asked:** If part or all of the per-row verification cost were removed, how much faster would the baseline decoder be?
- **Did:** Re-priced the baseline decoder (DFlash + DDTree, block of 13) through lab/price.py at 24 and 64 rows, subtracting the fitted softmax slope, or the whole per-row slope, times the … *Basis:* Llama-3.1-8B-Instruct, NF4 (4-bit weights) at 32 GB/s memory bandwidth (the balanced reference system), 64x64 array, Voyager compiler …. *Evidence:* hypothetical.
- **Found:** At today's best tree size the baseline is 3.36x. Removing only the softmax's per-row cost gives 3.53x, and removing every per-row cost gives 3.74x. On a full-array tree the same two steps take 3.08x to 3.46x and 4.01x.
- **Takeaway:** The row price is a modest lever: a single-digit gain from the softmax alone and under a fifth even if rows were free, in which case the full-array tree becomes the better shape.
- **Reopen if:** Reopen if the compiler's author confirms the softmax's per-row time can be avoided by a different schedule (card H07).
- **Where:** `research/row_price_20261130`, `research/row_price_20261130/README.md` · CLAIMS.md A10

## Spare rows and cheaper feed-forward layers

### Staged fork: pick new tree branches from layer-8 target states during verification (2026-11-30, negative)

- **Asked:** Can spare verifier rows buy 20% more throughput if the target checks a 24-row draft tree through its first eight layers, uses those early states to …
- **Did:** On an A100 GPU the quantized target ran its first eight layers on each 24-row draft tree; a small regression fitted on the calibration prompts estimated, from layer 8, the … *Basis:* Llama-3.1-8B-Instruct (revision 0e9e39f) with the DFlash UltraChat drafter (revision d3af30d), both under the repo's Sphinx mixed fake …. *Evidence:* mixed.
- **Found:** The fork committed 4.75 tokens per round against 4.46 for the ordinary tree without a fork. Even with every extra row priced at zero that is only 1.06 times the baseline throughput.
- **Takeaway:** As tested, early target states raised the accepted length too little to pay for a second pass over the early layers: the fork committed barely more than an ordinary 64-row tree does (4.66 tokens per round) while each round cost about a third more than a baseline round.
- **Reopen if:** Only if the new branches can be chosen without a second pass over target layers, or if some proposal method reaches about 7.23 tokens per round at 64 rows, which is what …
- **Where:** `research/row_pilots_20261130/README.md`, `research/row_pilots_20261130/summary.json` · CLAIMS.md A13

### Best-case fork extensions with full target features and hindsight anchor choice (2026-11-30, mixed)

- **Asked:** At best, how many tokens per round could a 24-row tree plus four ten-node fork extensions commit, if the extensions were drafted with full target …
- **Did:** A single-thread CPU replay over the saved DFlash top-k lists: at each position of the saved answer it built the ordinary 24-row and 64-row trees, then the 24-row tree plus … *Basis:* Same model pair and quantization as the layer-8 fork (Llama-3.1-8B-Instruct, DFlash UltraChat drafter, Sphinx NF4 weights with 6-bit …. *Evidence:* oracle replay.
- **Found:** Tokens per round were 4.46 for the ordinary tree of twenty-four rows and 4.66 for the ordinary tree of sixty-four rows. With full features, four draft-ranked anchors gave 5.61 and the best anchor in hindsight gave 6.86 (a dynamic program that allows shorter commits gave the same).
- **Takeaway:** The staged fork cannot reach the 20% target even with perfect anchor choice, so the version left to try chooses all 64 nodes before the target pass starts.
- **Reopen if:** The README's proposed next test: a scoring head that picks all 64 nodes before the target pass, within a 5 ms allowance, must reach at least 6.45 tokens per round …
- **Where:** `research/row_pilots_20261130/README.md`, `research/row_pilots_20261130/fork_oracle.json` · CLAIMS.md A13

### Cheap fork proposals from a layer-2 nearest-neighbour lookup table (2026-11-30, negative)

- **Asked:** Can a cheap lookup keyed on the target's state after two layers propose useful fork branches, so that the drafter need not run again?
- **Did:** The target state after two layers was projected to 128 dimensions, the eight nearest positions from the calibration prompts were looked up, and their saved drafter distributions … *Basis:* Same model pair and quantization as the layer-8 fork (Llama-3.1-8B-Instruct, DFlash UltraChat drafter, Sphinx NF4 weights with 6-bit …. *Evidence:* oracle replay.
- **Found:** With four draft-ranked anchors the lookup blend needed 165 rounds for the five answers, the control with draft scores alone needed 164, and the ordinary tree with no fork needed 166. With the anchor chosen in hindsight the blend needed 154 rounds and the control 150. The lookup table held 1,167 positions.
- **Takeaway:** The lookup added nothing over reusing the draft's own scores, and with anchors a real decoder could choose neither beat a plain 24-row tree by more than a round or two; both needed more rounds than an ordinary 64-row tree (159), so the same rows do better as plain widening.
- **Reopen if:** Only with a much larger lookup table or a trained proposal head; eight fit prompts cannot rule those out, but nothing here suggests they would work.
- **Where:** `research/row_pilots_20261130/README.md`, `research/row_pilots_20261130/cheap_fork.json` · CLAIMS.md A13

### Cost of two input views through shared half-width feed-forward weights (2026-11-30, mixed)

- **Asked:** How much round time would Sphinx save if each feed-forward layer stored half its neurons and pushed two transformed copies (views) of each of 24 …
- **Did:** Compiled one target layer at 24 token rows with the feed-forward block replaced by the paired version (48 rows inside the block; the input transform, both output scales and the … *Basis:* Llama-3.1-8B-Instruct architecture with seeded random weights. *Evidence:* mixed.
- **Found:** Changing every layer brings a round from 194.80 ms to 150.87 ms with paired views, which is 1.29 times the throughput if acceptance stayed the same; a plain one-view half-width layer gives 1.32 times. On the GPU the paired kernel was also slower than one view, 0.175 ms against 0.159 ms.
- **Takeaway:** Halving the feed-forward width would cut the projected round by a bit more than a fifth, and a second view through the same weights adds only a little of that time back.
- **Reopen if:** The cost figures stand on their own and can be reused for any half-width feed-forward design.
- **Where:** `research/row_pilots_20261130/README.md`, `research/row_pilots_20261130/summary.json` · CLAIMS.md A13

### First repair of half-width feed-forward layers with fitted diagonal vectors (2026-11-30, negative)

- **Asked:** Does the target stay accurate when every feed-forward layer keeps only half of its 64-neuron groups, and does a second view with three fitted …
- **Did:** On an A100 GPU, kept the more important half of the 64-neuron groups in all 32 layers; the one-view model used the kept weights unchanged (plain pruning, no fitted vectors), and … *Basis:* Llama-3.1-8B-Instruct (revision 0e9e39f) under the repo's Sphinx mixed fake quantization (NF4 weights, 6-bit activations, floating-point …. *Evidence:* measured.
- **Found:** The pruned one-view model chose the intact model's next token at 49.8% of positions and the paired model with its fitted vectors at 46.4%; the mean KL divergence from the intact model (a distance between next-token distributions; lower is better) was 2.29 and 2.57 nats. Free-running answers collapsed into repeated fragments, formatting marks or blank lines.
- **Takeaway:** Removing half the feed-forward neuron groups in every layer breaks this model, and the paired view with its three fitted diagonal vectors did slightly worse than plain pruning, not better. This variant was replaced by the folded repair on the same day and has nothing left in it.
- **Reopen if:** No reason to retry this variant; a new attempt should start from the folded repair or from trained compression.
- **Where:** `research/row_pilots_20261130/README.md`, `research/row_pilots_20261130/ffn_gpu.json` · CLAIMS.md A13

### Folded ridge repair of half-width feed-forward layers, 26 of 32 layers (2026-11-30, negative)

- **Asked:** Does a stronger repair, folded into the stored weights, recover enough quality for a half-width target to keep its projected speed gain, and does the …
- **Did:** Kept the more important half of the individual neurons, fitted a ridge correction against the original feed-forward output, folded it into the stored down projection and … *Basis:* Llama-3.1-8B-Instruct with the DFlash UltraChat drafter under the repo's Sphinx mixed fake quantization (NF4 weights, 6-bit activations) …. *Evidence:* mixed.
- **Found:** The one-view repair chose the original target's next token at 60.9% of positions and the paired repair at 59.5%. Projected throughput was 32.06 tokens per second for one view and 29.77 for paired, against 22.92 for the original target, but on shorter and more repetitive answers.
- **Takeaway:** A raw tokens-per-second gain from a compressed target means little without a quality check, because a damaged model writes short, repetitive text that the drafter predicts easily.
- **Reopen if:** Only with a trained repair or an established structured-pruning method (the README names ZipLM as a baseline), a quality score showing answers comparable to the original …
- **Where:** `research/row_pilots_20261130/README.md`, `research/row_pilots_20261130/folded_gpu.json` · CLAIMS.md A13

## Removing target work and repairing it

### Choosing the draft tree before verification by retrieving similar past positions (2026-11-30, negative)

- **Asked:** Can fewer rounds be needed if the draft tree (the candidate continuations checked in one round) is chosen before the target runs, by mixing the …
- **Did:** For each position, retrieved the 64 most similar positions from 32 fit prompts, using a saved hidden state of the target at the last committed token and the shape of the draft … *Basis:* Llama-3.1-8B-Instruct target with the DFlash drafter and DDTree tree builder. NF4 (4-bit) weights with the repo's mixed activation …. *Evidence:* mixed.
- **Found:** Zero rounds saved: on the five test prompts the retrieval tree and the plain tree each needed 138 rounds at the chosen (smallest) size and 132 at the largest, with the same count on every question. On validation the best retrieval setting needed 292 rounds where the plain tree needs 291, and heavier retrieval weights needed more.
- **Takeaway:** On this sample, draft-rank patterns borrowed from similar positions added nothing to the plain DFlash ordering, so do not retry rank-pattern retrieval to shape trees without a new idea. A larger tree does not pay either, because each round costs more than the few rounds it saves.
- **Reopen if:** Only with a selector that reads the actual candidate tokens and the drafter's hidden states at each fork, which this retrieval did not (the README proposes such a head …
- **Where:** `research/sphinx_quality_20261130`, `research/sphinx_quality_20261130/README.md` · CLAIMS.md A14

### Removing eight separated target layers, each with its own fitted patch (2026-11-30, negative)

- **Asked:** Does removing eight separated layers that each matter little alone, each with its own patch, hold up better than removing one block?
- **Did:** Measured on eight validation prompts how much skipping each single layer shifts the full model's next-token probabilities, then removed the eight non-adjacent layers with the … *Basis:* Llama-3.1-8B-Instruct target with the DFlash drafter. *Evidence:* mixed.
- **Found:** The patches made the model worse: on the saved reference answers, agreement with the full model's next token fell from 62.7% without patches to 47.2% with them. Live, the patched model reached 19.66 tokens per second against 23.78 intact and failed all five task checks.
- **Takeaway:** Matching each removed layer's output with its own local patch did not protect the final token choice: the patches lowered agreement instead of raising it, and the folder does not test why. Layers that look unimportant one at a time cannot be removed together this way.
- **Reopen if:** Patches trained together against the model's final output instead of one layer at a time, and shown to keep the task answers in sequential decoding first.
- **Where:** `research/sphinx_quality_20261130`, `research/sphinx_quality_20261130/README.md` · CLAIMS.md A14

### Protecting the opening: full target for three rounds, then a pruned target (2026-11-30, negative)

- **Asked:** If the prompt and the first three rounds run on the full target and only later rounds use a pruned target, do the answers survive?
- **Did:** Live 24-row decoding on five test prompts: prompt processing and the first three speculative rounds used the intact target, then the decoder switched to the block-pruned or the … *Basis:* Llama-3.1-8B-Instruct target with the DFlash drafter. *Evidence:* mixed.
- **Found:** The protected opening rescued one answer of five for each pruned model (the one-sentence family-relationship question); arithmetic and coding still failed. Throughput was 23.94 tokens per second against 23.78 intact for the block version and 21.01 against 23.96 for the dispersed version.
- **Takeaway:** A clean start does not carry a damaged model: once the pruned target takes over, the answer drifts into loops.
- **Reopen if:** Only after some pruned target passes the task checks by itself.
- **Where:** `research/sphinx_quality_20261130`, `research/sphinx_quality_20261130/README.md` · CLAIMS.md A14

### Best-case routing of each request to the fastest policy that still passes (2026-11-30, negative)

- **Asked:** If a router knew outcomes in advance and sent each request to the fastest tested policy that still passes, how much faster would it be than always …
- **Did:** An offline calculation on the saved live runs: for each of the five test questions it lists the live policies whose answer passed where the intact decoder's also passed, prices … *Basis:* The five test prompts (questions 89, 97, 107, 119, 127) and the saved live runs of this folder: Llama-3.1-8B-Instruct, NF4 (4-bit) weights …. *Evidence:* hypothetical.
- **Found:** The best case is 1.00x: the router chose the intact decoder for every question. Only the family-relationship question had any passing pruned option (the two protected-opening runs), and the intact decoder was faster than both there: 974 ms for the shared 25 tokens, against 1524 ms for the dispersed protected-opening run.
- **Takeaway:** Routing cannot rescue the layer-removal policies, because none of them is both correct and faster on any question. A router is only worth building once some cheaper policy passes the task checks where it is also faster.
- **Reopen if:** A cheaper policy that passes at least the intact decoder's task checks on part of a larger prompt set while being faster there.
- **Where:** `research/sphinx_quality_20261130`, `research/sphinx_quality_20261130/README.md` · CLAIMS.md A14

### Compiled cost of a repair patch and of a layer without feed-forward (2026-11-30, infrastructure)

- **Asked:** On the balanced Sphinx system, what does one small repair patch add to a round, and how much does a round save when whole layers or their …
- **Did:** Two new Voyager compiles of one target layer at 24 rows: one with the patch (a scale, an offset and two small matrices that pass the signal through 64 numbers) added after the … *Basis:* Llama-3.1-8B-Instruct architecture with seeded random weights (cost only, no acceptance). NF4 (4-bit) weights with the mixed activation …. *Evidence:* projection.
- **Found:** One patch adds 0.058 ms to a round. A layer without its feed-forward half saves 2.9985 ms, so leaving out thirteen of them brings the round from 194.798 ms to 155.82 ms, which is room for 25.0% more throughput if acceptance did not change. Removing eight whole layers gives 156.189 ms, about the same saving.
- **Takeaway:** These prices are the ceiling for the folder's removal policies: about a quarter more throughput at best, and only if the pruned target accepts as many drafted tokens as before. The patch is nearly free, so the cost of a repair is not the obstacle; answer quality and acceptance are.
- **Where:** `research/sphinx_quality_20261130`, `research/sphinx_quality_20261130/README.md` · CLAIMS.md A14

## Which target work matters

### Halving single attention or feed-forward outputs: which change the target's decision (2026-11-30, mixed)

- **Asked:** Which attention or feed-forward outputs of the target, when halved at the current token, change its final decision the most, and is any of them safe …
- **Did:** At 113 sampled positions (60 accepted tokens and 53 corrections) all earlier tokens and their cached states were held fixed. *Basis:* Llama-3.1-8B-Instruct target under the Sphinx mixed precision (NF4 weights, INT6 activations, floating-point key-value cache), run on an …. *Evidence:* measured.
- **Found:** Halving the last layer's feed-forward block changed the output most: mean KL divergence 0.090 nats, 0.138 on corrections against 0.048 on accepted tokens. The least sensitive component, a late attention block, scored 0.013 nats and still flipped the top token at 6 of the sampled positions. The eight strongest components carry only 19.7% of the summed effect.
- **Takeaway:** No single block is safe to weaken: each of the 64 halvings flips the top token at some sampled positions, sensitivity is spread over the whole depth, and it is higher on the tokens the drafter gets wrong for almost every block.
- **Reopen if:** Useful again only as a guide to which late attention blocks to approximate, and then the test must be answer quality and accepted tokens, not single-token sensitivity.
- **Where:** `research/layer_contribution_20261130/README.md`, `research/layer_contribution_20261130/summary.json` · CLAIMS.md A15

### Using two to eight early target layers to choose extra tree rows (2026-11-30, negative)

- **Asked:** Can the first few target layers, run on the first 24 tree rows, give enough signal to pick better extra rows and raise tokens per second?
- **Did:** The ordinary 24-row draft tree was kept (a row is one candidate token checked by the target in a round). *Basis:* Llama-3.1-8B-Instruct target and DFlash drafter with DDTree trees, under the Sphinx mixed precision (NF4 weights, INT6 activations), run on …. *Evidence:* projection.
- **Found:** No policy that spends target layers on choosing rows beat the ordinary tree. The best one chosen on validation (two target layers, eight extra rows) projects to 22.03 tokens per second against 23.55 for the ordinary tree; the bar set for a useful gain was 28.26.
- **Takeaway:** Spending target layers to rank extra rows loses twice: the shallow heads rank rows worse than the drafter's own scores (more rounds at the same width), and the extra layers add time on top. Do not retry shallow target readouts for row selection without a far stronger readout.
- **Reopen if:** Retry only with a much stronger shallow readout (for example a target trained for early exit, as LayerSkip does, or a head trained on far more data), or if the policy …
- **Where:** `research/layer_contribution_20261130/README.md`, `research/layer_contribution_20261130/summary.json` · CLAIMS.md A15

### Rescaling the target feature blocks that the frozen DFlash drafter reads (2026-11-30, negative)

- **Asked:** Which of the five target feature blocks that the DFlash drafter reads matter to its proposals, and does making one weaker or stronger help?
- **Did:** The drafter reads the target's hidden states at five depths (2, 9, 16, 23 and 30), which the previous verification pass already computed. *Basis:* Llama-3.1-8B-Instruct target and frozen DFlash drafter with DDTree trees, under the Sphinx mixed precision (NF4 weights, INT6 activations) …. *Evidence:* oracle replay.
- **Found:** No rescaling helped reliably. With the tuned tree, validation kept the ordinary features, which need 138 rounds on the test prompts. Halving the depth 16 block or enlarging the depth 30 block was worst, at 143 rounds. With the full-array tree, validation chose halving the depth 9 block, which only tied the original's 132 rounds.
- **Takeaway:** The frozen drafter is already matched to the scale of its inputs, so rescaling feature blocks is not a lever. Most changes cost a few rounds, and the best ones saved one or two rounds out of about 130, which is too small to matter.
- **Reopen if:** Nothing is left for a frozen drafter; reopen only if the drafter itself is retrained.
- **Where:** `research/layer_contribution_20261130/README.md`, `research/layer_contribution_20261130/summary.json` · CLAIMS.md A15

### Ideal row compaction: verify only the rows on the committed path (2026-11-30, negative)

- **Asked:** How much time would Sphinx save if a scheduler knew the committed path in advance and narrowed the verification tree to just those rows?
- **Did:** The ordinary tuned tree (24 rows) and the full-array tree (64 rows) were replayed on the five test prompts, counting per round the rows that end up on the committed path. *Basis:* Saved DFlash + DDTree draft candidates for Llama-3.1-8B-Instruct at the Sphinx mixed precision (NF4 weights, INT6 activations), replayed …. *Evidence:* hypothetical.
- **Found:** Only 7.5% of the rows in the full-array tree lie on the path that is finally committed. Narrowing to that path from the first layer, with perfect foresight and no selection cost, gives 26.67 tokens per second, +13.3% over the tuned tree's 23.55; waiting four full-width layers first gives 25.79. Applied to the tuned tree itself the same ideal gives 25.53.
- **Takeaway:** Wasted rows are not where the time goes. A round streams every layer's weights however few rows it carries (a 2-row round costs 177.57 ms, a 24-row round 194.80 ms), so even free and perfect row removal stays under the +20% bar.
- **Reopen if:** Reopen if a selector can find the committed path within the first few layers at almost no cost, or for a hardware variant where a row costs far more than here.
- **Where:** `research/layer_contribution_20261130/README.md`, `research/layer_contribution_20261130/summary.json` · CLAIMS.md A15

### Ideal whole-round early exit using the target's ordinary output head (2026-11-30, negative)

- **Asked:** How many target layers could a verification round skip if a perfect oracle stopped it at the first layer where the ordinary output head already gives …
- **Did:** For every round of the same two replays (24-row and 64-row trees), the earliest single layer was found at which the plain readout already gives the right token for every accepted … *Basis:* Per-layer readouts of the quantized Llama-3.1-8B-Instruct target (Sphinx mixed precision: NF4 weights, INT6 activations) measured on an …. *Evidence:* hypothetical.
- **Found:** Even a perfect oracle needs 30.18 of the target's 32 layers per round on average with the tuned tree, because the slowest-settling token in a round sets the exit layer. That gives 24.66 tokens per second, +4.7% over the ordinary 23.55. With the full-array tree the oracle reaches 21.79, still below the ordinary tuned tree.
- **Takeaway:** Whole-round early exit with the ordinary output head is worth under 5% even with a perfect oracle, because one late-settling token holds the whole round back. Drop it unless the target is trained for early exit.
- **Reopen if:** Reopen only with a target trained for early exit, or a learned readout that settles earlier, together with a real way to refill the skipped layers' cache.
- **Where:** `research/layer_contribution_20261130/README.md`, `research/layer_contribution_20261130/summary.json` · CLAIMS.md A15

### Cost table for the layer study and a matched 24-row recompile (2026-11-30, infrastructure)

- **Asked:** Can target costs compiled with two different residual-length settings be mixed in the one cost table this study prices with?
- **Did:** The 24-row target pass was compiled once more with the compiler's residual length set to 256 (flag --residual_length, the size in token slots of a key-value cache chunk), which is … *Basis:* Compiler cost estimate only: no model ran and no prompts are involved. Calibrated Voyager compiler commit db08440, Llama-3.1-8B-Instruct …. *Evidence:* projection.
- **Found:** Compiled again at residual length 256, the 24-row target pass costs 163.31619 ms, the same as the earlier compile at residual length 128; no other reported field differs. With the 31.482 ms drafter pass this gives the 194.80 ms round used for the ordinary tree.
- **Takeaway:** The two sets of compiles agree at 24 rows, so mixing them in one cost table is reasonable; the match was checked at that one width only. No script writes cost.json, so rebuild it from the compile summaries listed in the notes before reusing it.
- **Where:** `research/layer_contribution_20261130/cost.json`, `research/layer_contribution_20261130/cost24_r256.json` · CLAIMS.md A15

## Knobs, tree shape and the project narrative

### Which speculative-decoding knob matters most on Sphinx (2026-11-28, positive)

- **Asked:** Among EAGLE-3 depth, width and tree size, DFlash + DDTree tree size and block length, and chain draft length, which knob changes speedup the most and …
- **Did:** Moved one knob at a time from a baseline, took tokens per round from replays already on disk and priced every point with compiled costs. *Basis:* Llama-3.1-8B-Instruct. Main basis: NF4/INT6 target and drafter at 64 GB/s. *Evidence:* projection.
- **Found:** Depth (drafter passes in sequence) and chain draft length are the only knobs with a two-sided optimum: each EAGLE-3 level costs 6.47 ms and the best depth is 5. Tree size (rows verified) has a flat plateau and then a cliff: a row costs 0.33 ms up to 64 rows and 2.24 ms beyond.
- **Takeaway:** Tuning is not where the gain is: set depth to 5, keep the tree at or under the array's 64 rows, and leave width and block length alone. Larger gains have to come from the method or the hardware basis.
- **Caveat:** Small and different prompt sets per method (12 or 6 questions for EAGLE-3, 80 for DFlash + DDTree, 5 for chain decoding), so compare the shape of each curve, not …
- **Where:** `research/sd_sensitivity_20261128`, `research/sd_sensitivity_20261128/README.md` · CLAIMS.md A6

### Tree size sensitivity: flat plateau, then a cliff past the array (2026-11-28, positive)

- **Asked:** How many tree rows should the target verify per round, and what does a wrong choice cost?
- **Did:** Re-scored EAGLE-3 trees of 2 to 128 rows from the saved candidate pools of seven depth-5 replays, took DFlash + DDTree trees of 4 to 128 rows from the 80-prompt policy search, and … *Basis:* Llama-3.1-8B-Instruct, NF4/INT6 at 64 GB/s, Voyager compiler db08440. EAGLE-3: depth 5, width 10, 12 MT-Bench questions. DFlash + DDTree …. *Evidence:* projection.
- **Found:** Both tree methods are nearly flat across the upper half of the array: EAGLE-3 peaks at 1.92x and DFlash + DDTree at 2.03x. Past the array's row count the speedup collapses: EAGLE-3 falls to 1.44x at 96 rows and DFlash + DDTree to 1.71x at 80 rows.
- **Takeaway:** Once the tree fills about half the array, more rows buy almost nothing, and rows beyond the array lose a lot, so tree size is not a lever by itself. To make spare rows pay, the tokens gained per row must rise; the price per row inside the array is already low.
- **Caveat:** EAGLE-3 sizes are re-scored from saved pools on 12 questions, and settings inside the plateau are statistically indistinguishable.
- **Where:** `research/sd_sensitivity_20261128/curves.csv`, `research/sd_sensitivity_20261128/summary.csv` · CLAIMS.md A6

### Depth and chain draft length: gain and cost of each extra pass (2026-11-28, positive)

- **Asked:** For knobs that add one sequential drafter pass per unit, where does one more unit stop paying for itself?
- **Did:** Split every step along the EAGLE-3 depth curve and the chain draft-length curve into the tokens gained and the round time added per unit (marginal.csv). *Basis:* Llama-3.1-8B-Instruct, NF4/INT6 at 64 GB/s, Voyager compiler db08440. EAGLE-3 at 32 rows and width 10 on 12 MT-Bench questions (1,820 …. *Evidence:* projection.
- **Found:** EAGLE-3 depth 5 is the optimum. The last step up to it still pays, with +7.2% tokens per level for +3.8% round time per level; the next step does not, with +1.5% tokens for +3.6% time. Chain decoding with a separate drafter model has the same shape and peaks at 1.35x.
- **Takeaway:** Sequential drafter passes are the expensive resource: any knob that adds one pass per unit has a sharp optimum, and a drafter that proposes a whole block in one pass avoids this trade. Stop at depth 5 unless a level becomes much cheaper or much more often useful.
- **Caveat:** Depth was measured only at 1, 2, 3, 5, 7 and 9, so the true optimum could be 4 or 6; depths 1 and 2 are re-scored and may read 1 to 3% low.
- **Where:** `research/sd_sensitivity_20261128/marginal.csv`, `research/sd_sensitivity_20261128/curves.csv` · CLAIMS.md A6

### EAGLE-3 width and DFlash block length are nearly free (2026-11-28, positive)

- **Asked:** Do EAGLE-3 width and DFlash block length need tuning?
- **Did:** Re-scored EAGLE-3 widths 1 to 10 from the saved width-10 candidate pools and took DFlash block lengths 5 to 17 from the 80-prompt policy search, each priced with compiled drafter … *Basis:* Llama-3.1-8B-Instruct, NF4/INT6 costs at 64 GB/s, Voyager compiler db08440. Width: EAGLE-3 at 32 rows and depth 5 on 12 MT-Bench questions. …. *Evidence:* mixed.
- **Found:** EAGLE-3 width 4 already keeps 0.98 of the speedup at the widest setting drafted, so width is nearly free. DFlash block length peaks at 10 tokens (2.13x) and only a short block of 5 tokens hurts (1.81x).
- **Takeaway:** Do not spend experiments on width or block length: any setting that is not very low is within noise of the best, so the only mistake is setting them too low.
- **Caveat:** The block sweep prices BF16 acceptance on NF4 costs, so its speedups read higher than the tree-size curve.
- **Where:** `research/sd_sensitivity_20261128/curves.csv`, `research/sd_sensitivity_20261128/summary.csv` · CLAIMS.md A6

### How the best knob settings move with bandwidth and precision (2026-11-28, positive)

- **Asked:** Do the best settings move when memory bandwidth or precision changes?
- **Did:** Repeated the one-knob-at-a-time pricing on four bases (NF4 and BF16, each at two bandwidths) and priced every exact EAGLE-3 replay on every basis to look for interactions … *Basis:* Llama-3.1-8B-Instruct. Four bases: NF4/INT6 and BF16, each at 64 GB/s (the higher bandwidth) and 32 GB/s. *Evidence:* projection.
- **Found:** Best depth stays at 5 on all four bases. Tree size moves at NF4: when bandwidth halves, a row costs 0.88 ms instead of 0.33 ms and the best tree shrinks, to 32 rows for EAGLE-3 and 20 rows for DFlash + DDTree.
- **Takeaway:** Across the two bandwidths and two precisions tested, tree size is the setting to re-tune: at NF4, slower memory makes every row dearer and the best tree smaller, while at BF16 the best tree barely moves.
- **Caveat:** Read from the same small replays as the main study. Target costs at tree sizes that were never compiled are interpolated, for example 40 and 48 rows at 32 GB/s.
- **Where:** `research/sd_sensitivity_20261128/summary.csv`, `research/sd_sensitivity_20261128/marginal.csv` · CLAIMS.md A6

### Re-scoring saved EAGLE-3 candidate pools offline, checked against exact replays (2026-11-28, infrastructure)

- **Asked:** Can a saved EAGLE-3 replay be re-scored at another tree size, depth or width without loading a model, and how accurate is that?
- **Did:** Wrote pool_replay.py, which rebuilds from each round's saved candidate pool the tree that another setting would have kept, and compared its tokens per round with every exact … *Basis:* EAGLE-3 with Llama-3.1-8B-Instruct. NF4 basis: NF4/INT6 target features with an INT6 drafter, 12 MT-Bench questions. BF16 basis: 6 …. *Evidence:* oracle replay.
- **Found:** Tree size re-scores match exact replays with a mean absolute error of 0.6% on the NF4 basis and 0.8% on the BF16 basis. Narrower width is within 1% and 2% at the same depth and a nearby size.
- **Takeaway:** Use pool_replay.py to answer any question about tree size or narrower width from the saved replays in seconds, without loading a model; current work on row selection already builds on it. Do not use it for depth, and run an exact replay when a difference of about 1% matters.
- **Where:** `run_logs/eagle3_sensitivity_20261128`, `research/sd_sensitivity_20261128/pool_replay.py` · CLAIMS.md A6

### EAGLE-3 depth sweep: does drafting deeper than five levels pay? (2026-11-19, negative)

- **Asked:** Does drafting deeper than depth 5 raise EAGLE-3 throughput on calibrated Sphinx costs, at tree sizes of 32, 48 and 64 rows?
- **Did:** Replayed the EAGLE-3 drafter on the laptop CPU at depths 3, 5, 7 and 9 (drafter passes in sequence per round) and at 32, 48 and 64 rows, on two saved traces: 24 free-running … *Basis:* Llama-3.1-8B-Instruct with the official EAGLE-3 drafter, greedy acceptance. Basis A (the Sphinx quantized basis): NF4/INT6 target features …. *Evidence:* projection.
- **Found:** Depth 5 is best or tied at every tree size, on both bases and both bandwidths. At the smallest tree on the quantized basis and the higher bandwidth it gives 1.91x, against 1.84x at depth 7 and 1.73x at depth 9, even though tokens per round keep rising with depth.
- **Takeaway:** Drafting deeper than five levels does not pay on this hardware: later levels add few tokens and each costs a full sequential drafter pass. Extra depth only breaks even, and never clearly wins, once the tree is at the 64-row limit; depth 3 is worse too, so 5 is the best of the four depths tried.
- **Reopen if:** A drafter whose extra levels cost much less than a full pass, or a way to raise acceptance at deep positions.
- **Where:** `research/eagle3_depth_sweep_20261119`, `research/eagle3_depth_sweep_20261119/table.csv`

### Project outline for a 40-minute talk: story, dead ends, next steps (2026-11-17, infrastructure)

- **Asked:** What is the story of the project so far, which ideas failed, and what should be done next?
- **Did:** Wrote a 24-slide outline with speaker notes from saved results only: one compatible method comparison, the hardware explanation, a list of negative results, the open validity … *Basis:* Llama-3.1-8B-Instruct. Main basis: BF16 and NF4/INT6 (the Sphinx quantized preset) at 64 GB/s, Voyager compiler db08440, 16 shared MT-Bench …. *Evidence:* mixed.
- **Found:** Headline at the time: quantization plus speculation gives 6.96x over plain BF16 decoding on the main basis.
- **Takeaway:** Read it for the narrative, the list of dead ends and the validation gaps before proposing a new experiment. Its framing is dated: it leads with the 64 GB/s basis, and later studies re-measured some of its points on other prompt sets.
- **Where:** `research/outline_20261116`, `research/outline_20261116/OUTLINE.md` · CLAIMS.md B3, B6

### Figure catalog and gallery for the talk, plus a cost-per-token summary (2026-11-17, infrastructure)

- **Asked:** Where are the project's figures, which ones are still current, and what does each method cost per output token next to plain BF16 decoding?
- **Did:** Built a catalog and a searchable gallery of the research and report charts found in the repo when it ran, each labeled core, backup, historical or caution, and packaged the talk … *Basis:* The catalog spans every era. Cost summary: Llama-3.1-8B-Instruct. *Evidence:* mixed.
- **Found:** The catalog lists 114 charts, 9 of them new for the talk, and 262 compiler schedule drawings; all 489 local links were checked and none was missing. In the cost summary the cheapest lossless Sphinx row, NF4 DFlash + DDTree, costs 0.144 of plain BF16 time per output token, and the cheapest GPU row, NVFP4 DFlash, costs 0.222 of the GPU's plain BF16 time.
- **Takeaway:** Open FIGURE_CATALOG.md before reusing an old figure: it says whether the figure is current, historical or needs a caution. It is a snapshot of 2026-11-17 and does not list summary figures G to K or the two cost-summary charts, which were made after it was built.
- **Where:** `research/outline_20261116/FIGURE_CATALOG.md`, `research/outline_20261116/figure_catalog.json`

### Chain speculative decoding with a 1B drafter, re-priced on calibrated costs (2026-11-17, mixed)

- **Asked:** How fast is ordinary chain speculative decoding with a separate 1B drafter model on the calibrated cost model, at its best draft length?
- **Did:** Took tokens per step and drafter calls per step for draft lengths 3 to 16 from the September 4 run, and priced each as one target pass over the drafted tokens plus the measured … *Basis:* Llama-3.1-8B-Instruct target with a Llama-3.2-1B-Instruct drafter. Acceptance: unquantized 16-bit models, 5 writing questions x 2 turns x …. *Evidence:* mixed.
- **Found:** At its best draft length chain decoding reaches 2.02x at BF16 and 1.35x at NF4 on the higher bandwidth, and 1.87x at NF4 on the lower one. Each extra drafted token adds 15.8 ms to an NF4 round on the higher bandwidth, so a draft of 16 tokens gives only 1.01x.
- **Takeaway:** Chain decoding with a separate small drafter model prices lowest of the methods compared, because every drafted token costs another sequential drafter pass, which weighs most when the 4-bit plain step is cheap.
- **Reopen if:** Acceptance measured with the quantized target and drafter on the shared prompt set, or a drafter that costs far less per pass.
- **Where:** `research/outline_20261116/make_figures.py`, `research/outline_20261116/figure_numbers.csv` · CLAIMS.md A3

### Why the BF16 speculative multiplier does not carry over to NF4 (2026-11-17, positive)

- **Asked:** Do the quantization speedup and the speculation speedup multiply, and if the product falls short, which term of the speedup equation changed?
- **Did:** Compared the modeled product (NF4 plain over BF16 plain, times NF4 speculation over NF4 plain) with the product a reused BF16 speculative multiplier would predict. *Basis:* Llama-3.1-8B-Instruct; DFlash + DDTree, block 13; BF16 against NF4/INT6 at 64 GB/s; Voyager compiler db08440. *Evidence:* projection.
- **Found:** NF4 DFlash + DDTree is 2.06x over NF4 plain decoding and 6.96x over BF16 plain decoding, not the 12.98x that reusing the BF16 speculative multiplier would predict. At a fixed tree size, tokens per round barely move (ratio 0.973); the plain step falls to 0.297 of its BF16 time while the round only gets 1.889 times shorter.
- **Takeaway:** The two speedups do multiply when each is measured against its own baseline; what cannot be done is reuse a speculative multiplier measured at another precision.
- **Caveat:** Holds for 64 GB/s, where memory supplies NF4 weights faster than the array takes them; the same figure data show most of the loss disappears at 32 GB/s.
- **Where:** `research/outline_20261116/presentation_figure_numbers.csv`, `research/outline_20261116/figure_numbers.csv` · CLAIMS.md A4

### How much speculative speedup survives 4-bit: Sphinx bases against a GPU (2026-11-17, positive)

- **Asked:** How much of the BF16 speculative speedup survives a 4-bit target, on each Sphinx basis and on a GPU?
- **Did:** Set the BF16 and 4-bit speculative speedups side by side for DFlash and EAGLE-3 on three Sphinx bases (64 GB/s, 64 GB/s with a hypothetical doubled weight feed, 32 GB/s) and on … *Basis:* Llama-3.1-8B-Instruct. Sphinx: NF4/INT6 trees against BF16 trees at 64 GB/s (higher bandwidth) and 32 GB/s (lower), Voyager compiler …. *Evidence:* mixed.
- **Found:** On Sphinx at the higher bandwidth DFlash + DDTree falls from 3.85x at BF16 to 2.06x at NF4, but at the lower bandwidth only from 3.90x to 3.36x. On the GPU the DFlash chain falls from 2.59x at BF16 to 2.08x with an NVFP4 target.
- **Takeaway:** The loss of speculative speedup at 4-bit belongs to one operating point, not to quantization itself: about half survives on Sphinx when memory outruns the array, but more than four fifths at the lower bandwidth and roughly three quarters to four fifths on the GPU.
- **Caveat:** The GPU rows are chains with BF16 drafters and different checkpoints on five questions, so the cross-platform comparison is qualitative.
- **Where:** `research/outline_20261116/figure_numbers.csv`, `research/outline_20261116/figD_retention_gpu_vs_sphinx.png` · CLAIMS.md A4, A8

### Where the one-to-two-row verification jump appears: 64 weights per cycle (2026-11-17, positive)

- **Asked:** At which precision and bandwidth points does a two-row target pass cost much more than a one-row pass?
- **Did:** Tabulated the compiled one-row and two-row target pass times for eleven precision and bandwidth points and one hypothetical doubled-feed case, next to the nominal number of … *Basis:* Llama-3.1-8B-Instruct target pass, Voyager compiler db08440, compiles from research/fig2_sphinx_calibrated_20261103. Eleven points: BF16 …. *Evidence:* projection.
- **Found:** A two-row target pass costs far more than a one-row pass only where memory supplies more than 64 weights per cycle; at or below that rate the two cost about the same. The clearest case is NF4 at the higher bandwidth: 77.61 ms for one row and 132.12 ms for two, a ratio of 1.70.
- **Takeaway:** Use 64 weights per cycle as the rule of thumb for this array: compression or bandwidth beyond it speeds up plain one-row decoding but hardly speeds up multi-row verification, which is why the speculative multiplier drops there.
- **Caveat:** The rule depends on how fast the one-row path (the matrix-vector unit) can take in NF4 weights: the compiler allows a faster rate than the hardware description appears …
- **Where:** `research/outline_20261116/figure_numbers.csv`, `research/outline_20261116/presentation_figure_numbers.csv` · CLAIMS.md A2

### How an uncertain one-row baseline shifts the split between the two speedups (2026-11-17, mixed)

- **Asked:** If the real one-row NF4 step is slower than the compiler assumes, how do the quantization and speculation speedups change?
- **Did:** Varied the assumed NF4 plain step from the modeled value upward while holding the DFlash round time, its tokens per round and the BF16 baseline fixed. Arithmetic only. *Basis:* Llama-3.1-8B-Instruct, NF4/INT6, 64 GB/s, Voyager compiler db08440, 16 MT-Bench first turns, replay acceptance. *Evidence:* hypothetical.
- **Found:** As the assumed NF4 plain step rises from 77.61 ms to 140 ms, the speculative speedup over NF4 plain rises from 2.06x to 3.72x and the quantization speedup falls by the same factor. The total over plain BF16 stays at 6.96x, but only by construction.
- **Takeaway:** Every speedup quoted against plain NF4 decoding inherits the uncertainty in the one-row weight feed, so lead with the total over plain BF16 or state the assumed baseline. The fixed total is not proof that performance survives a hardware correction: other kernels would have to be repriced too.
- **Reopen if:** When a hardware owner confirms the sustained NF4 weight feed of the one-row path (the matrix-vector unit).
- **Where:** `research/outline_20261116/presentation_figure_numbers.csv`, `research/outline_20261116/figures_20261117/07_mvu_sensitivity.png`

### Relative speedup against absolute throughput across precision and bandwidth (2026-11-17, positive)

- **Asked:** Does a larger speculative multiplier mean a faster system?
- **Did:** Put the best DFlash + DDTree configuration on each basis side by side, showing both its speedup over plain decoding at the same precision and its modeled tokens per second. *Basis:* Llama-3.1-8B-Instruct; DFlash + DDTree, block 13, best tested tree per basis; Voyager compiler db08440; 16 MT-Bench first turns. *Evidence:* mixed.
- **Found:** Halving the bandwidth raises the NF4 multiplier from 2.06x to 3.36x but lowers throughput from 26.60 to 22.71 tokens per second. INT8 on the higher bandwidth is a near-tie at 25.55 tokens per second, with acceptance borrowed from BF16; a doubled weight feed would reach 38.69 tokens per second but is hypothetical.
- **Takeaway:** Never compare multipliers across bases: each is relative to its own plain decoding, and slower memory makes plain decoding slower. Quote tokens per second, or the total over one fixed baseline, when comparing systems.
- **Caveat:** INT8 acceptance and quality were never measured; if they hold up, INT8 could match NF4 in absolute speed.
- **Where:** `research/outline_20261116/presentation_figure_numbers.csv`, `research/outline_20261116/figures_20261117/03_absolute_vs_relative.png`
