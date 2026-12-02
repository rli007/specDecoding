# Research log, part 1: current and promising

What today's work stands on, and the leads still open. Read it in full before working on a thread; the index of all parts is [LOG.md](LOG.md). Entries are short on purpose: the README named under Where has the detail. A number tied to a file cell is listed in `LOG_checks.txt` and tested by `python3 lab/check.py`; any other number comes from that README, so open it before quoting.

## The story so far (2026-12-01)

Seven sentences a new session needs. Each is argued in CLAIMS.md and in the entries below.

1. **The hardware has a balance point.** The array loads 64 weights per cycle. When memory delivers no more than
   that (4-bit NF4 weights at 32 GB/s), verifying a whole tree costs about one plain decode step: 1.10 times.
2. **On the balanced system quantization and speculation stack.** The best decoder, DFlash + DDTree with 24
   rows, reaches 3.36x over plain decoding (22.71 tokens/s), and 11.80x over full-precision plain decoding,
   which is 86% of the ideal product. Above balance (64 GB/s) the same decoder reads 2.06x.
3. **The usual knobs are tuned out.** Tree shape, width, depth and block length move the result by a few
   percent. An extra row costs 0.849 ms, of which the attention softmax is 47.7%.
4. **The draft often contains the right token on a discarded path.** A perfect choice of rows would commit 6.28 tokens
   per round against 4.71 today. Our small scorer recovered +2.7% to +3.8%. Published trees that condition
   on the path report 11.0% to 20.44% over the plain tree on GPUs, unquantized. Not reproduced here.
5. **Cheaper verification has not worked yet.** Removing layers or feed-forward blocks from the target lost
   the text, with or without a repair. Deferring the late layers across rounds is published (ECHO, 12% from
   the deferral itself) and needs a model trained for early exit.
6. **Relaxed acceptance buys tokens and costs quality.** Typical acceptance commits more tokens at every
   tree size, changes a share of the output, and hurts coding answers. Published rules also lengthen answers.
7. **Four things are not solid**: live quantized tree decoding does not reproduce the sequential output; the
   one-row feed rate of the vector unit is unconfirmed; every prompt in use has been tuned on somewhere;
   controller and cache work is not in the cost model.

The [hardware literature review](../CLAIMS.md#what-a-second-row-role-buys-on-sphinx-2026-12-01) covers three published uses of spare rows: forecasting, checking provisional tokens, and repairing KV. The [next-draft budget](cards/H10_cheaper_drafting.md) asks what each use actually displaces on Sphinx. Active work is in the [queue](QUEUE.md).

<!-- checks
sv: _ = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 32 GB/s", method=DFlash + DDTree, chosen=True -> verify_ms
sp: _ = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 32 GB/s", method=DFlash + DDTree, chosen=True -> plain_ms
ss: 3.36x = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 32 GB/s", method=DFlash + DDTree, chosen=True -> speedup
1.10 = calc :: sv / sp
22.71 = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 32 GB/s", method=DFlash + DDTree, chosen=True -> tok_s
sb: _ = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="BF16, 32 GB/s", method=DFlash + DDTree, chosen=True -> plain_ms
sq: _ = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="BF16, 32 GB/s", method=DFlash + DDTree, chosen=True -> speedup
11.80x = calc :: sb / sp * ss
86% = calc :: 100 * ss / sq
2.06x = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 64 GB/s", method=DFlash + DDTree, chosen=True -> speedup
0.849 = research/row_price_20261130/row_price.csv :: where basis="NF4, 32 GB/s", quantity=full model -> value
47.7% = research/row_price_20261130/row_price.csv :: where basis="NF4, 32 GB/s", quantity=attention softmax -> share_of_layer_pct
6.28 = research/make_rows_pay_20261130/dflash_bound.csv :: where precision=nf4, split=all80, selection=perfect_top10 -> tokens_per_round
4.71 = research/make_rows_pay_20261130/dflash_bound.csv :: where precision=nf4, split=all80, selection=ddtree_64 -> tokens_per_round
+2.7% = research/make_rows_pay_20261130/rerank_results.csv :: where basis=nf4, variant=prev1, rows=24 -> gain_pct
+3.8% = research/make_rows_pay_20261130/rerank_results.csv :: where basis=nf4, variant=prev1, rows=64 -> gain_pct
11.0% = lab/papers/dforktree.md :: "+11.0% over DDTree"
20.44% = lab/papers/dominotree.md :: "+20.44% vs DDTree"
12% = lab/papers/echo.md :: "12% lower execution time"
-->

## The hardware cost model

### Live greedy tree verification against one-token-at-a-time decoding (2026-11-10, negative)

- **Asked:** Does EAGLE-3 with live greedy tree verification produce exactly the tokens that plain one-token-at-a-time decoding of the same model produces?
- **Did:** In every live greedy run made for the typical-acceptance work, tools/eagle3_search.py also decoded each question one token at a time with the same model and compared the two answers token for token. The two notes report the counts. *Basis:* Llama-3.1-8B-Instruct with the official EAGLE-3 drafter, live tree verification on a Modal A100 GPU. BF16: the 16 checkpoint questions. *Evidence:* measured.
- **Found:** On BF16, live greedy answers matched plain decoding token for token in only 5 of 16 cases at tree depth five, and in 3 to 9 of 32 held-out cases depending on the tree shape. With the NF4/INT6 target no answer matched. Tokens per round on BF16 still agreed with the oracle replay within 1%.
- **Takeaway:** Live tree verification in this code is not exact, even without quantization. A live greedy number is lossless only up to near-ties on BF16, and is not lossless on the quantized target. Oracle replay remains a fair measure of tokens per round, but a lossless NF4 claim first needs a tree verifier that reproduces the sequential output.
- **Reopen if:** Reopen when a tree verifier exists that reproduces the sequential output token for token; then rerun this comparison.
- **Where:** `research/fig2_sphinx_calibrated_20261103/acceptance_runs/typical_probe_20261110.md`, `research/fig2_sphinx_calibrated_20261103/acceptance_runs/typical_arrangements_20261110.md`, `research/fig2_sphinx_calibrated_20261103/acceptance_runs/typical_probe.py` · CLAIMS.md B2

### Target pass cost versus rows verified, on the calibrated compiler (2026-11-03, positive)

- **Asked:** Does the jump in NF4 cost between a one-row pass and a two-row pass survive the compiler's hardware calibration fixes, or was it a pricing artifact of the September snapshot?
- **Did:** Compiled one decoder layer of the target for 1 to 60 rows at five precisions on upstream Voyager db08440 and scaled it to 32 layers (50 compiles, all complete). *Basis:* Llama-3.1-8B-Instruct layer shapes with seeded random weights (cost only, no prompts); BF16, NF4/INT6 (4-bit NF4 weights with 6-bit activations, the Sphinx mix), INT8, W4A16 and NVFP4. *Evidence:* projection.
- **Found:** For NF4 a one-row pass costs 77.61 ms and a two-row pass costs 132.12 ms, a ratio of 1.70. BF16 and INT8 show no such jump (the BF16 ratio is 0.97). On the six points shared with the September runs, the calibrated compiler gives 0.98 to 1.00 times the September cost.
- **Takeaway:** At 64 GB/s the jump in NF4 cost between one row and two rows is real in the calibrated cost model, not an artifact of the September snapshot. One row runs on the matrix-vector unit at the memory rate; two or more rows run on the array, which loads 64 weights per cycle. Formats with 4-bit weights (NF4, W4A16, NVFP4) show the jump; BF16 and INT8 do not at this bandwidth.
- **Caveat:** Every NF4 ratio to a one-row pass depends on how the one-row weight feed is priced, which is unconfirmed (see the feed-rate entry).
- **Where:** `research/fig2_sphinx_calibrated_20261103/README.md`, `research/fig2_sphinx_calibrated_20261103/summary.md`, `research/fig2_sphinx_calibrated_20261103/fig2_panel_b.csv` · CLAIMS.md A1

### Memory bandwidth sweep of the one-row to two-row cost jump (2026-11-03, positive)

- **Asked:** Does the two-row cost jump appear because memory delivers weights faster than the array can load them?
- **Did:** Recompiled the BF16 and NF4 target at 1, 2, 8, 24 and 60 rows with memory bandwidth 32, 128 and 256 GB/s (30 compiles) and compared them with the 64 GB/s line. *Basis:* Llama-3.1-8B-Instruct layer shapes with seeded random weights (cost only, no prompts); BF16 and NF4/INT6; 32, 64, 128 and 256 GB/s; Voyager compiler db08440; Sphinx 64x64 array. *Evidence:* projection.
- **Found:** For NF4 a two-row pass costs 0.99 times a one-row pass at 32 GB/s but 1.70 times at 64 GB/s. BF16 stays flat until 256 GB/s, where the same jump appears (1.80 times).
- **Takeaway:** The jump appears once memory can deliver more than the array can load: for NF4 somewhere between 32 and 64 GB/s, for BF16 between 128 and 256 GB/s. Above that point extra bandwidth only makes the one-row pass cheaper (for NF4 even that gain is nearly gone by 128 GB/s); the multi-row pass sits on a floor set by the array.
- **Caveat:** Only two precisions and five tree sizes per bandwidth; INT8 was not swept. The one-row side of every ratio uses the compiler's unconfirmed feed pricing.
- **Where:** `research/fig2_sphinx_calibrated_20261103/bandwidth.csv`, `research/fig2_sphinx_calibrated_20261103/bandwidth.png`, `research/fig2_sphinx_calibrated_20261103/summary.md`

### Is one-row decoding priced at the right weight feed rate? (2026-11-03, mixed)

- **Asked:** Does the matrix-vector unit, which runs plain one-row decoding, really take weights at the memory rate as the compiler assumes, or only as fast as the array?
- **Did:** Read the hardware generator source (one 256-bit weight channel for the matrix-vector unit, two beats per 128-lane NF4 pack) and compared it with what the compiler charged in the one-row NF4 compile. *Basis:* NF4/INT6 one-row decode of Llama-3.1-8B-Instruct shapes; 64 GB/s; Voyager compiler db08440; hardware generator source at ~/Desktop/voyager (outside this repo); no prompts. *Evidence:* mixed.
- **Found:** The generator source reads as 64 weights per cycle for the matrix-vector unit, the same as the array. The compiler instead lets it take weights at the memory rate: the one-row NF4 compile sustains 57 bytes per cycle with memory 97% busy. No compiler option exposes this rate, and the chip's real rate is unconfirmed.
- **Takeaway:** Every NF4 number quoted relative to plain NF4 decoding at 64 GB/s rests on this unconfirmed one-row price. If the real unit is limited like the array, the one-row cost would rise toward the multi-row cost and the jump would mostly be a pricing artifact (the README's stated kill condition). Totals against plain BF16 decoding do not depend on it.
- **Reopen if:** Reopen when the compiler author or a hardware simulation gives the sustained weight rate of the matrix-vector unit. Then recompile the one-row baselines and redo every ratio.
- **Where:** `research/fig2_sphinx_calibrated_20261103/README.md`, `research/fig2_sphinx_calibrated_20261103/runs/target_nf4_n1/summary.json`, `deliverables/dse_framing_20261027/diagnosis_2026-10-28.md` · CLAIMS.md B1

### Wider arrays for narrower numbers (iso-area) at 64 GB/s (2026-11-03, positive)

- **Asked:** If the silicon saved by narrower multipliers is spent on more array columns (an equal-area, or iso-area, comparison), does the NF4 verification penalty go away?
- **Did:** Recompiled the quantized targets on wider arrays (INT8 on 64x128, NF4 on 64x128 and 64x256, NVFP4 on 64x256, with the matrix-vector unit widened alike) at 1 to 160 rows, with and without a faster weight feed (56 compiles), and joined them … *Basis:* Llama-3.1-8B-Instruct with EAGLE-3; NF4/INT6, INT8 and NVFP4 on widened arrays, BF16 and W4A16 on the real 64x64 array; 64 GB/s. *Evidence:* hypothetical.
- **Found:** On a 64x128 array the cost of verifying 16 rows on NF4 falls from 1.76 times a one-row pass to 1.05 times. Peak speedup over plain BF16 decoding rises from 6.55x to 9.37x. Speeding up the weight feed as well adds nothing, and NVFP4 barely moves.
- **Takeaway:** The NF4 verification penalty at 64 GB/s comes from memory outrunning a 64-column array, not from 4-bit arithmetic itself: double the columns and verification is nearly free again. Treat this as a sensitivity for the hardware family, not a Sphinx result.
- **Caveat:** The area rule (twice the multipliers for each halving of the wider operand) is an assumption, not a synthesized design.
- **Where:** `research/fig2_sphinx_calibrated_20261103/acceptance_runs/README.md`, `research/fig2_sphinx_calibrated_20261103/out_isoarea/isoarea_summary.md`, `research/fig2_sphinx_calibrated_20261103/out_isoarea/isoarea_table.csv`

## Methods compared, and answer quality

### Judge scores for EAGLE-3 typical acceptance against plain greedy decoding (2026-11-17, mixed)

- **Asked:** Does the lossy typical-acceptance rule lower answer quality compared with plain greedy decoding?
- **Did:** tools/judge_typical_turn1.py staged the saved first-turn answers of live EAGLE-3 typical runs (two tree shapes: 64 rows and 32 rows, both depth 7) and of plain greedy decoding, cut to 256 tokens, and scored them from 1 to 10 with … *Basis:* Llama-3.1-8B-Instruct at BF16 with the EAGLE-3 drafter; typical acceptance at temperature 0.7, epsilon 0.09, alpha 0.3. *Evidence:* measured.
- **Found:** On a ten-point scale, the paired difference against plain greedy decoding is -0.17 for typical acceptance on the larger tree and +0.11 on the smaller one, with intervals of about half a point either side that include zero. The control with the lossless greedy rule moves +0.04 with the same spread, so no overall loss is detectable.
- **Takeaway:** Report typical acceptance as a lossy option with no overall quality loss detectable by this judge, not as free: the test cannot rule out a loss smaller than about 0.7 points.
- **Reopen if:** Rejudge with longer answers, a second judge pass or more questions.
- **Where:** `research/typical_quality_20261117`, `research/typical_quality_20261117/README.md`, `research/typical_quality_20261117/summary.json` · CLAIMS.md A9

### First judge scores for the NF4/INT6 quantized target against BF16 (2026-11-17, mixed)

- **Asked:** Does the 4-bit target (the setting the repo calls NF4/INT6) answer worse than the BF16 target, and does typical acceptance cost more quality on it?
- **Did:** In the same judge run, plain greedy answers of the NF4/INT6 target were paired with BF16 plain greedy on the questions that have NF4 runs, and the two NF4 typical-acceptance configurations were paired with NF4 plain greedy. *Basis:* Llama-3.1-8B-Instruct. The quantized target is the repo's `sphinx_mixed` setting, which the README calls NF4/INT6: weights and the inputs of linear layers use a 4-bit NF4 codebook stored in …. *Evidence:* measured.
- **Found:** On 16 questions the NF4/INT6 target's plain greedy answers score -0.31 against BF16 plain greedy, with an interval of -0.94 to +0.19 that includes zero. On the same target, typical acceptance scores -0.25 on the larger tree and -0.31 on the smaller one against NF4/INT6 plain greedy, again with intervals that include zero.
- **Takeaway:** The quantized target's answer quality is not established either way: this sample cannot separate a loss of a third of a point from no loss. Compare only paired differences on the same questions, and judge the NF4/INT6 target on many more questions before a paper rests on it.
- **Reopen if:** Rerun on more questions: only the 16 questions with ids ending in 7 and 8 have NF4/INT6 answers in this setup (system prompt, 256 tokens). The judge script is ready and the whole 288-call run cost about $1.30.
- **Where:** `research/typical_quality_20261117/README.md`, `research/typical_quality_20261117/summary.json`, `research/typical_quality_20261117/answers/llama31-nf4-plain.jsonl` · CLAIMS.md A9

### DFlash chain, DDTree and EAGLE-3 greedy priced on seven accelerator bases (2026-11-13, positive)

- **Asked:** On the same prompts and the same compiled costs, which lossless speculative decoding method is fastest on the accelerator model at each weight precision and memory bandwidth?
- **Did:** make_figures.py joined tokens accepted per verification step, taken from saved oracle replays (the drafter is replayed against the target's own greedy answer), with compiled cost per step for three methods: the DFlash chain (one drafted … *Basis:* Llama-3.1-8B-Instruct on the Sphinx accelerator model. Seven bases: BF16 (16-bit float) and INT8 weights at 64 GB/s (the higher memory bandwidth) and 32 GB/s (the lower), NF4 (4-bit) …. *Evidence:* projection.
- **Found:** DFlash + DDTree is the fastest lossless method on all seven bases. With NF4 weights at the lower memory bandwidth it reaches 3.36x over plain decoding (the target alone, one token per pass) with a 24-row tree, against 3.07x for EAGLE-3 greedy and 2.67x for the DFlash chain. The same method reads 2.06x with NF4 at the higher bandwidth and 3.85x with BF16 at the higher bandwidth.
- **Takeaway:** Use DFlash + DDTree as the lossless baseline to beat, but treat its lead over EAGLE-3 as small: 4 to 10 percent on 16 prompts, with no error bars. Always name the basis with a speedup, because the same decoder's multiplier almost doubles between bases, and quote speedups from sphinx_numbers.csv, the table that later studies read and that lab/price.py tests itself against.
- **Caveat:** Main caveat: this is a projection, not a working decoder.
- **Where:** `research/sphinx_vllm_methods_20261113`, `research/sphinx_vllm_methods_20261113/README.md`, `research/sphinx_vllm_methods_20261113/sphinx_numbers.csv` · CLAIMS.md A3, A4

### Cost of one speculative step split into target verification and drafting (2026-11-13, positive)

- **Asked:** For each method at its fastest shape, how much of one verification step is the target's pass over the tree and how much is drafting, on each basis?
- **Did:** make_figures.py priced one step as the target's pass over the tree rows plus the drafter's passes (DFlash: one pass through the drafter layers and the output head; EAGLE-3: one drafting pass per tree level, then a carry pass). *Basis:* Llama-3.1-8B-Instruct on the Sphinx accelerator model, Voyager compiler db08440 (November era), 64x64 array, 1024-token prefix. *Evidence:* projection.
- **Found:** With NF4 weights at the lower bandwidth, verifying the fastest DFlash tree costs 163.3 ms against 148.0 ms for one plain pass, and the rest of the 194.8 ms step, about a sixth, is the single DFlash drafter pass. At the higher bandwidth a plain pass takes 77.6 ms, but verifying the fastest tree takes 145.3 ms and even the smallest tree priced costs 132.8 ms.
- **Takeaway:** With NF4 at the lower bandwidth the chosen tree adds only about a tenth to a plain pass, so a speculative step is roughly one plain pass plus the drafter, and further gains must come from cheaper drafting, more tokens per step or cheaper rows.
- **Caveat:** Main caveat: these are compiler estimates.
- **Where:** `research/sphinx_vllm_methods_20261113/sphinx_numbers.csv`, `research/sphinx_vllm_methods_20261113/fig2_cost_per_step_by_part.png`, `research/sphinx_vllm_methods_20261113/make_figures.py` · CLAIMS.md A5

## DFlash and DDTree

### Best DFlash + DDTree tree size and speedup on each hardware basis (2026-11-13, positive)

- **Asked:** For each precision and memory bandwidth, which DFlash + DDTree configuration is fastest on Sphinx, and how big is its speedup over plain decoding?
- **Did:** Searched block size, tree rule and tree size (4 to 128 rows) on seven hardware bases, using saved drafter candidate lists and compiled costs. The table was finalised on 2026-11-13 with measured 4-bit acceptance on the 4-bit bases. *Basis:* Target Llama-3.1-8B-Instruct. *Evidence:* projection.
- **Found:** On the balanced basis the best choice is plain DDTree with a 20-row tree, giving 3.31x over plain decoding (22.4 tokens per second). On the above-balance basis the best tree is larger (40/48 rows, depending on the fold) and the speedup is only 2.04x, although absolute speed is higher at 26.3 tokens per second. With unquantized weights the best tree is larger again.
- **Takeaway:** The size of the win is set by how verify cost grows with rows on each hardware basis, not by tree software. On the balanced basis rows are cheap but not free, so a tree of about twenty rows is best; above balance the first extra row carries a large one-off cost that caps the multiplier, even though absolute speed is higher.
- **Caveat:** Main caveat: this is a projection from replay, not a working decoder. Controller, tree-building and cache-gather time are not costed.
- **Where:** `research/dflash_ddtree_opt_20261112`, `research/dflash_ddtree_opt_20261112/README.md`, `research/dflash_ddtree_opt_20261112/table.csv` · CLAIMS.md A3

### DFlash acceptance measured with the 4-bit Sphinx target and drafter (2026-11-13, positive)

- **Asked:** How much acceptance does DFlash + DDTree lose when target and drafter both run at Sphinx 4-bit precision instead of BF16?
- **Did:** On a Modal A100 GPU the fake-quantized target wrote its own greedy answers for the 80 prompts, and the fake-quantized drafter produced its top-32 candidates for blocks 10 and 13 (2,007 seconds). *Basis:* Target Llama-3.1-8B-Instruct and the frozen z-lab DFlash drafter, both fake-quantized to Sphinx NF4/INT6 (4-bit weights, 6-bit activations) with a floating-point attention cache. …. *Evidence:* oracle replay for acceptance.
- **Found:** Tokens per round fall from 3.49 to 3.30 for the official chain and from 4.54 to 4.34 for a twenty-four-row tree (all eighty prompts, block thirteen). Speedups drop by a similar few percent: plain DDTree on the balanced basis goes from 3.45x with borrowed acceptance to 3.31x measured.
- **Takeaway:** Sphinx quantization costs DFlash only a few percent of acceptance under the user-only prompt, so on the acceptance side quantization and speculation interfere little. Earlier NF4 speedups that borrowed BF16 acceptance were about four to five percent too high, so use table.csv, not table_bf16_acceptance.csv, for NF4 bases.
- **Caveat:** Main caveat: fake quantization with single-row references. Shared 6-bit scales across verify rows and a quantized attention cache are not modelled, so a live quantized tree decoder may differ.
- **Where:** `research/dflash_ddtree_opt_20261112/README.md`, `research/dflash_ddtree_opt_20261112/nf4_acceptance/policies.json`, `research/dflash_ddtree_opt_20261112/table.csv` · CLAIMS.md A3, A7

### DFlash + DDTree against the best EAGLE-3 tree on the same 16 prompts (2026-11-13, positive)

- **Asked:** On identical prompts and at the same precision, does DFlash + DDTree beat the best EAGLE-3 tree shape on Sphinx?
- **Did:** Ran EAGLE-3 oracle replay on the 16 held-out prompts with the user-only chat template, up to 160 tokens, for six tree shapes: depth 5 with 24 to 60 rows, and depth 7 with 64 rows. *Basis:* Target Llama-3.1-8B-Instruct; EAGLE-3 drafter yuhuili/EAGLE3-LLaMA3.1-Instruct-8B. *Evidence:* projection.
- **Found:** On the balanced basis DFlash + DDTree gives 3.36x against 3.07x for the best EAGLE-3 shape (+9%); with unquantized weights the lead is about +5%. Going to four bits, that EAGLE-3 shape drops from 4.69 to 4.40 tokens per round, a larger loss than DFlash trees show.
- **Takeaway:** Build on DFlash + DDTree for Sphinx: it drafts in one pass where EAGLE-3 needs five to seven sequential passes (plus one more small pass in the cost model), and it loses less acceptance at 4 bits. Without quantization EAGLE-3 accepts as many tokens per round as DFlash or more, so DFlash's win there is cheaper drafting, not better guesses.
- **Caveat:** Main caveat: only 16 prompts and oracle replay. EAGLE-3's shape is picked on the same 16 prompts, which favours EAGLE-3. Its 24-row shape is priced at 64 GB/s only.
- **Where:** `run_logs/eagle3_matched_heldout16_sphinx_20261113`, `research/dflash_ddtree_opt_20261112/README.md`, `research/dflash_ddtree_opt_20261112/eagle3_reference.csv` · CLAIMS.md A7

### Five-fold cross-validation of DFlash tree results on 80 prompts (2026-11-12, positive)

- **Asked:** Do the DFlash + DDTree speedups first seen on 16 prompts hold on 80 prompts when every fitted choice is made on other prompts?
- **Did:** Split the 80 prompts into five folds of 16 by question id; fold 1 is the 16 held-out prompts that other studies in the repo use. *Basis:* Target Llama-3.1-8B-Instruct. *Evidence:* projection.
- **Found:** Pooled over all eighty prompts, the best tree on the balanced basis gives 3.31x; the sixteen-prompt fold alone gives 3.36x. On the above-balance basis the pair is 2.04x and 2.09x, and with unquantized weights at the faster memory speed it is 3.84x and 3.85x. For these three rows the five folds chose the same or neighbouring tree sizes.
- **Takeaway:** The results are not an artefact of the 16-prompt set, which typically reads about one percent higher than the 80-prompt pool (up to about three). Quote the pooled figure for a claim about the method, and use the 16-prompt figure only when comparing with numbers measured on the same 16 prompts.
- **Caveat:** Main caveat: still first turns of one benchmark, at most 160 tokens, with no confidence interval.
- **Where:** `research/dflash_ddtree_opt_20261112/README.md`, `research/dflash_ddtree_opt_20261112/table.csv`, `research/dflash_ddtree_opt_20261112/policies.json` · CLAIMS.md A3

### Hypothetical doubled weight feed into the array, NF4 at 64 GB/s (2026-11-12, positive)

- **Asked:** If the array could take in weights twice as fast, how much of the lost speculation speedup at NF4 and 64 GB/s comes back?
- **Did:** Recompiled 16 cost points with a local, environment-switched compiler patch that lets the array fill 2 weight rows per cycle through a 256-byte bank port: the target at 1 to 128 rows, the DFlash drafter at blocks 10 and 13, and the two … *Basis:* Target Llama-3.1-8B-Instruct at NF4/INT6 (4-bit weights, 6-bit activations), 64 GB/s. Voyager compiler db08440 plus a local uncommitted patch that is not calibrated against RTL (the …. *Evidence:* hypothetical.
- **Found:** With the doubled feed a two-row verify pass costs 83.4 ms instead of 132.1 ms, while a plain step is unchanged. The best DFlash + DDTree speedup on the above-balance basis rises from 2.04x to 2.95x, the best tree shrinks to 20 rows, and absolute speed reaches 38.0 tokens per second, the highest of any basis in table.csv.
- **Takeaway:** At NF4 and 64 GB/s speculation is held back by how fast the array takes in weights, not by memory or by the drafter. A wider weight port would lift the multiplier close to the balanced system's while keeping the higher absolute speed, so this is a hardware question for the mentors, not a software knob.
- **Caveat:** Main caveat: not real hardware. Area, timing and power of a doubled feed are not costed, and the patch is not calibrated against RTL.
- **Where:** `research/fig2_sphinx_calibrated_20261103/runs_feed2`, `research/dflash_ddtree_opt_20261112/README.md`, `research/dflash_ddtree_opt_20261112/table.csv` · CLAIMS.md A3

## Rows: what they cost and how to make them pay

### What typical acceptance adds over greedy on the same EAGLE-3 trees (2026-11-30, mixed)

- **Asked:** How many more tokens per round does typical acceptance commit than exact greedy acceptance on the same trees, and does it change how gains taper with tree size?
- **Did:** Read the saved live EAGLE-3 typical-acceptance runs, in which each step also recorded what greedy acceptance would have committed on the same tree. *Basis:* Llama-3.1-8B-Instruct with the EAGLE-3 drafter, live GPU runs (A100) saved under run_logs/eagle3_search_20261103. Greedy acceptance keeps a drafted token only if it is the target's top …. *Evidence:* measured.
- **Found:** Typical acceptance commits +10.6% to +26.0% more tokens per round than greedy on the same trees across every saved shape, chains included; on the two NF4-target trees the gain is +21.2% and +22.6%. The cost is that 6.1% to 9.7% of output tokens are not the target's top choice. Larger trees help both rules about equally, so the taper with tree size is unchanged.
- **Takeaway:** Typical acceptance is a level shift bought with changed tokens, not a way to make extra rows pay. Keep it on the lossy curve with a quality score beside it, never in the lossless headline.
- **Reopen if:** Design a better rule once a run records the target's probability for every verified node; no saved run did, so it cannot be done offline today. The gain is counted per round on the trees the typical runs built.
- **Where:** `research/make_rows_pay_20261130`, `research/make_rows_pay_20261130/README.md`, `research/make_rows_pay_20261130/typical_gain.csv` · CLAIMS.md A12

### Oracle ceiling for row selection in DFlash + DDTree trees (2026-11-30, positive)

- **Asked:** How many tokens per round would DFlash + DDTree commit if the tree always kept the right path from the drafter's own candidate lists?
- **Did:** Replayed the saved lists of the 32 best candidates per position for 80 prompts, comparing DDTree trees of 24, 32, 64 and 128 rows (64 fills the array) with an oracle that accepts every position whose right token is in the list until the … *Basis:* Llama-3.1-8B-Instruct with the DFlash drafter, which proposes a block of 13 tokens in one pass (the round's known first token plus 12 drafted positions) and scores each position on its own …. *Evidence:* oracle replay.
- **Found:** On the NF4 target a full-array DDTree commits 4.71 tokens per round, while perfect selection from the ten best candidates per position would commit 6.28 (+33.5%) and from all saved candidates +70.9%. In 79.4% of rounds the right token was in the list but on no path the tree kept. Doubling the tree instead adds only +5.9%.
- **Takeaway:** DFlash's lists usually hold the right token; the loss is in choosing which candidates go together, because each position is scored on its own. This is a large lossless headroom on paper, but it comes from an oracle that knows the answer, not from a method.
- **Caveat:** Main caveat: the first real scorer recovered only a small part of this gap (see the previous-token scorer entry). The README's speedups for the oracle price all 64 rows and charge nothing for a scorer.
- **Where:** `research/make_rows_pay_20261130`, `research/make_rows_pay_20261130/README.md`, `research/make_rows_pay_20261130/dflash_bound.csv` · CLAIMS.md A12

### Small previous-token scorer for choosing DFlash tree rows (2026-11-30, mixed)

- **Asked:** Can a small scorer that looks at the previous token on the path recover part of the gap between DDTree and perfect selection?
- **Did:** Added a trained pairwise term to each candidate's score, based on the token before it on the path, rebuilt the trees best-first on the new scores and replayed 24, 32 and 64 rows with five-fold cross-validation over the 80 prompts. *Basis:* Llama-3.1-8B-Instruct with DFlash + DDTree and a block of 13, which is the round's known first token plus 12 drafted positions. *Evidence:* oracle replay.
- **Found:** On the NF4 target the scorer raised tokens per round by +2.66% at today's best tree size and +3.76% on a full-array tree, with bootstrap intervals that exclude zero. Before charging the scorer, that moves the balanced-system speedup from 3.30x to 3.39x. Given the true previous token it ranks the right candidate first 45.4% of the time at the fifth block position, against 39.4% for the drafter alone; a second previous token did not help.
- **Takeaway:** A cheap scorer that sees one or two previous tokens recovers only a small part of the oracle gap: it helps most at deep block positions, but most rounds are decided in the first few positions, where it adds little. This bounds this lightly trained scorer only; what a well-trained path-aware scorer could reach is untested.
- **Reopen if:** Retry with a scorer trained on far more target text, or a published path-aware scorer, with its cost charged, as card H06 plans. This test trained on about 7,000 tokens per fit, so it bounds only this cheap scorer.
- **Where:** `research/make_rows_pay_20261130`, `research/make_rows_pay_20261130/README.md`, `research/make_rows_pay_20261130/rerank_results.csv` · CLAIMS.md A12

### What one extra verified tree row costs, by kernel (2026-11-30, positive)

- **Asked:** A tree fits in the 64-row array, so which kernels make each extra verified row cost time, and how much?
- **Did:** Read the saved compile reports for target passes of 8 to 64 rows and fitted a straight line of cycles against rows for each kernel group (a kernel is one compiled operation of a decoder layer); the slope is what one more row adds. *Basis:* Llama-3.1-8B-Instruct, Voyager compiler db08440, 64x64 array, 128-lane matrix-vector unit, 2 MiB scratchpad, 1 GHz, 1,024-token prefix, one decoder layer compiled and scaled by 32, random …. *Evidence:* projection.
- **Found:** On the balanced system each extra verified row adds 0.85 milliseconds, which is 0.57% of a plain decode step. The attention softmax is the largest item, 47.7% of the per-layer row price, at 12,511 cycles per layer. At double the bandwidth it takes 6,306 cycles at NF4 and 6,333 at BF16, so its time follows bandwidth and not precision.
- **Takeaway:** Rows are cheap but not free, and no single kernel dominates on the reference system: the softmax is just under half. Why a kernel the compiler labels compute-bound slows down when bandwidth halves is unexplained, so any fix is a schedule question for the compiler's author, not a decoder change.
- **Caveat:** Main caveat: a projection with random weights, the compiler's chain layout for tree attention and a 1,024-token prefix; the row price grows with context length.
- **Where:** `research/row_price_20261130`, `research/row_price_20261130/README.md`, `research/row_price_20261130/row_price.csv` · CLAIMS.md A10

### Ceiling for deferring the deep layers of target verification (2026-11-30, mixed)

- **Asked:** If several rounds ran only the first layers of the target and the remaining layers ran once for all of them, as rows of one catch-up pass, how much faster could decoding get?
- **Did:** Priced the idea by arithmetic on saved compile costs through lab/price.py over a grid of 8 to 24 shallow layers, 2 to 4 rounds per catch-up and five levels of agreement between the shallow verdict and the full target; a wrong provisional … *Basis:* Llama-3.1-8B-Instruct (32 decoder layers), NF4 (4-bit weights) at 32 GB/s memory bandwidth (the balanced reference system), 64x64 array, Voyager compiler db08440. The baseline is DFlash + …. *Evidence:* hypothetical.
- **Found:** With the first half of the layers as the shallow pass and three rounds per catch-up, the ceiling is +43.3% tokens per second if the shallow verdict always agreed with the full target. It falls to +20.2% at 97.5% agreement per token and to +1.3% at 95%, and it becomes -26.8% when one token in ten disagrees.
- **Takeaway:** The idea only pays if a verdict read from the middle of the target matches the full target on nearly every token, and saved evidence points the other way: the target's own output head read at layer 24 is far from that, and a trained verdict head was never tested. Treat the table as a go or no-go threshold, not as a result.
- **Reopen if:** Reopen only if a trained verdict head at 16 layers or fewer reaches about 97.5% agreement on validation prompts and the drafter can work without deep target features.
- **Where:** `research/deferred_verify_20261130`, `research/deferred_verify_20261130/README.md`, `research/deferred_verify_20261130/bound.csv`

## Removing target work and repairing it

### Replacing eight consecutive target layers with one small fitted patch (2026-11-30, negative)

- **Asked:** Can eight consecutive layers of the target be replaced by one small fitted patch, giving at least 20% more throughput with answers as good as the intact decoder's?
- **Did:** Kept the 8-layer window that stayed closest to the full model after repair on eight validation prompts (layers 20 to 27), and fitted on 32 fit prompts a patch that predicts the removed block's output: a per-channel scale, an offset and a … *Basis:* Llama-3.1-8B-Instruct target with the DFlash drafter. *Evidence:* mixed.
- **Found:** The patch helped on paper and failed in use: reading the saved reference answers, the pruned model chose the full model's next token 57.0% of the time without the patch and 66.8% with it. In sequential replay the patched model reached 23.28 tokens per second against 23.55 intact, because extra rounds cancelled the cheaper round. Live, it reached 22.15 against 23.78 and failed all five task checks, where the intact decoder passed four.
- **Takeaway:** Removing about a fifth of a round's cost bought nothing, because the drafter then predicted the pruned model's text less well and the extra rounds used up the saving. A patch fitted in closed form on 32 prompts did not keep answers correct. Better agreement on saved text is not evidence of kept quality; grade real answers before pricing anything.
- **Reopen if:** A repair that first keeps the task answers in plain sequential decoding on a larger prompt set, for example a patch trained by gradient steps on the final output or a drafter adapted to the pruned target.
- **Where:** `research/sphinx_quality_20261130`, `research/sphinx_quality_20261130/README.md`, `research/sphinx_quality_20261130/summary.json` · CLAIMS.md A14

### Dropping thirteen feed-forward layers, with and without a repair folded into attention (2026-11-30, negative)

- **Asked:** With every attention layer and its cache kept, can thirteen feed-forward layers be dropped for 20% more throughput, and can their missing output be folded into the attention output weights …
- **Did:** Compiled a layer without its feed-forward half, dropped the thirteen feed-forward layers whose removal changed validation output least (layers 14 to 17, 19, 21 to 26, 28 and 29), and ran live 24-row decoding on five test prompts. *Basis:* Llama-3.1-8B-Instruct target with the DFlash drafter. *Evidence:* mixed.
- **Found:** With no repair the decoder ran at 28.28 tokens per second against 23.19 intact on the same prefixes, the only variant to clear the speed bar, but every answer failed and on average 76% of its four-token sequences were repeats, so the speed came from looping text. The folded repair raised agreement with the full model's next token on saved answers only from 40.9% to 47.2%, still failed every task check, and left a ratio of 1.04x.
- **Takeaway:** A throughput gain on a damaged model can be an artifact of repetition, so any lossy speed figure needs a repetition measure and a task score next to it. Feed-forward layers cannot be dropped in bulk with a calibration-only linear fix, even when attention and its cache are untouched.
- **Reopen if:** A trained replacement for the removed feed-forward layers that passes the task checks in sequential decoding, tested on many more prompts: resampling the five prompts gives a range of 0.72 to 1.78 for the unrepaired …
- **Where:** `research/sphinx_quality_20261130`, `research/sphinx_quality_20261130/README.md`, `research/sphinx_quality_20261130/summary.json` · CLAIMS.md A14

### Live 24-row tree verification against sequential decoding: token equality and baseline (2026-11-30, mixed)

- **Asked:** Does a live decoder that verifies a 24-row draft tree in one pass emit the same tokens as the quantized target decoding one token at a time, and what does the intact decoder deliver on …
- **Did:** Ran the intact quantized target two ways on five test prompts: sequentially, with DFlash trees replayed against that answer, and live, where each round packs the tree's branches into one 24-row pass (each row sees only its ancestors) … *Basis:* Llama-3.1-8B-Instruct target with the DFlash drafter and a 24-row DDTree. *Evidence:* mixed.
- **Found:** The live decoder reproduced the sequential answer exactly on one of five questions; on the other four the streams split after 3 to 27 shared tokens, yet both versions passed the same four task checks. The fresh sequential run did reproduce all 633 archived reference tokens, so the split arises in the tree pass. Intact baseline: 23.78 tokens per second live, at 4.63 tokens kept per round, and 23.55 in sequential replay.
- **Takeaway:** Live tree verification on the quantized target works and keeps task quality, but it does not yet reproduce sequential decoding token for token, so every lossless speedup claimed for this target is still a projection. Use these figures as the five-prompt baseline and treat exact equality as an open problem.
- **Reopen if:** Open now, tracked in lab/cards/H01_exact_tree_verification.md. The card's first step costs nothing: look up in saved data how close the target's top two choices were at each split point.
- **Where:** `research/sphinx_quality_20261130`, `research/sphinx_quality_20261130/README.md`, `research/sphinx_quality_20261130/summary.json` · CLAIMS.md A14

## Which target work matters

### First-divergence margins in saved quantized verification traces (2026-12-01, mixed)

- **Asked:** At the first mismatch with the intact live tree, was the sequential target choosing between tied tokens?
- **Did:** Joined the five A14 live baseline outputs to their sequential outputs. Checked the common prefix and used its length as the zero-based index into the final-depth A15 logit margins. Llama-3.1-8B-Instruct, NF4/INT6, 24 logical rows, MT-Bench first turns. Measured model outputs, saved-data analysis.
- **Found:** The sequential top-two margin was 0.625 at token index 3 (Q89), 0.250 at 15 (Q97), 0.125 at 27 (Q119), and 0.000 at 23 (Q127). Q107 matched to EOS. These margins concern the sequential leaders; the live winner's rank is unknown.
- **Takeaway:** Q89 is a concrete counterexample to exact ties explaining every mismatch. It also supplies a short prefix for isolating the first operation that changes when sibling rows are added.
- **Reopen if:** Branch-isolated quantization and fixed-shape controls become available. Compare both Q89 and Q127 before attributing the effect to scales or accumulation order.
- **Where:** [H01](cards/H01_exact_tree_verification.md), `research/sphinx_quality_20261130/summary.json` (`modes.live_original.q`), `research/sphinx_quality_20261130/live_results.json`, `research/sphinx_quality_20261130/depth_results.json`, `research/layer_contribution_20261130/causal.json` (`trace_Q.fixed_margin[31]`).

### Depth at which the target's token choice becomes readable, by draft outcome (2026-11-30, positive)

- **Asked:** At which target layer can the final token choice already be read off, and is that later for tokens the drafter got wrong than for tokens it got right?
- **Did:** The quantized target was re-run one token at a time over all 633 reference tokens of five test prompts. *Basis:* Llama-3.1-8B-Instruct target under the Sphinx mixed precision (NF4 weights, INT6 activations, floating-point key-value cache), run on an A100 GPU through Modal. MT-Bench first-turn …. *Evidence:* measured.
- **Found:** The final choice settles at a median depth of 27 layers on accepted draft tokens and 31 on tokens the verifier had to correct. One layer before the end the plain readout matches the final token on 86.1% of accepted tokens and 66.9% of corrections; eight layers before the end it matches 41.6% and 28.6%.
- **Takeaway:** The tokens that verification exists to catch are the ones whose answer appears last, so the target's own output head cannot be used to stop early or to verify with a shallow pass. Any such scheme needs a trained readout. The per-token margins saved in causal.json are reusable for studying near-ties.
- **Caveat:** Main caveat: the output head was trained only on the last layer, so this understates what a trained readout could extract earlier. Five prompts only.
- **Where:** `research/layer_contribution_20261130/README.md`, `research/layer_contribution_20261130/summary.json`, `research/layer_contribution_20261130/causal.json` · CLAIMS.md A15

### Practical ceiling for a branch scorer: full target scores assumed free (2026-11-30, mixed)

- **Asked:** If the full target's scores for the children of the first 24 tree rows were known before verification at no cost, how much faster would decoding be, and how much time could a real scorer …
- **Did:** Same replay as the target-assisted branching test, but the extra rows were chosen with the full target's actual scores for the children of the first 24 rows (the teacher). In reality those scores exist only after verification. *Basis:* Llama-3.1-8B-Instruct target and DFlash drafter with DDTree trees, under the Sphinx mixed precision (NF4 weights, INT6 activations), run on an A100 GPU. MT-Bench first turns: 8 validation …. *Evidence:* hypothetical.
- **Found:** With the full target's own scores for the children of its first rows, a tree with eight extra rows commits 5.75 tokens per round. If those scores were free before verification that would be 28.60 tokens per second, +21.5% over the ordinary tree on the test prompts and +23.0% on validation, leaving 2.45 ms per round for all added work. Growing to the full array instead gives only +13.8%, even with free scores.
- **Takeaway:** This is a practical ceiling, not a strict one, for a scorer that only adds rows to the ordinary 24-row tree: it is what the full target's own scores achieve. It barely clears the +20% bar, and only if the scores cost almost nothing, so a real scorer must match the full target's ranking from draft-time features in about 2 ms per round.
- **Reopen if:** Worth building only if a scorer fed draft-time features alone reaches about 5.74 tokens per round at 32 rows within about 2 ms per round; the teacher itself reaches 5.75, so there is almost no slack.
- **Where:** `research/layer_contribution_20261130/README.md`, `research/layer_contribution_20261130/summary.json`, `research/layer_contribution_20261130/analyze.py` · CLAIMS.md A15

## Knobs, tree shape and the project narrative

### When forecast rows can repay a draft pass on the balanced array (2026-12-01, mixed)

- **Asked:** How much useful output must a full-width verification/forecast wave buy if it displaces some or all of the next DFlash pass?
- **Did:** Priced logical widths with `lab/price.py`, using Llama-3.1-8B-Instruct, NF4/INT6, a 1K prefix, 32 GB/s, Voyager db08440 and the 16-prompt baseline. Hypothetical draft savings applied to compiler projections with zero auxiliary overhead.
- **Found:** The ordinary 24-row round costs 194.80 ms including drafting. The 64-row target alone costs 197.95 ms. To gain 20%, a full-width proposal must commit 5.40 tokens/round even if it eliminates all subsequent drafting, 5.82 if it eliminates half, or 6.25 if it eliminates none.
- **Takeaway:** Count how often the second role displaces real work at the eventual commit. A spare row has no value merely because it can run.
- **Reopen if:** Forecasts tied to inputs available before verification can cover enough actual next roots at the required yield, including fallback and row displacement.
- **Where:** [H10 and checked cost table](cards/H10_cheaper_drafting.md), [hardware and literature comparison](../CLAIMS.md#what-a-second-row-role-buys-on-sphinx-2026-12-01).

### How much uncharged round cost would erase DFlash's lead over EAGLE-3 (2026-11-17, mixed)

- **Asked:** How much extra cost per round, charged to DFlash + DDTree alone, would make it tie EAGLE-3 at NF4?
- **Did:** Solved for the extra milliseconds per DFlash round at which its modeled tokens per second equal EAGLE-3's, holding EAGLE-3's cost fixed. Arithmetic on the saved comparison table; nothing was measured. *Basis:* Llama-3.1-8B-Instruct, NF4/INT6, 64 GB/s, Voyager compiler db08440, 16 MT-Bench first turns, replay acceptance. DFlash block 13 with a 40-row tree against EAGLE-3 at depth 5, width 10 and …. *Evidence:* projection.
- **Found:** DFlash + DDTree leads EAGLE-3 by 26.60 to 24.83 modeled tokens per second. Charging DFlash alone 12.3 ms more per round, which is 2.67 ms per output token, would tie them.
- **Takeaway:** The method ranking is not settled until controller, tree-building, cache-gather and state costs are charged to both methods: the lead is small enough that a modest difference in those costs would reverse it, and the comparison charges none of them. Report the two as close, with DFlash + DDTree ahead on modeled cost only.
- **Reopen if:** When those costs are measured or modeled for both methods; each must be divided by that method's own tokens per round.
- **Where:** `research/outline_20261116/presentation_figure_numbers.csv`, `research/outline_20261116/figures_20261117/08_overhead_sensitivity.png`, `research/outline_20261116/make_presentation_assets.py` · CLAIMS.md B3
