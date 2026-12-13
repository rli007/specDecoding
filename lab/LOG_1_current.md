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

### Why live tree decoding differs from sequential decoding: two causes, and an exact decoder (2026-12-01, positive)

- **Asked:** The live decoder matched sequential text on 1 of 5 prompts. Is that the decode loop, tree rows sharing a quantization block, or the simulation's arithmetic?
- **Did:** Ran three decoders on the five prompts of CLAIMS.md A14 with real drafts and commits: sequential, packed (24 rows in one pass), and row-local (each row on exactly the keys sequential decoding would give it), the last with the rows of a tree depth together and with one row per call. Repeated single decode steps alone and as 32 identical rows, in bfloat16 and with float32 intermediates. Llama-3.1-8B-Instruct, NF4/INT6, A100. Measured.
- **Found:** Row-local with one row per call wrote the sequential answer on 5 of 5 prompts, committing the oracle replay's 633 tokens in 138 rounds. In float32, 32 identical rows never changed a step (160 steps) while 12 consecutive tokens in one pass changed 11.51% of choices (4 prompts): sharing a block of 64 keys is the likely real cause. In bfloat16 the 32 identical rows changed 6.10% of 1,148 choices: the call's shape is a second cause, published also on a floating-point NPU. Row-local with rows together matched on 1 of 5 (bfloat16) and 2 of 5 (float32), with first differences later than the packed decoder's.
- **Takeaway:** The row-local decode loop is exact and reaches the replay's acceptance, but at one target call per row; no decoder that verifies a round in one pass has been shown exact. Whether the chip can be one depends on three properties (card H17): each row scaling its own tail of keys, each row's arithmetic being independent of the rest of the pass, and an array row equalling the one-row MVU step. Do not read token-for-token agreement in a batched GPU run as evidence about tree verification; run comparisons in one call shape (a margin cut does not separate the causes). (Wording corrected after an independent audit, 2026-12-01.)
- **Reopen if:** An integer-exact simulator or the chip is available; then run the packed pass with per-row tails and compare.
- **Where:** `research/exact_tree_verify_20261201/README.md`, `research/exact_tree_verify_20261201/summary.json` · cards [H01](cards/H01_exact_tree_verification.md), [H17](cards/H17_row_independent_arithmetic.md) · CLAIMS.md B2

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

### The target's linear layers read 16-level inputs; 6-bit inputs make it quieter, not faster (2026-12-01, mixed)

- **Asked:** The reference target is called NF4/INT6, but its linear layers read their inputs through the 16-level table (only attention operands and the head input are 6-bit), while the drafter's read 6-bit inputs. What does that cost in acceptance, reproducibility and distance from the original model, and what do 6-bit inputs cost in time?
- **Did:** Compiled the target with the compiler's all-6-bit config at 1, 24, 32 and 64 rows. On one GPU run, with the same NF4 weights, decoded 48 prompts under three input rules (16 levels, 6 bits, none) and two drafters (today's, and one with its own layers unquantized); replayed DDTree at 24, 32 and 64 rows against each arm's own answer; repeated every 8th step as 32 identical rows; compared each decision with the unquantized target. Llama-3.1-8B-Instruct, frozen DFlash drafter, NF4 at 32 GB/s, Voyager db08440; 40 test prompts, paired; the follow-up replay is a second look at them (validation tier). Oracle replay for tokens, projection for time.
- **Found:** Six-bit linear inputs add 0.42 ms to the 24-row pass. Repeated steps that change their choice fall from 6.24% to 2.37% (0.64% with no activation quantization), and the distance to the unquantized target falls by 41.6%. Tokens per round rise +1.10% (-1.83 to +4.28) and tokens/s +0.88% (-2.05 to +4.05) in the replay, while today's live decoder reads -1.91% (-4.28 to +0.64): not resolved. On the same prompts the BF16 pair is +3.84% above the quantized pair. Unquantizing the drafter's own layers gives +0.31% (-0.51 to +1.19). A replay of the stored lists then located the gap: the quantized target departs from the unquantized one at 10.37% of decisions, mostly close calls, and there the drafter's first-slot top-1 is right 39.45% of the time against 86.41% elsewhere. Moving the true token to the top at the departures only is worth +6.75% tokens per round at 24 rows (a ceiling); moving it at as many other decisions where the drafter was wrong, +5.69%.
- **Takeaway:** In the bfloat16 simulation the batch-shape noise behind CLAIMS.md B2 is mostly the 16-level inputs, and it can be cut by nearly two thirds for a quarter of a percent of time at balance. On point estimates 6-bit inputs close about 29% of the BF16-pair gap and the drafter's own quantization about 8%; the intervals cannot pin the rest on the 4-bit weights. The drafter's misses concentrate where the quantized target departs from the unquantized one, so a drafter adapted to the quantized target is worth at most +6.75% tokens per round (card H19), with fixing any misses worth about as much; the closest published fine-tune reports a rough +2.2%. Do not expect a speedup from activation bits. (Wording corrected after an independent audit, 2026-12-01.)
- **Reopen if:** The owner and mentors decide to re-base the reference target on 6-bit linear inputs (card H18 is parked on that), or a larger prompt set is available to resolve a 1% acceptance change.
- **Where:** `research/target_input_bits_20261201/README.md`, `research/target_input_bits_20261201/summary.json` · card [H18](cards/H18_six_bit_linear_inputs.md) · CLAIMS.md A17, B2, B9

### Attention is priced over 2,048 cache slots at a 1,024-token prefix (2026-12-01, positive)

- **Asked:** A round is 194.80 ms and its weights would stream in 147.96 ms. What is the other quarter, and how much of it is attention walking cache slots that hold nothing? (The September 7 efficiency audit, family E19, first found the unused slots on the old compiler; this re-measures it on the calibrated one.)
- **Did:** Grouped the kernels of the saved 24-row target compile and the drafter compile by class. Then compiled the target at 1, 8, 24, 32 and 64 rows with the cache sized at 1,280 and 1,152 slots instead of 2,048, and the drafter at 1,280 and 1,088 (the 1,088 compile is padded by the compiler and not used), with controls at 2,048, 17 compiles in all; later three compiles of the compiler's own split-cache graph. Llama-3.1-8B-Instruct shapes, NF4/INT6, 32 GB/s, Voyager db08440. Projection; the smaller caches are hypothetical until the compiler's author says what the chip does.
- **Found:** The softmax, the two attention matmuls and the per-pass re-quantization of cached values take 32.07 ms of a round and all walk 2,048 slots. At 1,152 slots the 24-row pass is 11.65 ms shorter, the plain step 8.74 ms, an extra row costs about 27% less, and the baseline decoder runs +7.05% faster with its speedup over plain barely moved (3.387x against 3.362x). The softmax is charged three passes over each row's scores at the DRAM byte rate, which the cost model applies to every vector-unit pass (`bytes_per_cycle = dram_bandwidth / frequency`). The per-pass sweep of the whole value cache comes from the repo's flat tree graph; the compiler's own split-cache graph removes it but adds score-merging kernels that make the 24-row pass 15.70 ms longer, so the flat graph is the cheaper export for trees.
- **Takeaway:** On NF4 at 32 GB/s, the only basis compiled, the round, the plain step and the 24-row pass carry 6% to 7% of work on empty slots, the 64-row pass 11% and the row price about 27%; the baseline's speedup over plain barely moves. Other methods and bases were not re-priced. Quote speedups, not milliseconds, until the compiler's author answers, and ask about the charging facts on card H16 in the same message. (Wording corrected after an independent audit, 2026-12-01.)
- **Reopen if:** The compiler's author answers the questions on card H16; then either re-base CLAIMS.md or compile the schedule changes one by one.
- **Where:** `research/attention_slots_20261201/README.md`, `research/attention_slots_20261201/summary.json` · cards [H16](cards/H16_attention_over_empty_cache_slots.md), [H07](cards/H07_row_price_softmax.md) · CLAIMS.md B8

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
- **Found:** On a 64x128 array the cost of verifying 16 rows on NF4 falls from 1.76 times a one-row pass to 1.05 times. Peak speedup over plain BF16 decoding rises from 6.55x to 9.37x. Speeding up the weight feed as well adds nothing, and NVFP4 barely moves. (The NVFP4 part is void since 2026-12-09: its cost was mostly KV-cache rescaling.)
- **Takeaway:** The NF4 verification penalty at 64 GB/s comes from memory outrunning a 64-column array, not from 4-bit arithmetic itself: double the columns and verification is nearly free again. Treat this as a sensitivity for the hardware family, not a Sphinx result.
- **Caveat:** The area rule (twice the multipliers for each halving of the wider operand) is an assumption, not a synthesized design.
- **Where:** `research/fig2_sphinx_calibrated_20261103/acceptance_runs/README.md`, `research/fig2_sphinx_calibrated_20261103/out_isoarea/isoarea_summary.md`, `research/fig2_sphinx_calibrated_20261103/out_isoarea/isoarea_table.csv`

### The balance rule on other array sizes, precisions and models (2026-12-09, positive)

- **Asked:** Does verifying a tree cost about one plain step at balance on arrays other than 64x64, at INT8 and BF16, and on Qwen3? Which other hardware knobs matter?
- **Did:** 53 compiles: NF4 on 32x32 and 128x128 at the balanced bandwidth and twice it, INT8 and BF16 at balance, Qwen3-8B and 4B on 64x64, a corrected NVFP4, and scratchpad, matrix-vector unit and vector unit one at a time. *Basis:* Voyager db08440, one layer scaled, 1,024-token prefix; acceptance, where used, is Llama NF4 on 16 prompts. *Evidence:* projection; hypothetical for every array but 64x64.
- **Found:** At 24 rows every system is within 8.62% of the 64x64 Llama value at the same balance. Qwen3-4B is the weak case (1.20 plain steps at 32 GB/s against 1.10). At 64 GB/s a 128x128 array leaves plain decoding at 12.38 tokens/s (12.88 on 64x64) and raises DFlash + DDTree from 26.36 to 40.54. NVFP4's bad cost was the KV cache, rescaled on every pass: 85.18 ms a plain step without that, not 191.66.
- **Takeaway:** The rule is about bandwidth over array columns, not about one chip. A bigger array pays off only through speculation, because plain decoding is limited by memory. Smaller models pay more per tree row.
- **Caveat:** The compiler is calibrated on 64x64 only; what scales with the array is our choice. With a 64-lane matrix-vector unit the cost of being above balance disappears (CLAIMS.md B1).
- **Where:** `research/family_sweep_20261209/README.md` · card H31 · CLAIMS.md A2, B1, B7

### Idle memory time between and inside kernels in the compiled schedules (2026-12-12, mixed)

- **Asked:** The compiler runs a step as separate kernels, one after another. Would a megakernel-style schedule, with the next kernel's weights streaming early, save time, and how much?
- **Did:** Read the saved compiles' timelines and summed busy time per unit (memory, array, vector unit), kernel by kernel, including the loop periods the scheduler folds. No compile. *Basis:* Llama-3.1-8B-Instruct, Voyager db08440, NF4 and BF16 at 32 GB/s and NF4 at 64 GB/s, 1 to 64 rows, 1,024-token prefix, one layer scaled to 32. *Evidence:* projection.
- **Found:** On the reference (NF4, 32 GB/s) memory is never idle at kernel edges (0.00 ms at 24 rows): each kernel opens with a load and closes with a store. Memory is idle 8.29% of a 24-row pass, 9.10 ms of it inside attention, where the vector unit is busy. If that time were filled, the pass would fall from 163.32 to 149.78 ms. Above balance (64 GB/s, 16 rows) memory is idle 42.75% of the pass, nearly all inside the weight-streaming linears, where the array's weight port binds.
- **Takeaway:** A generic megakernel buys nothing here; the remaining lever is streaming the next layer's weights while attention runs, worth up to about 8% of absolute speed for plain and tree passes alike, so the speculation multiplier hardly moves.
- **Caveat:** A ceiling only: scratchpad room and cross-kernel DMA were not checked. The attention time depends on the open vector-unit read-width question (card H07). Each transfer's 100 ns latency is charged one after another.
- **Where:** `research/kernel_gaps_20261212/README.md` · card H40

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

### DFlash + DDTree and EAGLE-3 on Qwen3-8B and Qwen3-4B (2026-12-09, positive)

- **Asked:** Do the Llama speedups, and DFlash's lead over EAGLE-3, hold on two other targets?
- **Did:** Twelve Modal jobs (about $3): both drafters at BF16 and NF4/INT6 on the 16 prompts of CLAIMS.md A3, joined to new Qwen3 compiles. *Basis:* NF4/INT6, 32 GB/s, 64x64, Voyager db08440, 160 tokens, thinking off. *Evidence:* oracle replay and projection.
- **Found:** DFlash + DDTree is first on both: 2.97x on 8B and 2.79x on 4B, against 3.36x on Llama. EAGLE-3 reaches 1.98x and 2.01x, so DFlash leads by 50.0% and 39.0%, not 9.5%. EAGLE's runtime and training code disagree on a setting (the rotary base) that only Qwen3 exposes; fixing it gave EAGLE-3 3.7% and 5.6% more tokens per round, and the numbers here include it.
- **Takeaway:** The method ranking carries over and the speedup is somewhat smaller. The size of DFlash's lead is about which EAGLE-3 checkpoint is used; do not quote it as a property of the methods.
- **Caveat:** 16 prompts; one third-party EAGLE-3 checkpoint per model; stacking with quantization untested on Qwen3.
- **Where:** `research/family_sweep_20261209/README.md` · card H31 · CLAIMS.md A18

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

### Path-conditioned draft lists from idle drafter rows: the ceiling (2026-12-01, negative)

- **Asked:** A drafter pass uses 12 of 64 rows. Could extra blocks in the same pass, each with a guessed first token, return candidate lists conditioned on that token and raise tokens per round at no extra weight stream?
- **Did:** Replayed the saved NF4 top-32 lists for 80 prompts with 24- and 64-row trees, granting a conditioned block the quality of a fresh block anchored one token later (a ceiling). The guesses came from the previous block's list for that slot, from this block's own list (which needs a second drafter pass), or from an oracle. Llama-3.1-8B-Instruct with DFlash, NF4/INT6, priced at 32 GB/s. Oracle replay for tokens, projection for prices.
- **Found:** The previous block's top 3 holds the true first token 38.1% of the time and would lift tokens per round by at most +3.90% at 24 rows, +1.03% after charging the extra drafter rows. This block's own top 3 holds it 91.4% of the time and would lift tokens by at most +14.10%, but the second pass prices it at -4.13%. With the true first token always known the ceiling is +15.18%; with lists re-drafted on every earlier true token, +63.98%.
- **Takeaway:** With the one pre-pass source tested, idle drafter rows cannot buy conditioning: the previous block's list rarely names the next token, and this block's own list exists only after the pass. The oracle rows say what conditioning the drafter would be worth; they are not a ceiling for re-ranking DFlash's own lists (that stays the perfect selection of CLAIMS.md A12).
- **Reopen if:** A source of first-token guesses exists before the drafter pass and holds the true token far more often than 38% (an on-chip prior keyed on the correction token was not tested).
- **Where:** `research/conditional_blocks_20261201/README.md`, `research/conditional_blocks_20261201/ceiling.csv` · card [H14](cards/H14_conditional_blocks_in_idle_drafter_rows.md)

### Path priors from target text on the saved NF4 DFlash lists: the pilot (2026-12-08, positive)

- **Asked:** Does a training-free path prior (DForkTree's n-gram reweighting of DFlash's candidates) raise tokens per round on our NF4 lists, with a tenth of the paper's text?
- **Did:** Counted unigrams, bigrams and trigrams over 10,000 greedy BF16 Llama-3.1-8B-Instruct answers to non-MT-Bench prompts (one Modal A100, about $0.60), rescored the saved NF4 DFlash top-16 candidates with the paper's equations and constants, and replayed best-first trees on 80 MT-Bench first turns at 24, 32 and 64 rows; DDTree, a no-prior control and an out-of-fold tuned arm in the same script; 0.5 ms per round charged. NF4/INT6, 32 GB/s, Voyager db08440. Oracle replay on a projection.
- **Found:** +6.48% tokens per round at 24 rows, +9.24% at 64, and +6.20% tokens/s over DDTree at 24 rows after the charge; the no-prior controls reproduce DDTree.
- **Takeaway:** The first scorer on this thread with a clear gain: conditioning on the path works when the conditioning comes from a large amount of target text rather than a small learned head. It is the largest single lossless lever measured so far, and it makes wide trees worth more. Scale the corpus next, and price where the table lives on Sphinx.
- **Where:** `research/path_prior_20261208/README.md`, `research/path_prior_20261208/replay_answers_10000.csv` · card [H06](cards/H06_fork_aware_scoring.md)

### A second drafter pass on unsure rounds, conditioned on fork tokens: the upper bound (2026-12-08, negative)

- **Asked:** The owner's outside write-up proposed a second, serial DFlash pass only on rounds whose first slots are unsure, one block per top fork token. Does the trigger keep the second pass cheap enough to pay?
- **Did:** Replayed the saved NF4 top-32 lists for 80 prompts at 24 to 64 rows, granting each conditioned block the quality of a fresh block anchored at the fork (an upper bound), over a grid of thresholds, fork counts and fork depths, chosen on four folds and scored on the fifth; DDTree in the same script. Llama-3.1-8B-Instruct with DFlash, NF4/INT6, priced at 32 GB/s. Oracle replay for tokens, projection for prices.
- **Found:** The best out-of-fold setting gains +1.16% tokens/s at 24 rows, with an interval that includes zero, although tokens per round rise +17.42%: the winning settings trigger on 87.3% of rounds.
- **Takeaway:** The gain from conditioning on the drafter's own fork tokens is spread across nearly every round that is not near certain, so no trigger keeps the serial second pass off most rounds. Conditioning has to arrive inside one pass (a trained drafter, or a path prior as in H06), not as a second pass.
- **Reopen if:** A drafter pass becomes several times cheaper than 31 ms, or conditioned blocks can share a pass with the target.
- **Where:** `research/fork_redraft_20261208/README.md`, `research/fork_redraft_20261208/out_of_fold.csv` · card [H23](cards/H23_triggered_fork_redraft.md)

### Pruning tree rows part-way through the target pass: the ceiling (2026-12-08, mixed)

- **Asked:** The owner's outside write-up proposed entering the target with 64 rows and pruning to the likely rows after layers 8 and 16. How much could that give if the pruning were perfect?
- **Did:** Priced the proposal's schedules with `partial_pass_ms` in lab/price.py, giving every schedule the 64-row DDTree yield on 80 prompts (a perfect, free probe and free row moves). NF4/INT6, 32 GB/s, Voyager db08440. Tier: hypothetical on a projection.
- **Found:** The proposal's 64, 24, 12 schedule gives +6.28% tokens/s over DDTree at 24 rows; pruning to 12 rows before the first layer, the most any probe could do, gives +13.85%.
- **Takeaway:** The prize is the 64-row yield over the 24-row yield, which is small today, and a probe at layer 8 has to beat DFlash's own scores where the target's choice is not yet readable. Parked behind H06, which could widen that gap.
- **Reopen if:** Path priors (H06) or a better drafter raise the 64-row yield well above the 24-row yield; then re-price (free) and consider a probe run.
- **Where:** `research/midpass_compaction_20261208/README.md`, `research/midpass_compaction_20261208/bound.csv` · card [H24](cards/H24_midpass_row_pruning.md)

### Lossless tree verification at long context: the ceiling (2026-12-08, mixed)

- **Asked:** As the context grows, what happens to the price of a tree row, the best tree and speculation's speedup over plain decoding on Sphinx, and how much would keeping the per-row softmax on chip recover?
- **Did:** Fitted the attention kernels' cycles from 14 saved one-layer compiles (1 to 64 rows, 1,152 to 2,048 cache slots) and extrapolated linearly to 32K tokens, with short-context NF4 DDTree yields on 80 prompts held fixed. NF4/INT6, 32 GB/s, Voyager db08440. Tier: hypothetical schedule on a projection.
- **Found:** On today's schedule a row costs 0.6258 ms at 1K and 8.066 ms at 32K, the best tree shrinks to 13 rows and the speedup over plain decoding falls to 2.9049x. Keeping the softmax on chip gives +3.29% tokens/s at 1K and +19.47% at 32K.
- **Takeaway:** At long context on this hardware speculation gets worse, not better, because the softmax is the one attention cost each row pays alone; the shared cache read is amortised already. That makes the per-row softmax the lossless verification lever that grows with context. It rests on an extrapolation past the compiled sizes.
- **Reopen if:** Compiles at 4K to 16K tokens (card H25, rung 2) settle whether the per-row price keeps growing linearly.
- **Where:** `research/longctx_verify_20261208/README.md`, `research/longctx_verify_20261208/summary.json` · card [H25](cards/H25_long_context_tree_verification.md)

### Lossless tree verification at long context: compiled at 4K to 16K (2026-12-08, mixed)

- **Asked:** Do one-layer compiles at 4K, 8K and 16K-token prefixes confirm the extrapolated row price, and how much does an on-chip softmax recover on compiled points?
- **Did:** Nine one-layer compiles of the NF4 target (1, 24 and 64 rows, cache = prefix + 256 slots) on Voyager db08440 at 32 GB/s, run locally one at a time at the owner's yes; recomputed the ceiling with short-context NF4 DDTree yields on 80 prompts held fixed. Tier: compiled passes, hypothetical schedules, oracle-replay yields.
- **Found:** A row costs 6.1462 ms at 16K, 7.099 times its 2,048-slot price, and 41.75% to 48.92% above the extrapolation; the speedup over plain decoding falls to 2.8378x with a 13-row tree. The softmax runs at 6.036 cycles per row per slot as fitted, but the attention matmul also becomes per-row (4.885 cycles per row per slot at 16K). An on-chip softmax gives +11.41% tokens/s at 16K; with the matmul also kept shared, +30.36%, a 56-row tree and a speedup of 3.6575x.
- **Takeaway:** The slowdown with context is real for the attention path we compiled, but the two ceilings above were withdrawn on 2026-12-09: scores round-trip through DRAM, the assumed softmax rate is below what the vector unit's ports allow, and the compiler already has a FlashAttention-style kernel our harness leaves off. Check that setting before trusting any per-row attention price; it is a baseline fix, not a method.
- **Reopen if:** A compile with the compiler's own attention kernel still shows a per-row cost that grows with context.
- **Where:** `research/longctx_verify_20261208/README.md`, `research/longctx_verify_20261208/compiled_summary.json`, `research/longctx_verify_20261208/compiled.csv` · card [H25](cards/H25_long_context_tree_verification.md)

### A byte-light recurrent drafter: the bound (2026-12-09, mixed)

- **Asked:** On a chip where DRAM bytes are the cost, what could a small recurrent drafter gain over DFlash?
- **Did:** Priced drafters by bytes and multiply-adds at 24 rows. NF4, 32 GB/s, Voyager db08440, 80-prompt replay yields. Tier: bound on a projection; nothing trained.
- **Found:** A free drafter gives +19.28% tokens/s at DFlash's acceptance. A byte-light design gives +13.81% at equal acceptance and +25.19% with 10% more accepted tokens.
- **Takeaway:** Cheaper drafting alone cannot reach the bar; a drafter that is both small and path-aware could. Whether a small one drafts well enough is unmeasured and is the question worth paying for.
- **Reopen if:** Already open: the training pilot on card H27.
- **Where:** `research/onchip_drafter_20261209/README.md` · card [H27](cards/H27_byte_light_recurrent_drafter.md)

### Coupling DFlash's slots by optimal transport (2026-12-09, negative)

- **Asked:** Does a path prior work better if it keeps DFlash's slot probabilities exact?
- **Did:** Sinkhorn coupling of neighbouring slots on the saved NF4 lists, 80 prompts, weight out of fold. Oracle replay.
- **Found:** -0.24% tokens per round against the published prior at 24 rows (-1.16% to +0.72%).
- **Takeaway:** The normalisation of the prior does not matter. Better selection needs information the counts do not hold.
- **Reopen if:** A far stronger prior than bigram counts is available for the coupling.
- **Where:** `research/coupled_draft_20261209/README.md` · card [H26](cards/H26_coupled_draft_trees.md)

### The checker's smoke test: the job works, and one-pass reading is not the target that wrote the answers (2026-12-11, infrastructure)

- **Asked:** Does the job that records, trains and scores the one-read checker work end to end, and what would the run cost?
- **Did:** One Modal A100-80GB for 109 seconds, about $0.10: the 4-bit target read 8 saved answers of card H06 after their re-derived questions, two tiny checkers were trained, and each scored the saved guesses of old prompts 81 and 82. NF4 target and drafter, simulated. Measured on the job itself; no number here is about the checker.
- **Found:** The questions belong to the answers (the 4-bit target follows 90% of an answer's tokens at the median). The drafter's first choice came back as saved in all 3,636 slots; the 16 best came back in the saved order in 14.4% of slots, which ties in bfloat16 scores most likely explain (96.1% of those slots have one among the 17 best). Reading a text in one pass, the 4-bit target agrees with the token-by-token target on only 86.9% and 92.4% of tokens. Start-up, recording and scoring would take 27.5 minutes ($1.35) for 2,500 answers.
- **Takeaway:** The job works. A 4-bit target read in one pass is a different labeller from the one that writes token by token, by about one token in ten, the same sensitivity to how a pass is laid out that cards H01 and H15 found. Anything that records training data from the 4-bit target in one pass (card H33 plans to) inherits that. Recording costs half what was budgeted, so twice the text fits the money.
- **Reopen if:** Not applicable. Next is the owner's yes to the run (about $2 to $4.30 by how much text is read), then the laptop replay that reads card H35's kill rule.
- **Where:** `research/one_read_checker_20261211/README.md`, `research/one_read_checker_20261211/smoke.json`, `research/one_read_checker_20261211/pace.json` · card [H35](cards/H35_one_read_checker.md)

### A small checker in the 1B helper's place: the bound, and the code for the test (2026-12-11, infrastructure)

- **Asked:** What would a cheap trained reader be worth in the 1B helper's place, now that the 1B's price is compiled, and what would testing one take?
- **Did:** Arithmetic on the saved replays of the old 80 prompts with the 1B's compiled 34.2 ms taken out and c ms a round put in (`bound.py`; at the 1B's own price it returns `rescore.json` again). Wrote the checker, its recording, training and scoring steps, the Modal job and the laptop replay; exercised them on random numbers and a toy target. Nothing trained, replayed, compiled or sent to Modal. NF4 target, 32 GB/s; a projection of a hypothetical, on development prompts.
- **Found:** A checker as good as the 1B and free would read +36.49% tokens/s over today's 24 rows (+34.49 to +38.43), losing 0.67 points for each ms it takes; one that ranked as well and suggested nothing, +29.18%. Reaching +20% takes 35.5% of the 1B's help if the checker is free and 47.1% at 5 ms. The checker's own time is not priced: it needs a compile.
- **Takeaway:** The room over the bar is large, so the open question is only how much of the 1B's help a one-layer reader keeps. Card H35 now carries a prediction (40% that it passes) and a kill rule read with the checker charged no time: under the champion with the 1B, +16.79%, the card closes without a compile.
- **Reopen if:** Not applicable: nothing is closed. Next is the owner's yes to a smoke test (my estimate $0.30), then one run (my estimate $4 to $5).
- **Where:** `research/one_read_checker_20261211/README.md`, `research/one_read_checker_20261211/bound.json` · card [H35](cards/H35_one_read_checker.md)

### A TreeGraft-style baseline on the tree picker's bench (2026-12-11, positive)

- **Asked:** TreeGraft, found by the survey of 2026-12-11, publishes the champion's mechanism: a stronger model rescores a cheaper drafter's guesses and adds its own to one tree. What are its two differences, its rule for building the tree and its call pattern, worth on our drafter, our saved 1B scores and our prices?
- **Did:** Added `Grafted` to `pickers.py`: where the 1B read a branch its chances replace the drafter's and its own top tokens join, elsewhere the drafter's chances stand, guesses ranked by path chance with no trained judge, nothing fitted. Replayed it with the 1B's top 10 and top 4 joining, stops chosen out of fold, paired with the champion's saved results; then priced the same tokens with TreeGraft's 5 middle-model calls a round, each at the compiled 1-row price (a lower bound). A second adaptation, also replayed, lets only branches the 1B read grow, so DFlash's branch-blind chances never rank a guess. NF4 target, 32 GB/s, 80 MT-Bench first turns. Oracle-replay tokens with compiled passes: a projection, on development prompts. Prediction written first.
- **Found:** With one 1B pass a round, TreeGraft's rule gains +2.98% tokens/s over today's 24 rows, 11.83 points under the champion (interval -15.41 to -8.75); the top-10 and top-4 arms tie. The second adaptation gains +6.69%, still 8.65 points under the champion (-10.97 to -6.56). With TreeGraft's call pattern every version reads below -20% at 256 slots (-23.63% for the first).
- **Takeaway:** The mechanism is TreeGraft's, but on this chip what makes it pay is ours: the trained judge that mixes the 1B with the drafter and word pairs, and reading every guess in one pass. A paper can claim those two, with this table, as long as it cites TreeGraft for the mechanism. Even the fairer adaptation leaves the judge worth about 9 points over the 1B's chances alone. TreeGraft's learned scheduler is not modelled, and its cheap drafter is an n-gram table where ours is DFlash.
- **Where:** `research/tree_picker_20261209/treegraft.py`, `research/tree_picker_20261209/treegraft.json`, `research/tree_picker_20261209/treegraft_read.json`, `research/tree_picker_20261209/NOTES.md` · card [H39](cards/H39_the_chooser_also_suggests.md) · paper record `lab/papers/treegraft-adaptive-multi-drafter-graftin.md`

### The fresh prompts scored again under corrected scoring (2026-12-11, mixed)

- **Asked:** What do the pickers read on the fresh prompts once the 1B's time is compiled and the last round is charged evenly, and with what interval?
- **Did:** One Modal CPU job replayed the first look's saved guesses and 1B scores for the 160 fresh prompts of card H02 under the scoring of 2026-12-11, and added today's tree with the size rule. Pickers and settings unchanged. NF4 target, 32 GB/s. Oracle-replay tokens with compiled passes: a projection. It is card H39's second look at the locked half, so validation tier. Prediction written first.
- **Found:** Locked half: champion +17.54% tokens/s over today's 24 rows (+14.72 to +20.21), tiny judge alone +12.91% (+11.55 to +14.40), today's tree with the size rule -0.65%. Open half: champion +19.01%. On locked summaries the champion gains +2.22% where the tiny judge alone gains +12.07%.
- **Takeaway:** The corrected figures hold on fresh prompts as on the old ones: about +17.5% with the 1B helper and +13% without, under the +20% bar, against a baseline that sizing does not improve. The 1B is worth its time on chat and arithmetic and costs more than it gives on summaries, so asking it only where it helps is a live idea.
- **Reopen if:** A cheaper reader is trained (card H35), or a rule for when to ask the 1B is developed on the open half.
- **Where:** `research/tree_picker_20261209/README.md`, `research/tree_picker_20261209/fresh_look_H39_look2.json` · card [H39](cards/H39_the_chooser_also_suggests.md)

### The old prompts scored again under corrected scoring (2026-12-11, mixed)

- **Asked:** What do the pickers read on the old 80 prompts once the 1B's time is compiled, the last round is charged evenly, and today's tree gets the same size rule?
- **Did:** Put the compiled 1B price into `lab/price.py`, fixed the last-round charge in the bench, and replayed today's tree, the tiny judge, the 1B that only ranks and the champion, with every tree-size setting chosen out of fold. NF4 target, 32 GB/s, 80 MT-Bench first turns, three seeds. Oracle-replay tokens with compiled passes: a projection, on development prompts. Prediction written first.
- **Found:** Champion +16.79% tokens/s over today's 24 rows (+15.10 to +18.46); tiny judge alone +10.98% (+9.80 to +12.18); the 1B that only ranks +10.14% (+8.51 to +11.61). Today's tree with the size rule is 0.58% slower than at 24 rows.
- **Takeaway:** The fixed 24-row tree is the stronger baseline, so none of the gain is sizing alone. A 1B that only ranks does not pay over the tiny judge at its compiled price; it pays when its own guesses join the tree. The method stands at about +17%, under the bar, with a tiny judge worth about +11% to +13% by itself.
- **Reopen if:** A cheaper reader is trained (card H35), or the fresh prompts are scored again under this scoring.
- **Where:** `research/tree_picker_20261209/README.md`, `research/tree_picker_20261209/rescore.json` · cards [H39](cards/H39_the_chooser_also_suggests.md), [H37](cards/H37_how_small_can_a_chooser_be.md)

### A compiled price for the 1B helper (2026-12-10, mixed)

- **Asked:** What does the 1B's 64-row pass cost when it is compiled and not extrapolated, and does the picker still reach +20%?
- **Did:** Four one-layer compiles of Llama-3.2-1B on Voyager db08440, NF4 weights with INT6 inputs, 32 GB/s: one row and 64 rows, at 2,048 cache slots and at 256 slots with a 128-token prefix. Laptop, one at a time. Then re-priced the pooled gains of the saved replays. Compiled passes with oracle-replay tokens: a projection. Prediction written first.
- **Found:** 53.699 ms at 2,048 slots and 33.182 ms at 256, where the formula had charged 28.1; the control reproduces the saved 29.388 ms. With the log-softmax the locked fresh half reads +17.65%, the old 80 prompts +16.88% and the open half +19.14%. At 2,048 slots it reads +8.70%. The tiny judge alone is +13.16%.
- **Takeaway:** The picker is a real gain under the +20% bar. The 1B helper earns about 4.5 points over the tiny judge, and only when it is built with a short cache. A helper's time is taken from a compile from now on, never from a formula.
- **Reopen if:** The helper's price enters `lab/price.py` and the results are re-scored with intervals, or a cheaper reader is trained (card H35).
- **Where:** `research/tree_picker_20261209/README.md`, `research/tree_picker_20261209/helper_compiled.json`, `research/tree_picker_20261209/h39_price.json` · card [H39](cards/H39_the_chooser_also_suggests.md)

### Audit of the tree picker result (2026-12-10, mixed)

- **Asked:** Does the fresh-prompt result, +20.78% on the locked half, stand up to independent checkers before it becomes a claim?
- **Did:** `/audit` with six lenses on research/tree_picker_20261209: agents with a clean context recomputed the numbers from the files and tried to refute the conclusion, and a second checker re-tested each objection. Read-only. Then arithmetic on the saved results at other prices for the 1B (`h39_price.py`).
- **Found:** 77 objections, 17 upheld, none dismissed; no headline number disagrees with its file. The 1B's 28.1 ms is not from `lab/price.py`: it assumes a 128-slot cache that no compile has. At the compiled 2,048 slots the formula gives 50.5 ms, and the champion reads +10.08% on the locked half, below the tiny judge alone at +13.16%. Work the charge leaves out takes the as-charged figure to between +19.83% and +20.10%.
- **Takeaway:** What stands is the tiny judge alone on fresh prompts and the 1B's 42.9% more tokens per round. Whether the 1B is worth its time is an open pricing question, so nothing goes into CLAIMS.md. The compile that settles it is the entry above.
- **Reopen if:** A compile of the 1B at 64 rows prices a short cache.
- **Where:** `research/tree_picker_20261209/README.md`, `research/tree_picker_20261209/h39_price.json` · card [H39](cards/H39_the_chooser_also_suggests.md)

### The tree picker on fresh prompts: one look (2026-12-10, positive)

- **Asked:** Does the picker that reads +19.99% on the worn 80 prompts hold on prompts that no choice has seen?
- **Did:** Committed the code and a prediction, then one Modal job scored the frozen pickers on the 160 fresh prompts of card H02, fitted on the old 80 only, against today's 24-row decoder on the same prompts. NF4 target, 32 GB/s. Oracle replay; the 1B's time is an estimate. One look at the locked half.
- **Found:** Locked half, 80 prompts: 6.647 tokens per round against 4.651, +20.78% tokens/s (+17.89 to +23.51); the tiny judge alone +13.16%. Open half +22.31%. By source on the locked half: chat questions +23.45%, arithmetic +44.07%, code +16.90%, summaries +5.19%. Without the arithmetic problems the locked half reads +18.42%. I had predicted +14% to +19%.
- **Takeaway:** The gain was not fitted to the old prompts: it holds, at the bar, on fresh ones. It depends on the task: the 1B helps most on short reasoning and hurts on summaries, where it cannot see the article. The audit that followed (the entry above) found the speed figure rests on an uncompiled price for the 1B: read that first.
- **Where:** `research/tree_picker_20261209/README.md`, `research/tree_picker_20261209/fresh_look_H39.json` · cards [H39](cards/H39_the_chooser_also_suggests.md), [H02](cards/H02_locked_evaluation_set.md)

### Fresh prompts collected (2026-12-10, infrastructure)

- **Asked:** Collect the fresh prompt set fixed the day before, without bringing any of it to the laptop.
- **Did:** Committed the split, ran a four-prompt smoke test, then one Modal A100-80GB run of the November collection tool with one new option. NF4/INT6 target, DFlash drafter, user-only prompts, 160 tokens.
- **Found:** 160 prompts and 22401 answer positions in 43 minutes, about $2.13 plus $0.17 for the smoke test. The target's own top 32 with log chances is saved at every position, which no earlier run had. The open half has 11174 answer tokens and the locked half 11227.
- **Takeaway:** There is now a test set nothing was tuned on. No tree has been built on it yet; the baseline has to be priced on it, and the locked half is looked at only by a Modal job, once per card.
- **Where:** `research/fresh_prompts_20261209/README.md`, `research/fresh_prompts_20261209/collect.json` · card [H02](cards/H02_locked_evaluation_set.md)

### Fresh prompts: sources and split fixed, collection priced (2026-12-09, infrastructure)

- **Asked:** Which prompts should test results tuned on the 80 MT-Bench first turns, and what does collecting them cost?
- **Did:** Chose four sources, checked them against the prompts and text already used, fixed the split by script, and wrote the Modal collection script. Cost projected from the November run's saved timings (NF4/INT6 target, A100-80GB). Nothing collected and nothing run.
- **Found:** 160 prompts, 80 open and 80 locked: 75 Vicuna-bench questions (5 of its 80 repeat MT-Bench ones and are dropped), 28 HumanEval, 28 SVAMP and 29 CNN/DailyMail. About 57 minutes and $2.80; the timeout caps it at $5.89.
- **Takeaway:** The picker that stands at the +20% bar is scored next on the locked half, once, by a Modal job. The open half replaces the worn 80 for development. The split goes into git before anything is generated.
- **Where:** `research/fresh_prompts_20261209/README.md`, `research/fresh_prompts_20261209/split.json` · card [H02](cards/H02_locked_evaluation_set.md)

### Tree size for the picker that also suggests (2026-12-09, positive)

- **Asked:** The picker of card H39 checks 49 rows a round under a size rule set for a 28-row tree. What does the right rule give?
- **Did:** Replayed it at six stop thresholds from 0.5% to 3%, three seeds; each fifth of the prompts used the threshold that was best on the other four fifths. NF4 target, 32 GB/s, 80 prompts, up to 64 rows. Oracle replay; the 1B's time is an estimate. Prediction written first.
- **Found:** Every fifth chose 2%: 6.1702 tokens per round, 85.4% acceptance per token, 32.6 rows a round, +19.99% tokens/s (+18.26 to +21.70), and +1.51% over the 1% rule (+0.63 to +2.31). At 0.5% the tree is 60.2 rows and the gain +16.12%. I had predicted +18.2% to +18.8%.
- **Takeaway:** The picker is at the +20% bar in replay with a tree of about 33 rows, not 64: a guess is worth a row only above roughly a 2% chance. These prompts have now served nine experiments, so the next step is fresh prompts, not another idea.
- **Where:** `research/tree_picker_20261209/README.md`, `research/tree_picker_20261209/h39_stop.json` · card [H39](cards/H39_the_chooser_also_suggests.md)

### The 1B chooser adds its own guesses (2026-12-09, positive)

- **Asked:** The drafter's top 16 lacks about 9 of every 100 tokens the best picker tries. Can the 1B's own favourite tokens fill that in?
- **Did:** One Modal A10 run (81 seconds, about $0.04) saved the squeezed 1B's 16 best tokens after each of the 63 guesses it reads. Replayed three arms with three seeds against the champion at the same tree size. NF4 target, 32 GB/s, 80 prompts, up to 64 rows. Oracle replay; the 1B's time is an estimate and its top-4 search is not priced. Prediction written first.
- **Found:** With its top 4 added and unread branches growing by the tiny judge: 6.4549 tokens per round, 86.2% acceptance per token, +18.21% tokens/s (+16.33 to +19.97), and +4.13% over the champion (+2.88 to +5.42). Suggestions alone give +16.24%, growth alone +14.91%. Where the drafter's top 16 lacks the right token, the 1B's top 4 holds it 86.8% of the time.
- **Takeaway:** The best lossless gain at the time, and still under the +20% bar (the entry above sets the tree size). With the 1B the list is no longer the limit; what it has read is, because it cannot score below a token it suggested itself. The tree now checks 49 rows a round under a size rule set for 28.
- **Where:** `research/tree_picker_20261209/README.md`, `research/tree_picker_20261209/h39.json` · card [H39](cards/H39_the_chooser_also_suggests.md)

### One home for the tree picker, and two more clues (2026-12-09, positive)

- **Asked:** Put everything on this idea in one place for an automatic loop, and push acceptance per token towards 88%.
- **Did:** Built research/tree_picker_20261209: one test bench that reproduces the earlier numbers, every picker, findings, ideas and loop instructions. Tried five free ideas. Oracle replay, 80 prompts, three training seeds for the two kept.
- **Found:** Clues from neighbouring slots and a tree size that varies by round give +11.18% tokens/s with no extra model. The squeezed 1B with a varying tree gives +13.52% and accepts 83.7% of the tokens it tries.
- **Takeaway:** The free clues are used up. Perfect picking from the drafter's top 16 is 87.7% acceptance, so going further takes a better list: the 1B's own guesses (card H39) or a retrained drafter.
- **Where:** `research/tree_picker_20261209/README.md` · cards [H34](cards/H34_branch_judge.md), [H37](cards/H37_how_small_can_a_chooser_be.md), [H39](cards/H39_the_chooser_also_suggests.md)

### Where right words are lost, and how far 80 prompts can be trusted (2026-12-09, mixed)

- **Asked:** The owner's questions: is the drafter's list or the picking the limit, is the test contaminated, and do small training and test sets matter?
- **Did:** Counted why rounds end for each system, looked for test answers inside the word-pair text, retrained on less data, and resampled the test prompts. Saved data.
- **Found:** Today 73.6% of rounds end on a right word that was listed and not picked, 12.7% on one missing from the top 32. Removing overlapping text moves the judge's gain from 9.77% to 9.54%. The word-pair text is still the bottleneck: 6.56% from 1,000 answers, 9.77% from 10,000.
- **Takeaway:** Picking is the limit now and the list is the limit later. Contamination is real and small. More word-pair text is the cheapest gain in sight; more prompts for the judge are not needed.
- **Where:** `research/branch_judge_20261209/README.md` · cards [H34](cards/H34_branch_judge.md), [H37](cards/H37_how_small_can_a_chooser_be.md)

### Calling the 1B chooser only when it should pay (2026-12-09, negative)

- **Asked:** Each call costs about 28 ms. Can the tiny judge's scores say which rounds deserve one?
- **Did:** Trained a small gate on what is known before a call and replayed it, five folds, against always and never calling. Oracle replay, 80 prompts.
- **Found:** +12.16% tokens/s against +12.76% for always calling. 49.3% of calls win nothing, and a gate that knew which would reach +21.12%.
- **Takeaway:** The prize is large but nothing at hand predicts it: the tiny judge does not know when it is wrong. A cheaper chooser, not a rarer one, is the way on.
- **Reopen if:** A signal appears that says before the call whether the tiny judge's tree will fail.
- **Where:** `research/branch_judge_20261209/README.md` · card [H37](cards/H37_how_small_can_a_chooser_be.md)

### Squeezing the 1B chooser: bits, layers, memory (2026-12-09, positive)

- **Asked:** How far can a model be compressed if it only has to choose, and does a squeezed one beat the tiny judge in speed?
- **Did:** Thirteen versions of Llama 3.2 1B, no training, scored the saved guesses (Modal A10), replayed and priced kernel by kernel. NF4 target, 32 GB/s. Oracle replay; the time is an estimate.
- **Found:** 4 bits and a memory of 128 words: 5.6059 tokens per round, 28.08 ms, +12.57% tokens/s (+10.92 to +14.13). Help kept: 91.2% at 4 bits, 46.6% at 3, none at 2; dropping layers breaks it.
- **Takeaway:** The best lossless gain so far. On this hardware a helper's cost is its memory of past words as much as its size, and a chooser hardly needs that memory.
- **Reopen if:** Already open on card H37.
- **Where:** `research/branch_judge_20261209/README.md` · card [H37](cards/H37_how_small_can_a_chooser_be.md)

### A 1B language model picks the tree branches (2026-12-09, mixed)

- **Asked:** How much could any small language model help pick branches, before building one?
- **Did:** Llama 3.2 1B (unquantized, Modal A10) scored 63 guesses a round on the 80 prompts; replayed with its scores and priced from its saved compile. Oracle replay, development tier; NF4 target, 32 GB/s.
- **Found:** 5.7083 tokens per round at 24 rows, +31.44% over DDTree and 21.67 points over the tiny judge. Its pass costs 29.39 ms for one row and more for many, so the best mix is +3.91% tokens/s.
- **Takeaway:** Knowing what the answer is about is worth far more than word counts, and it is the first thing here that could pass +20%. A checker that keeps three quarters of this help in about 9 ms would.
- **Reopen if:** Already open on card H34.
- **Where:** `research/branch_judge_20261209/README.md` · card [H34](cards/H34_branch_judge.md)

### A very small word model inside the branch judge (2026-12-09, negative)

- **Asked:** The owner's idea: can a really small model judge branches better than counting word pairs, or replace the table?
- **Did:** Trained a model that reads the last four words (64 numbers a word) on 10,000 saved answers, gave its scores to the judge and replayed. Same 80 prompts and folds. Oracle replay, development tier.
- **Found:** 0.14 points as an extra clue; -0.94 points in place of the word-pair table, which is still +8.55% tokens/s with no table.
- **Takeaway:** It learns what the counts already know, because both see only the last few words. A better picker has to know what the answer is about. If the table has no home on the chip, this model is the fallback.
- **Reopen if:** A small model that has read the whole conversation is available, or the word-pair table cannot be stored.
- **Where:** `research/branch_judge_20261209/README.md` · card [H34](cards/H34_branch_judge.md)

### The branch judge reads the text so far (2026-12-09, positive)

- **Asked:** Does showing the judge what the question and answer already say pick better branches?
- **Did:** Added eight columns to the judge (how often each candidate followed the previous words in the text so far) and replayed. Same 80 prompts, folds and prices. Oracle replay, development tier.
- **Found:** +9.77% tokens per round at 24 rows (+8.65 to +10.95), 1.61 points over the judge without it; +9.49% tokens/s, and +10.1% at 32 rows. Nothing is read ahead.
- **Takeaway:** The best lossless gain so far, about half the +20% bar. The text so far adds to the word-pair table and does not replace it.
- **Reopen if:** Already open on card H34.
- **Where:** `research/branch_judge_20261209/README.md` · card [H34](cards/H34_branch_judge.md)

### A tiny judge that picks tree branches (2026-12-09, positive)

- **Asked:** The owner's idea: can a tiny trained network pick better tree branches, by seeing whether the words go together?
- **Did:** Trained a 1,665-weight network on the drafter's scores and word-pair counts over the 80 saved NF4 answers, five folds by prompt, and replayed 24, 32 and 64 rows. Oracle replay, development tier; NF4, 32 GB/s, db08440.
- **Found:** +8.16% tokens per round at 24 rows (+7.06 to +9.22) and +7.89% tokens/s, 1.68 points over the word-pattern table; +12.6% at 64 rows. Without word pairs it is worth 0.0%.
- **Takeaway:** The best lossless gain at the time. Word pairs carry the signal and a small learned judge weighs it better than fixed constants. It is under half the +20% bar, and the lookup cost on the chip is assumed.
- **Reopen if:** Already open on card H34.
- **Where:** `research/branch_judge_20261209/README.md` · card [H34](cards/H34_branch_judge.md)

### How many draft-tree guesses make sense (2026-12-09, positive)

- **Asked:** The owner's hunch: only a few tree continuations make sense. Can word pairs tell the good from the bad?
- **Did:** Rebuilt every 24-row tree on the 80 saved NF4 prompts and checked each guess against 3.5 million words of the target's own text. Saved data; nothing trained.
- **Found:** 85.5% of guesses are wasted. 62.7% of those sit on a path with a word pair the target never wrote, against 31.0% of accepted ones.
- **Takeaway:** Word pairs carry real but noisy signal: a hard filter would throw away a third of the good guesses, so the case is for a small judge that weighs them.
- **Reopen if:** Already open on card H34.
- **Where:** `research/branch_judge_20261209/README.md` · card [H34](cards/H34_branch_judge.md)

### A thin block plus a previous-token head, priced (2026-12-09, mixed)

- **Asked:** After reading ReDrafter, is a purely recurrent drafter still the best byte-light design?
- **Did:** Read ReDrafter in full with a second reader, and priced a thinner DFlash block plus a rank-256 previous-token head from saved compiles. NF4, 32 GB/s, db08440. Bound; nothing trained.
- **Found:** Two layers plus the head cost 19.13 ms: +6.77% tokens/s at DFlash's acceptance, +17.45% at 10% more accepted tokens, -3.91% at 10% fewer. ReDrafter does not report its drafter's size. TreeFlash's published add-on would cost at least 12.65 ms here and need +6.49% tokens per round to break even; a rank-256 one costs 0.58 ms.
- **Takeaway:** The recurrent design is published and probably too weak at 24 rows. The thin hybrid is the better pilot, and rests on one published result (2-layer DSpark over 5-layer DFlash, chains).
- **Reopen if:** Already open on card H33.
- **Where:** `research/onchip_drafter_20261209/README.md` · cards [H33](cards/H33_thin_drafter_with_previous_word_add_on.md), [H27](cards/H27_byte_light_recurrent_drafter.md)

### The 4-bit checker against TriSpec's rule (2026-12-09, negative)

- **Asked:** Does passing near ties at a delayed check beat TriSpec's rule with a 4-bit proxy?
- **Did:** Replayed both on the same 65 prompts, prices and drafter at 32 GB/s, at the same share of words that differ from the original's, with plain alternation between the exact check and plain 4-bit as a floor. Two checks on the code: it reproduces the earlier replay, and a rewrite gives the same TriSpec numbers.
- **Found:** -2.03% (-7.55 to +3.58) against TriSpec's rule and -7.74% against alternation. Per logit the original gives up, +29.12% and +10.31%, but our rule is set by that logit.
- **Takeaway:** The near-tie dial is no better than running the 4-bit model for part of the text, so its earlier headline does not stand as a method. Compare any lossy dial with that alternation first.
- **Reopen if:** Graded answers show that near ties are far less harmful than other changed words.
- **Where:** `research/flip_rate_20261209/README.md` · card [H32](cards/H32_flip_rate_as_speed.md)

### 4-bit writes, the original model checks: measured flips (2026-12-09, positive)

- **Asked:** Does the checker's gain survive on the original model's own text, where corrections happen?
- **Did:** One A100 run of the 4-bit target (6-bit inputs) along 65 saved unquantized answers, one word at a time, then a replay with measured flips and draft lists. 32 GB/s, db08440. Replay on measured choices; memory for two models not charged.
- **Found:** 4-bit changes 7.8% of words. The checker gains +11.36% (+7.70 to +15.34) with the original model's output, and -6.9% at 64 GB/s. Exploratory: passing words the original rates within half a logit of its own gives +26.43% over an equally lenient rival, letting 3.67% of words through.
- **Takeaway:** Quantization, speculation and loose acceptance combine into one dial between 4-bit speed and the original's exact words, when memory is the bottleneck. Its exact end is modest; its lenient end passes +20% against that rival, but not against simpler ones (next test, above).
- **Reopen if:** See the entry above; card H32 is closed.
- **Where:** `research/flip_rate_20261209/README.md` · cards [H32](cards/H32_flip_rate_as_speed.md), [H09](cards/H09_acceptance_rule.md)

### Why drafts fail, unquantized against 4-bit, and predicting it (2026-12-09, mixed)

- **Asked:** What stops an accepted path at each precision, can 4-bit's changes be predicted, and does that help?
- **Did:** Classified every stop of the 24-row DFlash decoder on 80 saved prompts at both precisions; predicted flips on 48 prompts out of fold; replayed a 4-bit decoder checked by the unquantized model. NF4 and BF16, 32 GB/s, db08440. Oracle replay; the last part exploratory.
- **Found:** 21.23 failures per 100 tokens unquantized, 22.27 at 4 bits, in the same five kinds. The 4-bit margin predicts flips at 0.9167. Checking when risk is high gives -11.55%, but +14.57% (+8.55 to +20.82) with 6-bit inputs and a tree in the check.
- **Takeaway:** 4-bit adds no new kind of failure. Its errors are easy to predict but too common to fix cheaply, so a recipe with fewer flips is worth speed as well as accuracy.
- **Reopen if:** Followed up on card H32, now closed.
- **Where:** `research/acceptance_failures_20261209/README.md`, `research/acceptance_failures_20261209/report.html` · cards [H30](cards/H30_predict_four_bit_flips.md), [H32](cards/H32_flip_rate_as_speed.md)

### Four-arm accuracy test: the plan, and what saved scores already say (2026-12-09, infrastructure)

- **Asked:** What would it take to test whether 4-bit weights and loose acceptance lose quality on the same words?
- **Did:** Costed the four arms from saved harness timings, simulated the sample size, and computed the interaction from the judge scores already saved. Nothing was run.
- **Found:** One problem in all four arms takes 17.5 s. All 1,319 GSM8K problems cost $18.83 and leave 3.4 points either side. The saved scores give an interaction of -0.44 (-1.56 to +0.50) on 16 questions.
- **Takeaway:** Accuracy is too blunt to settle this cheaply, and the little evidence saved leans against it. Start with a sensitive measure on the saved answers.
- **Where:** `research/four_way_accuracy_20261209/README.md` · card [H29](cards/H29_four_way_accuracy.md)

### Loose acceptance: winning accuracy back, and reaching 64 rows (2026-12-09, mixed)

- **Asked:** Can spare rows win back the accuracy loose acceptance loses, and does loose acceptance make 64 rows pay?
- **Did:** Replayed a lossless "patch the rejected word and check the rest next round" scheme on saved NF4 DFlash lists (80 prompts, bound), and estimated a probability-ratio rule on the 32 prompts with saved target scores. Exploratory apart from the bound.
- **Found:** The patch scheme gives at most +9.23% tokens/s. From 24 to 64 rows, tokens rise 7.22% strict and 6.78% loose for 17.78% more time. 50.69% of changed words sit where the 4-bit target already differs from the unquantized one, against 10.66% of all words.
- **Takeaway:** Loose acceptance replaces extra rows; it does not make them pay. Its open question is whether its quality loss overlaps with quantization's.
- **Reopen if:** For the patch scheme, a source of text after the rejected word that is right far more often.
- **Where:** `research/accept_then_check_20261209/README.md` · cards [H28](cards/H28_accept_now_check_later.md), [H09](cards/H09_acceptance_rule.md)

### Does the drafter remember what quantization forgot? (2026-12-09, negative)

- **Asked:** Would letting the drafter break the quantized target's ties move the output back toward the unquantized model?
- **Did:** Counted swaps on saved NF4 traces of 48 prompts, crediting every possible rescue. Exploratory upper bound.
- **Found:** At most 0.38 points more agreement; where the targets differ the drafter sides with the quantized one 38.96% of the time and with its runner-up 28.69%.
- **Takeaway:** The drafter reads the quantized target's features and follows it, so it is not a memory of the original model.
- **Reopen if:** A drafter that does not read the quantized target's features is used.
- **Where:** `research/drafter_memory_20261209/README.md` · card [H09](cards/H09_acceptance_rule.md)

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

### What one token needs from the FFN, and what a pass of many rows needs (2026-12-01, negative)

- **Asked:** The FFN weights are half of a round. For each token, how much of each layer's FFN does the decision use, can that part be chosen before the weights are fetched, and is anything left to skip when twelve or more rows share one pass?
- **Did:** One A100 run on 8 validation and 24 test prompts, teacher-forced on the target's saved answers. The full target re-decoded each answer for the exact state; then 12-token windows ran a batch holding the unchanged model and 34 thinned variants, each compared with a control of the same shape. A second run measured how many neurons the rows of one pass need between them. Llama-3.1-8B-Instruct, NF4/INT6. Measured outputs; prices are projections at 32 GB/s with a per-neuron fetch that Sphinx does not have.
- **Found:** Keeping each token's most useful half of every FFN moves the output 1.15 times as far as re-evaluating the unchanged model does. But two rows need 71.04% of the neurons between them and twelve need 99.36%. Exact zeros from activation quantization let 16.9% of layer weights go unfetched for one row and 0.26% for twelve. No rule that chooses before the fetch comes close: the best at half is 3.68 times the re-evaluation divergence. The provisional schedule loses under every rule (-17.24% on test for the best).
- **Takeaway:** For this target the model's work is unevenly spread for a token and nearly even across a pass: twelve rows' best halves cover 99.36% of the neurons. Per-token neuron sparsity and speculation compete for the same weight stream, and on the balanced reference it is sharing the stream that pays. Do not look for target savings in which neurons to fetch while verification carries a tree, unless a trained selector beats the oracle-union bound (only training-free rules were tried). (Wording corrected after an independent audit, 2026-12-01.)
- **Reopen if:** Rows of a pass can be given different weights, or verification is done with four rows or fewer and a selector reaches the per-token oracle.
- **Where:** `research/weight_sparse_verify_20261201/README.md`, `research/weight_sparse_verify_20261201/summary.json` · cards [H13](cards/H13_weight_sparse_provisional_verification.md), [H15](cards/H15_thin_within_packing_noise.md) · CLAIMS.md A16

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

### Skipping or shrinking the drafter pass: forecast rows, reuse, and a frequency shortlist (2026-12-01, negative)

- **Asked:** Drafting is 16% of a round. Can spare verifier rows supply the next draft, can the previous block's leftover positions stand in for a new drafter pass, or can the drafter score a shortlist of tokens instead of the whole 128k-entry output head?
- **Did:** Three offline replays of the saved NF4 top-32 lists, 80 prompts, 24-row trees, with the ordinary decoder scored in the same script and each variant priced through lab/price.py. Llama-3.1-8B-Instruct with DFlash, NF4/INT6, 32 GB/s. Oracle replay for tokens, projection for prices.
- **Found:** A round ends at one of the 3 likeliest (end node, correction token) pairs only 5.6% of the time, and at one of 24 only 31.3%, so forecast rows cost more rows than the drafts they save. A tree built from the previous block's leftover positions commits 1.693 tokens against the 3.641 it needs, and no confidence gate found a gain out of fold. A shortlist of the 16,000 tokens most frequent in other prompts' lists, plus the tokens already committed, changes tokens per round by -9.42%, a larger loss than the head time it saves.
- **Takeaway:** A tree built from an old block's leftover slots, reused until the block runs out, commits about 1.7 tokens a round, the free correction token included, against 4.3 for a fresh pass. With only one correction token missing (the first reuse) it is 1.969 tokens. That counts against preparing the next draft before the correction token is known: forecast rows fail on coverage and reuse on this number, while overlapped drafting from a guessed anchor (PEARL and SSD in the ledger) was not tested. A token missing from a shortlist ends the round, so a table counted from 64 prompts' lists has to keep nearly every token the target might emit. (Wording corrected after an independent audit, 2026-12-01.)
- **Reopen if:** A source of the correction token exists before verification ends, or a shortlist is built per slot from that slot's own state instead of from frequency.
- **Where:** `research/draft_economy_20261201/README.md`, `research/draft_economy_20261201/replays.json` · card [H10](cards/H10_cheaper_drafting.md)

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
