# Research log, part 3: history (earlier cost bases and models)

Work from July to October 2026, on cost models and sometimes models that were later replaced (CLAIMS.md section E). **Quote no number from this file.** Each entry says which direction survives. The family numbers E01 to E49 are those of the [October experiment ledger](../deliverables/research_map_20261027/experiment_ledger.md), which holds the full detail.

## July and August: Vicuna-7B, Medusa and the first compiler

### From-scratch decoders checked against Hugging Face and plain greedy output (2026-07-23, infrastructure)

- **Asked:** Do the repo's hand-written decoders produce the same tokens as Hugging Face assisted generation and as plain greedy decoding?
- **Did:** On 2026-05-12 the hand-written draft-model decoder was compared step by step with Hugging Face assisted generation: in greedy mode on two tiny GPT-2 … *Era:* august.
- **Found:** In greedy mode the hand-written draft-model decoder matched Hugging Face on all 6 steps of the Llama test. Greedy Medusa wrote the same text as plain greedy decoding while using 17 verification steps for 32 tokens.
- **Takeaway:** The step logic of the chain and Medusa decoders is settled, so do not re-derive it, and keep the rule that decoders make raw forward passes only.
- **Where:** `run_logs/archive`, `README.md` · family E01

### Medusa tokens per step at tree sizes 4 to 64, greedy and typical (2026-08-05, mixed)

- **Asked:** How many tokens does Medusa commit per verification step as its tree grows from 4 to 64 nodes, under greedy acceptance and under …
- **Did:** Ran the repo's Medusa decoder with the public Medusa-1 heads at tree sizes 4, 8, 16, 32 and 64 on a rented A10G GPU, once with greedy acceptance … *Era:* august.
- **Found:** Greedy tokens per step rose from 1.74 at the smallest tree to 2.40 at the largest. Typical acceptance gave 2.58 at the largest tree, and a judge model scored its text 7.400 against 6.963 for the plain baseline, a gap inside the error bars.
- **Takeaway:** Two directions survive. Growing a tree of head guesses gives sharply diminishing returns, so drafter quality matters more than tree size.
- **Reopen if:** Medusa-style heads are worth another look only if heads are trained for the current target; the public heads used here fit …
- **Where:** `run_logs/modal/gpu_suite_limit20`, `docs/voyager_medusa_results_2026-08-12.md` · family E02

### Early compiler sweeps of verification cost against tree width (2026-07-30, mixed)

- **Asked:** How does the compiler's cost for one verification step grow with the number of tree rows, and where does a step stop being nearly …
- **Did:** Compiled one decoder layer plus the output head of Vicuna-7B with four-bit weights for 1 to 128 rows on 2026-07-30. *Era:* august.
- **Found:** On the July compile of one decoder layer plus the output head, a verification step cost 5.888 ms for a single row, 6.671 ms for 64 rows and 12.462 ms for 128 rows.
- **Takeaway:** The shape survives: extra rows are cheap until the tree fills the 64-row array and expensive beyond it (the November study research/sd_sensitivity_20261128 still finds a cliff at 64 rows).
- **Reopen if:** No reason to rerun. For any tree-width cost question use the calibrated compiles in research/fig2_sphinx_calibrated_20261103.
- **Where:** `voyager_out/m1_quick`, `docs/voyager_medusa_results_2026-08-12.md` · family E03

### Medusa speedup once the five heads are compiled and charged (2026-08-12, mixed)

- **Asked:** What is Medusa's projected speedup once all five proposal heads are charged, and do cheaper heads (one position only, or two-bit …
- **Did:** Compiled the five-head stack at 1 to 64 positions with four-bit weights and at 1 and 64 positions with two-bit weights, extrapolated the target from … *Era:* august.
- **Found:** With all five heads charged, greedy Medusa peaks at 1.872x with a 32-node tree, down from the earlier target-only estimate of about 2.1x. Running the heads only at the selected position lifts that to just 1.881x.
- **Takeaway:** Two lessons survive: proposal heads must be charged, and fewer weight bits buy no speed unless the hardware computes natively at that precision.
- **Reopen if:** Two-bit drafter weights are worth retrying only if the compiler maps them to native low-bit arithmetic instead of converting them …
- **Where:** `voyager_out/milestone3_64gbs_current`, `docs/voyager_medusa_results_2026-08-12.md` · family E04

### Full-model BF16 Vicuna decode cost and Medusa heads at one position (2026-08-13, infrastructure)

- **Asked:** What does one plain decode step of the whole Vicuna-7B cost at full precision on the corrected hardware mapping, and what do the …
- **Did:** Compiled all 32 layers for one plain token, compiled the five-head stack at one position, and priced tree verification at nine tree sizes from 1 to … *Era:* august.
- **Found:** A plain full-precision decode step of the whole model costs 219.623 ms, and the five heads at one position add 23.788 ms at every tree size. Verifying a 64-node tree costs 244.709 ms and a 128-node tree 334.613 ms.
- **Takeaway:** These are the baselines behind the full-precision Vicuna speedups of August (E06, E08 and E09; the chain comparison in E07 used its own nearly identical estimate). They show that tree rows were cheap up to the array width at full precision.
- **Where:** `voyager_out/medusa_p1_bf16_sweep_ctx512_20260813-231923`, `voyager_out/vicuna_bf16_decode_ctx512_20260813-220519/summary.md` · family E05

### Quantized against full-precision Medusa step cost at selected tree sizes (2026-08-13, mixed)

- **Asked:** How much do the plain step and the Medusa tree step shrink when the target and heads use the Sphinx four-bit format instead of …
- **Did:** Compiled one- and two-layer quantized target probes at nine tree sizes from 1 to 128 and extrapolated them to 32 layers, compiled the quantized heads … *Era:* august.
- **Found:** Quantization cuts the plain step to 74.003 ms, a 2.968x gain over full precision, and the heads to 6.281 ms.
- **Takeaway:** Direction that survives: quantizing the target makes the plain step much cheaper but shrinks a tree step far less, so the gain from speculation falls when the target is quantized at this memory bandwidth.
- **Reopen if:** No reason to reopen on this basis.
- **Where:** `voyager_out/sphinx_quantized_selected_comparison_ctx512_20260813-235547`, `voyager_out/sphinx_quantized_selected_comparison_ctx512_20260813-235830/summary.md` · family E06

### Draft-model speculative decoding projected on Sphinx for two model pairs (2026-08-14, mixed)

- **Asked:** What speedup does ordinary draft-model speculative decoding (a small model drafts a chain of tokens, the target checks them in …
- **Did:** Measured greedy acceptance with five-token drafts on a GPU and joined it with compiled target and drafter costs extrapolated from one- and two-layer … *Era:* august.
- **Found:** With five-token drafts, the Vicuna pair committed 2.51 tokens per step and projected to 2.214x at full precision and 1.328x quantized. The Llama pair committed 4.80 tokens per step and projected to 2.606x and 1.740x.
- **Takeaway:** Direction that survives: in the four-bit format at this bandwidth a verification step with two or more rows cost far more than a plain step, and that penalty, not the drafter, took almost all of the lost gain.
- **Reopen if:** Already redone on later bases with other drafters and targets (ledger families E12 to E18 and E22 to E24).
- **Where:** `run_logs/modal/gpu_suite_limit20_llama31`, `docs/llama_assisted_sphinx_results.md` · family E07

### Official EAGLE-1 on Vicuna: acceptance and Sphinx cost projection (2026-08-16, mixed)

- **Asked:** How many tokens per step does EAGLE-1 commit on Vicuna-7B when run from the official code, and what speedup does that project to …
- **Did:** Ran the official EAGLE-1 code (pinned commit) on a GPU, compared its text with the repo's own EAGLE-1 decoder, and joined the official acceptance … *Era:* august.
- **Found:** The official code committed 3.609 tokens per step, projecting to 2.630x at full precision and 1.563x quantized.
- **Takeaway:** Check any drafter against its official code before trusting an acceptance number: the repo's EAGLE-1 decoder passed its own smoke tests and still failed to reproduce the official run.
- **Reopen if:** Not worth reopening: EAGLE-3 replaced EAGLE-1.
- **Where:** `run_logs/modal/followups_20260816`, `docs/eagle1_sphinx_results.md` · family E08

### Official Medusa-2 and EAGLE-3 acceptance with Sphinx cost projections (2026-08-16, positive)

- **Asked:** How do the official Medusa-2 and EAGLE-3 checkpoints compare with the earlier methods once their measured acceptance is joined …
- **Did:** Ran the official Medusa-2 code (jointly trained Vicuna-7B-v1.5, 64-node tree) and the official EAGLE-3 code (Llama-3.1-8B-Instruct, 60-node tree) on … *Era:* august.
- **Found:** The jointly trained Medusa checkpoint committed 2.889 tokens per step and projected to 2.36x at full precision and 1.39x quantized.
- **Takeaway:** Direction that survives: EAGLE-3, a trained tree drafter that reads the target's hidden features, gave the highest acceptance and projections of August and became the tree baseline for later work.
- **Caveat:** Main caveat: the outputs equalled sequential greedy text on only 27 of 40 turns for EAGLE-3 and 24 of 40 for Medusa-2, so these …
- **Where:** `run_logs/modal/followups_20260816`, `docs/eagle1_sphinx_results.md` · family E09

### Recompiling the August best points on a newer compiler revision (2026-08-31, infrastructure)

- **Asked:** Do the two best August projections change when the same points are recompiled on the updated compiler?
- **Did:** Recompiled the quantized target, chain drafter and EAGLE-3 drafter points behind the two leading projections on compiler commit 4c6579f, reused the … *Era:* august.
- **Found:** On the newer compiler the chain projection changed by -0.04% (25.249 to 25.238 tokens per second) and the EAGLE tree projection by +0.58% (28.209 to 28.374).
- **Takeaway:** A compiler update of 70 commits barely moved the two leading projections, so those results were not artifacts of one compiler revision.
- **Where:** `voyager_out/compiler_recheck_4c6579f`, `voyager_out/recompile_best_4c6579f/README.md` · family E10

### Where the compiler counts key-value cache traffic as context grows (2026-08-31, infrastructure)

- **Asked:** Does the compiler's cost model charge for key-value cache traffic as the context grows, given that its key-value column reads …
- **Did:** Compiled one decoder layer plus the final norm and output head at three context lengths (128, 1024 and 2048 tokens), three verification widths (1, 6 … *Era:* august.
- **Found:** The key-value traffic column reads 0 at all 18 compiled points, yet the weight-traffic column grows with context by exactly the size of one layer's keys and values: 4,096 bytes per token in the sixteen-bit graph and 1,568 in the quantized graph.
- **Takeaway:** A zero in the compiler's key-value column does not mean the traffic is free or missing: here it was charged under weights, and a November drafter compile reports it under activations (research/dflash_tree_replay_20261112/README.md), so check where it is …
- **Where:** `voyager_out/compiler_campaign_20260831/02_kv_context/summary.md`, `voyager_out/compiler_campaign_20260831/02_kv_context/context_sweep.csv` · family E11

### Small off-the-shelf drafters for Llama-2-7B chain speculative decoding (2026-09-01, mixed)

- **Asked:** Which small off-the-shelf drafter gives the fastest chain speculative decoding for Llama-2-7B?
- **Did:** Ran greedy chain speculative decoding on a GPU with three drafters (AMD-Llama-135M, JackFram llama-160m, JackFram llama-68m) at draft lengths 3, 5 … *Era:* august.
- **Found:** At draft length eight the AMD drafter commits 5.049 tokens per target step, which projects to a 2.534x speedup with four-bit weights and 4.285x with sixteen-bit weights.
- **Takeaway:** Direction only: a drafter is judged by tokens accepted per unit of cost, so the cheapest drafter lost, and on this 64 GB/s basis four-bit verification of several positions already cost far more than a plain step.
- **Reopen if:** Only if a Llama-2-class target with a separate small drafter returns to scope.
- **Where:** `run_logs/modal/gpu_suite_limit5_llama2_amd135`, `docs/llama2_draft_sweep_results_2026-09-01.md` · family E12

### Longer drafts and repeated-text lookup for Llama-2-7B (2026-09-02, mixed)

- **Asked:** How far can longer drafts, an adaptive draft length and lookup of repeated text push chain speculative decoding on Llama-2-7B?
- **Did:** Extended the E12 sweep to draft lengths up to 20, one adaptive length, lookup of repeated text on its own, and lookup with a drafter fallback: 26 … *Era:* august.
- **Found:** The best screened method pairs a lookup of repeated text (up to sixty-four tokens) with the AMD drafter at draft length fourteen: 8.245 tokens per target step and a projected 3.854x speedup, 53.2 tokens per second, with four-bit weights.
- **Takeaway:** Lookup of repeated text adds tokens at no drafter cost, but this gain rested on repetitive base-model answers and on a cost model that left out the drafter's cache catch-up, so treat it as unproven and do not quote it.
- **Reopen if:** Retry only on text with long repeats (code edits, answers that copy a document) and with the drafter's cache catch-up priced.
- **Where:** `voyager_out/llama2_draft_sweep_ctx512_20260901/target_proxy`, `docs/llama2_throughput_breadth_results_2026-09-02.md` · family E13

### Drafter choices for the base Llama-3.1-8B target (2026-09-04, negative)

- **Asked:** Is there a better conventional drafter than Llama-3.2-1B for the base Llama-3.1-8B target?
- **Did:** Gated six drafters on one question at draft length 8, then compared Llama-3.2-1B (draft lengths 5 to 32, reused from an August sweep) with … *Era:* august.
- **Found:** The one-billion-parameter drafter stays best: 25.98 tokens per second at draft length twelve with four-bit weights (1.791x over plain decoding) and 10.17 at draft length five with sixteen-bit weights (2.530x).
- **Takeaway:** A bigger drafter does not pay here: the three-billion drafter bought few extra tokens for far more weight traffic, and the public small drafters were unusable.
- **Reopen if:** A small drafter distilled against the quantized target would be a new test.
- **Where:** `docs/llama31_draft_breadth_results_2026-09-04.md`, `voyager_out/llama31_draft_breadth_ctx512_20260904/comparison.json` · family E14

### Drafter and draft length for the Llama-3.1-8B-Instruct target (2026-09-04, positive)

- **Asked:** Which conventional drafter and draft length are best for the Llama-3.1-8B-Instruct target?
- **Did:** Gated three drafters on one question, swept the Instruct 1B drafter over seven draft lengths (3 to 16) on five questions, and bounded the 3B-Instruct … *Era:* august.
- **Found:** The Instruct-tuned one-billion-parameter drafter is best. Draft length five gives 19.42 tokens per second with four-bit weights (1.339x over plain decoding); draft length four gives 8.08 with sixteen-bit weights (2.009x).
- **Takeaway:** For the Instruct target use the Instruct-tuned drafter and short drafts; chain speculative decoding is then a modest baseline, weakest with four-bit weights.
- **Caveat:** Caveat: five writing questions (about 3,000 output tokens per run), FP16 acceptance, and outputs that are not bit-identical …
- **Where:** `docs/llama31_instruct_draft_breadth_results_2026-09-04.md`, `voyager_out/llama31_instruct_draft_breadth_ctx512_20260904/comparison.json` · CLAIMS.md A3 · family E15

## September: Llama models and compiler snapshot 67a0e907

### Audit of acceptance after native quantization and a two-bit cache (2026-09-07, mixed)

- **Asked:** Do the earlier throughput tables still describe the system once target and drafter are quantized natively and the key-value cache …
- **Did:** Reviewed the saved results and code, compared the new quantized replays with the older FP16 runs, and replayed the existing prompt-lookup drafter … *Era:* september.
- **Found:** With the four-bit target and a two-bit key-value cache, the saved drafter replays commit 6.684 tokens per verification for pair A (6.275 in the older floating-point run) and 6.132 for pair B (7.250 before); the setups differ in more than precision …
- **Takeaway:** Acceptance has to be measured against the quantized target and joined only with costs from the same system, and a replay against a saved one-token-at-a-time target does not prove that batched verification returns the same tokens; both points still stand, and …
- **Reopen if:** The batched-versus-sequential question reopens as soon as a live quantized verifier exists to compare against.
- **Where:** `run_logs/modal/quantized_standard_sd_20260907/quantized_standard_sd`, `docs/repo_review_throughput_2026-09-07.md` · family E16

### Matched search over drafter, drafter precision and draft-length policy for chains (2026-09-07, mixed)

- **Asked:** With acceptance measured against the quantized target and all costs from one compiler, which drafter, drafter precision and …
- **Did:** Measured drafter agreement on saved quantized target text for ten drafter-and-precision configurations, then scored 302 draft-length policies on each … *Era:* september.
- **Found:** The policies chosen on the tuning questions were, for pair A, the larger JackFram drafter with six-bit activations and an add-two-subtract-one length controller (35.32 tokens per second over all five questions) and, for pair B, the …
- **Takeaway:** Adaptive draft length and a change of drafter precision both moved the result, but the size of the gain swung with the questions: it vanished for the larger pair on the two held-out questions and was present again on five fresh mixed questions the next day …
- **Reopen if:** Partly done already: the frozen policies were re-scored on five fresh questions of mixed type the next day (family E24 …
- **Where:** `run_logs/standard_sd_search_20260907`, `docs/standard_sd_search_results_2026-09-07.md` · family E17

### Trees of guesses from a conventional drafter versus a chain (2026-09-07, negative)

- **Asked:** Does verifying a small tree of drafter guesses beat a single chain when the drafter is a conventional small model?
- **Did:** Recorded the drafter's top eight tokens and the target token's rank at every position, then scored 2,139 tree shapes and controllers across three … *Era:* september.
- **Found:** No tree chosen on the tuning questions beat the chain on the held-out ones. Pair A's selected tree projects 34.15 tokens per second against 35.32 for the chain.
- **Takeaway:** With a conventional drafter a tree did not beat a well-tuned chain: broad trees spend verification rows on alternatives and limit the accepted depth, and even the narrow trees that came close lost a few percent on held-out questions.
- **Reopen if:** Only with a drafter that can supply side branches at little extra cost, or if fresh held-out questions show a win.
- **Where:** `run_logs/standard_sd_tree_search_20260907`, `docs/standard_sd_tree_search_results_2026-09-07.md` · family E18

### Efficiency audit: unused cache slots, hardware flags and wasted drafting (2026-09-07, mixed)

- **Asked:** Where is avoidable cost left in the compiled verifier and in the frozen chain policies?
- **Did:** Ran 14 local compiler probes that change one thing at a time (allocated attention span, vector width, buffer settings, cache precision) and … *Era:* september.
- **Found:** Shrinking the attention span from 2048 allocated cache slots to 1152 cuts a seventeen-position verification of the eight-billion-parameter base Llama target shape from 172.65 ms to 157.41 ms, and the saving grows with the number of positions …
- **Takeaway:** The compiled verifier pays for attention over every allocated cache slot, used or not, and trimming the span saved more as more rows were verified, so it lowers the price of a row, the quantity the November row-price study is about …
- **Reopen if:** Open now: compile attention spans sized to the live context on the calibrated compiler (a compile needs the owner's approval) and …
- **Where:** `docs/repo_efficiency_audit_2026-09-07.md`, `voyager_out/repo_efficiency_20260907/analysis.json` · family E19

### Stopping a chain draft when the drafter looks unsure (2026-09-07, positive)

- **Asked:** Can a rule that stops drafting when the drafter looks unsure recover the work wasted after the first wrong guess?
- **Did:** Collected the drafter's real continuation after every first wrong guess (34,816 drafter forwards), then scored 96 stopping policies per pair offline … *Era:* september.
- **Found:** A rule that stops drafting once the estimated chance of full acceptance falls too low projects 37.19 tokens per second against 35.32 for pair A and 18.49 against 16.56 for pair B, over all five questions.
- **Takeaway:** Stopping when the drafter becomes unsure recovers part of the work wasted after the first wrong guess, and a simple score-gap rule keeps part of that gain; shortening drafts just because the answer is long does the opposite.
- **Caveat:** Caveat: scored on the campaign's own held-out questions, not fresh ones, and batched quantized verification was never shown to …
- **Where:** `run_logs/standard_sd_stopping_20260907`, `docs/standard_sd_stopping_and_chip_plan_2026-09-07.md` · family E20

### EAGLE-3 tree size search and the live quantized verification check that failed (2026-09-07, mixed)

- **Asked:** Which EAGLE-3 tree size, depth and width give the most projected tokens per second on the quantized target, and does a live …
- **Did:** Replayed the official EAGLE-3 drafter against saved target tokens for 19 starting tree shapes, 22 neighbours, 6 switching controllers, 11 … *Era:* september.
- **Found:** A smaller 24-row tree projected +3.6% more tokens per second than the old default tree on all questions and +2.3% on the held-out half, with an interval that includes zero.
- **Takeaway:** A failed exact-match test does not by itself show a quantization fault: unquantized live tree runs also drift from sequential output about half the time, so exactness work needs a BF16 control and a test that separates that drift from the one proven …
- **Reopen if:** Reopen when a live tree decoder first reproduces sequential output in BF16, so that ordinary floating-point drift between a tree …
- **Where:** `run_logs/eagle3_search_20260907`, `docs/eagle3_search_results_2026-09-07.md` · CLAIMS.md B2 · family E21

### Fixed draft length sweep for the Qwama drafter on the legacy cost basis (2026-09-08, mixed)

- **Asked:** For a half-billion-parameter Qwama drafter with the base Llama-3.1-8B target, which fixed draft length gives the most projected …
- **Did:** Ran lossless greedy chain speculative decoding (the drafter proposes a fixed number of tokens, the target checks them in one pass) in FP16 on a GPU … *Era:* september.
- **Found:** Pooled over both question sets, the quantized projection peaked at 31.55 tokens per second at a draft length of 12, with nearby lengths almost level.
- **Takeaway:** What survives is the shape, not the level: throughput is nearly flat around the best draft length, and at 64 GB/s speculation multiplies a 4-bit target less than a BF16 one because checking a block costs nearly twice a plain step there (the November costs …
- **Reopen if:** Not worth rerunning on this basis.
- **Where:** `docs/qwama_llama31_k_sweep_results_2026-09-08.md`, `voyager_out/qwama_llama31_k_sweep_ctx512_20260908/comparison.json` · family E22

### Qwama chain speculative decoding with acceptance measured on the quantized drafter (2026-09-08, positive)

- **Asked:** On the same hardware and precision basis as the other chain drafters, how fast is Qwama once its acceptance is measured with the …
- **Did:** Ran the quantized Qwama drafter against the saved quantized target answers to record where they agree, replayed 302 draft-length policies over that … *Era:* september.
- **Found:** The frozen adaptive policy projected 17.20 tokens per second on writing (2.572x the plain rate) and 16.26 on the mixed set.
- **Takeaway:** Measure acceptance at the precision the drafter will really run at: on identical costs, agreement borrowed from the unquantized drafter overstated throughput by roughly a third to a half.
- **Caveat:** Main caveat: base model on ten turns per set, and the writing figure pools the three questions the policy was chosen on with the …
- **Where:** `docs/qwama_llama31_matched_standard_sd_results_2026-09-08.md`, `voyager_out/qwama_standard_sd_20260908/policy_search/qwama_mxnf4_attn_head_int6_quantized/all_policies.json` · family E23

### Frozen chain speculative decoding policies checked on a five-category question set (2026-09-08, mixed)

- **Asked:** Do chain speculative decoding policies tuned on five writing questions keep their projected speed on questions from five …
- **Did:** Collected quantized target answers and quantized-drafter agreement on five new MT-Bench questions, one per category, then replayed the policies … *Era:* september.
- **Found:** With policies frozen from the writing set, the JackFram pair on the older target fell from 33.39 to 28.67 tokens per second on the five-category set, and the one-billion Llama drafter pair on the newer target fell from 16.56 to 15.68 and reached …
- **Takeaway:** A rate tuned on one kind of prompt overstates what a mixed workload gets, and long repetitive answers inflate chain acceptance, so report a mixed set and look at the start of answers too.
- **Reopen if:** Worth repeating only with several questions per category, on the Instruct target and the calibrated costs; one question per …
- **Where:** `run_logs/standard_sd_search_20260908/diverse5`, `docs/standard_sd_diverse5_results_2026-09-08.md` · family E24

### Reference tables for fixed-length chain speculative decoding across four drafter pairs (2026-09-08, infrastructure)

- **Asked:** With every pair on the same hardware and precision basis, what does plain fixed-length chain speculative decoding give for each …
- **Did:** Re-tabulated the saved agreement records and compiled costs of the September 7 search into fixed-length tables for draft lengths 1 to 32, once with … *Era:* september.
- **Found:** With drafter and target at the same precision, the best fixed draft lengths projected 28.29 and 29.97 tokens per second for the JackFram and AMD drafters on the older target, and 16.35 and 14.66 for the Qwama and one-billion Llama drafters on the …
- **Takeaway:** Acceptance alone does not rank drafters: the cost of each draft step matters as much, so a cheaper drafter with lower acceptance can win. Use the tables for that pattern only; the rates are on base models and the September cost basis and must not be quoted.
- **Where:** `voyager_out/standard_sd_search_20260907/policy_search`, `docs/fixed_vanilla_sd_matrix_2026-09-08.md` · family E25

### Whether masked speculative values change committed quantized values, and two isolation fixes (2026-09-23, positive)

- **Asked:** Can speculative values that attention masks out still change the quantized committed values, and do two simple ways of isolating …
- **Did:** Ran the exported Voyager 6-bit quantizer on 256 small random tensors on CPU, appending sibling values of several sizes before quantizing along the … *Era:* september.
- **Found:** With scales shared across token positions, appending masked sibling values changed the committed values in 178 of 256 cases and the attention output in 177.
- **Takeaway:** Masking a speculative row after the scales are computed does not protect committed values; isolation has to happen before or inside quantization.
- **Caveat:** Main caveat: small tensors only.
- **Where:** `docs/sd_quant_hardware_research_notebook_2026-09-23.md`, `voyager_out/research_directions_20260923/experiments.json` · family E26

### Ceiling on the gain from removing draft caps at cache fold boundaries (2026-09-23, negative)

- **Asked:** How much faster would chain speculative decoding be if drafts did not have to be shortened near each 128-token fold of the …
- **Did:** Replayed saved quantized agreement for four drafter and target pairs with the boundary cap switched off, charging nothing for the verifier that would … *Era:* september.
- **Found:** Removing the cap would raise held-out projected throughput by 5.22% and 7.26% for the JackFram and AMD drafters on the older target and by 3.33% and 2.86% for the Qwama and one-billion Llama drafters on the newer target.
- **Takeaway:** Removing boundary stalls is a single-digit lever even before it is paid for, so it cannot carry a method on its own. Treat the figures as a rough ceiling from a small, already-used question subset on the September cost basis and do not quote them.
- **Reopen if:** Reopen if a design keeps a compressed key-value cache whose fold boundaries stall a much larger share of rounds than here (longer …
- **Where:** `docs/sd_quant_hardware_research_notebook_2026-09-23.md`, `voyager_out/research_directions_20260923/experiments.json` · family E27

### Restoring one drafter layer to higher activation precision, a small diagnostic (2026-09-23, mixed)

- **Asked:** If a small drafter runs with 4-bit activations, does restoring a single layer to 8-bit bring back its agreement with the target?
- **Did:** Ran 120 forward passes of the 160M drafter on CPU: 15 precision settings over 8 prompts, each fed the prompt and the first 64 saved target tokens … *Era:* september.
- **Found:** Held-out agreement with the target was 72.19% at full precision, 70.31% with eight-bit activations and 63.13% with four-bit activations.
- **Takeaway:** Activation precision in the drafter clearly matters, but single-layer repair was not shown to help: the two metrics disagree and five questions cannot settle it.
- **Reopen if:** Reopen with many more prompts, full draft rollouts in place of teacher forcing, and the hardware's own quantizer; compare against …
- **Where:** `docs/sd_quant_hardware_research_notebook_2026-09-23.md`, `voyager_out/research_directions_20260923/layer_summary.json` · family E28

### Switching drafter activations from four-bit to six-bit using saved traces (2026-09-23, positive)

- **Asked:** Does giving a quantized drafter 6-bit instead of 4-bit linear activations raise accepted tokens enough to matter, when the …
- **Did:** Paired saved agreement records for the two drafter precisions position by position, counted positions rescued and harmed, and compared projected … *Era:* september.
- **Found:** For the JackFram drafter the switch left the cost of a draft step almost unchanged (4.849807 to 4.851067 ms), rescued 271 positions against 92 harmed, and raised the held-out projection from 34.247 to 40.022 tokens per second.
- **Takeaway:** When two activation formats cost the same on the hardware, pick the one that accepts more; for the small drafters that was 6-bit activations. The effect depends on the drafter and was seen on a few already-used writing questions, so do not quote the rates.
- **Caveat:** Main caveat: chosen and scored on five writing questions that earlier screens had already used; the one-billion drafter went the …
- **Where:** `docs/sd_quant_hardware_research_notebook_2026-09-23.md`, `voyager_out/research_directions_20260923/experiments.json` · family E29

### Ideal roofline grid of best draft length across bandwidth, compute and bits (2026-09-23, positive)

- **Asked:** On an idealized cost model, how does the best chain draft length move with memory bandwidth, compute and weight bit width, and is …
- **Did:** Computed an ideal roofline, where each pass costs the larger of its weight-streaming time and its arithmetic time, for 48 combinations of weight … *Era:* september.
- **Found:** At one mid-range setting, raising memory bandwidth from 64 to 1024 GB/s cut the best draft length from 6 to 3. Plain decoding with no speculation won at 2 of the 48 grid points, both pairing the fastest memory with the smallest compute.
- **Takeaway:** How much speculation pays depends on the balance between memory bandwidth and compute, and it pays least when memory is fast relative to compute; the November compiled comparison also shows a smaller gain there.
- **Caveat:** Main caveat: idealized, with no attention, padding, scheduling or controller cost and with acceptance that does not change with …
- **Where:** `docs/sd_quant_hardware_research_notebook_2026-09-23.md`, `voyager_out/research_directions_20260923/experiments.json` · family E30

### Compiler sensitivity of verification time to bandwidth, array, vector width and buffering (2026-09-23, mixed)

- **Asked:** How much does the projected time of a verification pass change when one hardware resource is changed at a time?
- **Did:** Compiled seven schedules with the pinned Voyager compiler snapshot: a one-row pass (plain decoding of one token) and an eight-row pass (checking … *Era:* september.
- **Found:** A one-row decode pass projects to 76.905 ms and an eight-row verification pass to 144.855 ms, almost double.
- **Takeaway:** The direction survives on the calibrated November compiler: with 4-bit weights at 64 GB/s, checking several rows costs far more than decoding one row and extra memory bandwidth does not fix it, though at 32 GB/s the step is gone.
- **Reopen if:** Scratchpad size and array shape were probed only on a short eight-row pass that barely stressed them; test long contexts and …
- **Where:** `voyager_out/research_directions_20260923/compiler`, `docs/sd_quant_hardware_research_notebook_2026-09-23.md` · family E31

### Sharing quantization scales across tree branches: exact, but saves almost nothing (2026-09-23, negative)

- **Asked:** Can tree branches whose quantization scales happen to match share encoding work without changing any result, and how much work …
- **Did:** Ran all 12 layers of a 160M model on CPU for 14 small tree cases (14 candidate nodes each). *Era:* september.
- **Found:** Sharing done carefully gave outputs bit-for-bit equal to the canonical per-branch computation in all 14 cases, while a careless grouping by physical position changed 2 of 196 next-token choices.
- **Takeaway:** Do not pursue cross-branch scale sharing for speed, because an ordinary incremental encoder already captures nearly all of the saving; what survives is the rule it tested, that a branch's quantization scales must come only from tokens that branch can see.
- **Reopen if:** A workload where branch-by-branch incremental encoding is much weaker than it was here, or a routing format far smaller than one …
- **Where:** `docs/sd_quant_hardware_novelty_followup_2026-09-23.md`, `voyager_out/research_novelty_20260923/summary.json` · family E32

### Backup candidates from running the output head at two precisions (2026-09-23, negative)

- **Asked:** Does running the drafter's output head at two precisions give a better backup candidate than the ordinary second choice?
- **Did:** Ran one 4-bit drafter trunk and evaluated its output head with 8-bit and with 4-bit inputs; kept the 8-bit top token and chose a backup from the … *Era:* september.
- **Found:** No gain on 896 held-out positions per drafter. For the JackFram drafter the tuning questions picked the ordinary second choice itself, so coverage stayed at 700 positions.
- **Takeaway:** Disagreement between a low- and a high-precision output head is not a useful source of extra branches: no variant beat the ordinary second choice on the pooled held-out positions, and a second head pass is not free.
- **Reopen if:** Only if a drafter is found whose two precisions disagree in a complementary way, shown first as a held-out coverage gain before …
- **Where:** `docs/sd_quant_hardware_novelty_followup_2026-09-23.md`, `voyager_out/research_novelty_20260923/summary.json` · family E33

### A short high-precision burst leaves a lasting mark on the drafter cache (2026-09-23, mixed)

- **Asked:** Does the precision used to compute cache entries keep affecting later predictions after the drafter returns to low precision?
- **Did:** On a 160M drafter with a real cache built step by step: raised selected inputs from 4-bit to 8-bit for eight steps, went back to 4-bit for 56 steps … *Era:* september.
- **Found:** Raising the key and value projection inputs to the higher precision for eight steps changed 76 of the 392 later predictions; a control that restored the original cache after a burst removed every change, so the effect is real and is carried by the …
- **Takeaway:** Treat the precision history of the cache as part of the decoder's state: any scheme that mixes cheap and exact passes over time can change later steps, and acceptance at a given precision is not one fixed number.
- **Reopen if:** If a method mixes precisions or approximate passes over time on the real Llama-3.1-8B-Instruct setup, repeat the burst-and-reset …
- **Where:** `docs/sd_quant_hardware_novelty_followup_2026-09-23.md`, `voyager_out/research_novelty_20260923/summary.json` · family E34

### Recomputing accepted cache entries at higher precision after verification (2026-09-23, negative)

- **Asked:** Is it worth recomputing the accepted cache entries at higher precision after each verification, instead of drafting at higher …
- **Did:** After a one-off test that repaired a single eight-step span of accepted tokens, ran 120 greedy draft rollouts on CPU (six precision or repair … *Era:* september.
- **Found:** Refinement did not beat simpler choices.
- **Takeaway:** Repairing accepted cache entries after the fact is not worth building; the surviving lesson is to use always-higher key and value precision as the baseline any cleverer scheme must beat.
- **Reopen if:** A device where higher activation precision is costly all the time, plus a repair much cheaper than reprojecting keys and values …
- **Where:** `docs/sd_quant_hardware_novelty_followup_2026-09-23.md`, `voyager_out/research_novelty_20260923/summary.json` · family E35

### Quantization gain for plain decoding versus 60-row verification (compile campaign) (2026-09-29, positive)

- **Asked:** On Sphinx, does 4-bit quantization (NF4) speed up verifying a 60-token tree as much as it speeds up plain one-token decoding?
- **Did:** Compiled one decoder layer plus the output head of the target at 1, 7 and 60 token rows, in 16-bit (BF16) and 4-bit (NF4) form, on one fixed hardware … *Era:* september.
- **Found:** Quantization speeds a plain one-token step 3.37x, to 77.43 ms, but a sixty-row verification pass only 1.84x, to 154.39 ms. A verification pass therefore costs 1.994 plain steps at NF4, up from 1.087 at BF16.
- **Takeaway:** At 64 GB/s, 4-bit weights make plain decoding much cheaper but leave a verification pass costing about two plain steps, so a round must commit about two tokens just to pay for verification, before any drafting.
- **Caveat:** Main caveat: compiled on the September snapshot, before the compiler was calibrated against the hardware design.
- **Where:** `research/specmquant_20260929`, `research/specmquant_20260929/profile_report.md` · family E36

### Verification cost versus row count: one step, then nearly flat (2026-09-29, positive)

- **Asked:** How does the cost of one NF4 target pass grow as more token rows are verified together, and does the shape of the tree matter?
- **Did:** Compared compiled NF4 target passes at 1, 7, 24 and 60 rows from the same campaign. *Era:* september.
- **Found:** One row costs 77.43 ms; seven rows cost 137.24 ms, twenty-four rows 142.66 ms and sixty rows 154.39 ms, and most of the growth after seven rows is in attention (the score and value products and softmax).
- **Takeaway:** In this cost model the big price of verification is paid on leaving the one-row path; after that, extra rows up to the sixty compiled here are cheap but not free, and what they cost is mostly attention work.
- **Caveat:** Main caveat: no point between one and seven rows was compiled here, so the step is only bracketed; the November campaign compiled …
- **Where:** `research/specmquant_20260929`, `research/specmquant_20260929/profile_report.md` · family E36, E37

### Break-even tokens per round for standard speculative decoding and EAGLE-3 (2026-09-29, positive)

- **Asked:** How many tokens must one speculative round commit to beat plain decoding, at BF16 and at NF4?
- **Did:** Compiled the drafter pieces as well as the target: one-token passes of a Llama-3.2-1B drafter, and the EAGLE-3 drafter's catch-up pass and 10-wide … *Era:* september.
- **Found:** At NF4 a standard speculative round costs 231.20 ms and must commit 2.986 tokens to tie plain decoding; an EAGLE-3 round costs 193.92 ms and must commit 2.505. At BF16 the two thresholds are 2.093 and 1.383.
- **Takeaway:** On the 64 GB/s basis, quantizing nearly doubles the number of tokens an EAGLE-3 round must commit just to tie plain decoding. Treat these as lower bounds on the bar, never as speedups: nothing here measures accepted tokens.
- **Caveat:** Main caveat: the thresholds leave out prefill, sampling, tree building, cache compaction, controller work and the drafter's …
- **Where:** `research/specmquant_20260929`, `research/specmquant_20260929/profile_report.md` · family E36

### Where the time goes in a target pass and an EAGLE-3 round (2026-09-29, positive)

- **Asked:** Which kinds of work take the time in a 4-bit target pass and in a speculative round?
- **Did:** Sorted every scheduled step of the compiled passes into groups (feed-forward projections, attention projections, attention products and softmax … *Era:* september.
- **Found:** In the sixty-row NF4 pass of 154.39 ms, the feed-forward projections take 91.97 ms and the attention products and softmax 22.83 ms, up from 10.82 ms at seven rows.
- **Takeaway:** The feed-forward weights dominate every target pass, so work on attention or the output head alone has a small ceiling; the part of verification that grows with tree size is the attention products and softmax.
- **Caveat:** Main caveat: one fixed round recipe on the September compiler at 64 GB/s, with time attributed by scheduled step, so work fused …
- **Where:** `research/specmquant_20260929`, `research/specmquant_20260929/profile_report.md` · family E36

### 8-bit weight format (MXINT8) compile attempt (2026-09-29, negative)

- **Asked:** What does a 7-row target pass cost with 8-bit weights on this compiler?
- **Did:** Tried one compile of the target with the MXINT8 setting as part of the campaign. *Era:* september.
- **Found:** The compile stopped with the error `dtype is not a valid dtype: None` in the compiler's tiling code, so no timing exists. It is the 1 failed run beside 18 successful profiles.
- **Takeaway:** There is no 8-bit cost point from September, and no NF4 number may be relabeled as 8-bit. The failure is a limit of that compiler version, not a result about 8-bit weights.
- **Reopen if:** Nothing to retry on this snapshot.
- **Where:** `research/specmquant_20260929`, `research/specmquant_20260929/profile_report.md` · family E36

### Research notes: when quantization should change the speculative-decoding gain (2026-09-29, infrastructure)

- **Asked:** Under what conditions does quantizing the target leave the speculative-decoding speedup unchanged, and which experiments would …
- **Did:** Wrote out the memory-versus-arithmetic algebra for a weight-dominated layer, applied it to the published GPU figures of the SpecMQuant paper (arXiv … *Era:* september.
- **Found:** If every part of a round speeds up by the same factor, the gain from speculation is unchanged; if only the target speeds up, the loss depends on the share of the round that did not. A synthetic round falls from 2.0x to 1.43x.
- **Takeaway:** Before blaming a memory or compute limit, measure what share of a round is drafting and control work that quantization does not touch; that share alone can explain a loss of gain.
- **Where:** `research/specmquant_20260929`, `research/specmquant_20260929/research_notes.md` · family E36

### Matched Sphinx cost campaign: quantization helps decoding more than verification (2026-09-29, positive)

- **Asked:** On one fixed Sphinx configuration, how much does 4-bit quantization speed up plain decoding compared with multi-row verification …
- **Did:** Compiled 18 cost profiles on one pinned hardware configuration: target passes at 1, 7 and 60 rows in BF16 and at 1, 7, 24 and 60 rows in NF4, the … *Era:* september.
- **Found:** With the quantized target a one-row pass projects to 77.43 ms, seven rows to 137.24 ms and sixty rows to 154.39 ms: the cost nearly doubles between one row and seven, then extra rows are cheap.
- **Takeaway:** The direction holds at 64 GB/s: 4-bit weights help plain decoding much more than multi-row verification, because once a pass has more than one row the array's fixed weight-loading rate, not memory, sets the pace; the calibrated November compiler reproduced …
- **Caveat:** Main caveat: these are cost estimates with random weights and one layer scaled up; controller, tree building and cache …
- **Where:** `research/specmquant_20260929`, `research/specmquant_20260929/profile_report.md` · family E36

### Hardware what-ifs: more bandwidth, a wider vector unit, a narrower array (2026-09-29, mixed)

- **Asked:** Does more memory bandwidth, a wider vector unit, or a different array shape remove the extra cost of NF4 verification?
- **Did:** Recompiled the NF4 target with one hardware field changed at a time: 256 GB/s instead of 64 at 60 rows, 256 vector lanes instead of 128 at 60 rows … *Era:* september.
- **Found:** Four times the memory bandwidth cuts the sixty-row NF4 pass by only 11.53%, to 136.579 ms. A vector unit twice as wide makes it 5.74% slower (163.246 ms). An array with one eighth of the cells makes the seven-row pass 19.82% slower (164.435 ms).
- **Takeaway:** The NF4 verification cost is set inside the array, so buying outside memory bandwidth barely helps.
- **Reopen if:** Rerun when the compiler can set the outside memory rate separately from the vector unit's local feed rate (this control changed …
- **Where:** `research/specmquant_20260929`, `research/specmquant_20260929/profile_report.md` · family E37

### Hardware and layout controls for the matched Sphinx cost campaign (2026-09-29, mixed)

- **Asked:** Do the campaign's conclusions survive one-at-a-time changes to bandwidth, vector width, array shape, mask layout and the …
- **Did:** Within the same campaign, recompiled the quantized target with one change at a time: 256 GB/s memory, a 256-lane vector unit, an 8x64 array, a chain … *Era:* september.
- **Found:** Four times the memory bandwidth lowers the sixty-row quantized pass only to 136.579 ms (-11.53%). A vector unit twice as wide makes it slower, 163.246 ms (+5.74%), because the compiler pads one cache dimension.
- **Takeaway:** What survives is that more memory bandwidth alone does not remove the verification floor (the calibrated compiler gives nearly the same value); the wider-vector slowdown is compiler padding, the small-array run is not an area comparison, and equal chain and …
- **Reopen if:** Retest the wider vector unit once the padding of the cache quantizer dimension is removed; compare array shapes only at matched …
- **Where:** `research/specmquant_20260929/profile_report.md`, `research/specmquant_20260929/components.csv` · family E37

### Source-level briefing: which cost-model rules make NF4 verification expensive (2026-09-29, infrastructure)

- **Asked:** Which rules in the compiler's cost model produce the gap between plain NF4 decoding and multi-row verification, and which of them …
- **Did:** Read the September compiler snapshot line by line and tied every figure of the September 29 campaign to a source rule, using the seven saved target … *Era:* september.
- **Found:** One row is sent to the vector unit; two or more rows go to the matrix array, where loading each block of weights is charged 66 cycles whatever the precision.
- **Takeaway:** The verification penalty comes from a few named cost-model rules (one-row passes go to the vector unit; a fixed charge to load weights into the array), each listed with its source line, and the fixed-charge rule also predicts the narrow-array control to …
- **Where:** `research2/specmquant_20260929/briefing`, `research2/specmquant_20260929/briefing/README.md` · family E38

### Reading the compiler cost model: why multi-row verification costs double (2026-09-29, positive)

- **Asked:** Which rules inside the compiler's cost model make a multi-row verification pass cost about twice a one-row decode pass, and what …
- **Did:** Read the cost-model source of the compiler snapshot line by line and tied each saved timing of the September 29 campaign to the rule that produces it … *Era:* september.
- **Found:** One-row passes run on the vector unit and speed up fully with quantization, but any pass with more rows runs on the array, which the model charges 66 cycles to load each block of weights at any precision while memory delivers a quantized block in …
- **Takeaway:** The explanation survives: the array takes in weights one row per cycle whatever their bit width, so compressing weights speeds memory delivery but not array loading, and verification costs double only when memory outruns the array (64 GB/s here, not 32 GB/s).
- **Caveat:** Main caveat: this is a reading of the September snapshot, not a measurement.
- **Where:** `research2/specmquant_20260929/briefing`, `research2/specmquant_20260929/briefing/roofline_progress_summary.md` · family E38

### Batch-one efficiency analysis: ceiling on each part of an EAGLE-3 round (2026-10-04, infrastructure)

- **Asked:** For a single request, which parts of an NF4 EAGLE-3 round are worth attacking, and how large can each gain be?
- **Did:** Did arithmetic on the saved September 29 costs: split the 193.92 ms EAGLE-3 round by kind of work, computed the speedup if each part were removed or … *Era:* september.
- **Found:** Removing all drafting and catch-up work from the round gives at most 1.256x; halving the target's feed-forward time gives 1.311x; removing all output-head work gives 1.117x.
- **Takeaway:** No single part of the round offers a large gain at unchanged acceptance; a big gain must come from more committed tokens per target pass, a cheaper target pass, or both.
- **Where:** `research2/specmquant_20260929/briefing`, `research2/specmquant_20260929/briefing/batch1_efficiency_analysis.md` · family E38

### Roofline progress summary: bytes versus counts, and dependence on memory speed (2026-10-05, infrastructure)

- **Asked:** What had the memory-versus-compute analysis established from July to early October, and what could be done about the bottlenecks?
- **Did:** Wrote a short entry-point document: a stage-by-stage history with pointers to data and code, a ranked list of bottlenecks, the unconfirmed … *Era:* september.
- **Found:** Quantization shrinks what is priced in bytes (memory delivery, the vector unit) but not the loading of weights into the array, which takes 66 cycles per block of weights against 33 cycles of memory delivery for NF4 at 64 GB/s.
- **Takeaway:** Whether quantization hurts speculation depends on which stage is slowest, memory delivery or loading weights into the array, so state the bandwidth with every ratio.
- **Where:** `research2/specmquant_20260929/briefing`, `research2/specmquant_20260929/briefing/roofline_progress_summary.md` · family E38

### Copied-span branches added to the EAGLE-3 tree in spare rows (2026-10-04, negative)

- **Asked:** Do branches copied from the prompt or from earlier output, placed in spare rows beside the EAGLE-3 tree, raise throughput?
- **Did:** Added up to two copied branches (spans of up to 8 or 32 tokens) to the 24-node tree within a 60-row budget and replayed the same 12 prompts against … *Era:* september.
- **Found:** The long-copy variant saves only two rounds (424 to 422), lifting tokens per round from 4.292 to 4.313, while modeled speed falls 1.5%, to 19.934 tokens per second. On the six held-out prompts it changed no round.
- **Takeaway:** Chat answers contain too little repeated text for copying to pay, and the extra rows are not free once attention and control work are counted. Do not add generic prompt-copy branches on this kind of prompt.
- **Reopen if:** A workload with real repetition, such as code editing, extraction or document copying, which this test did not cover.
- **Where:** `research2/specmquant_20260929/experiments/spare_rows`, `research2/specmquant_20260929/experiments/spare_rows/README.md` · family E39

### Prefix lookup alone as the proposer: 48 settings (2026-10-04, negative)

- **Asked:** How many tokens per round can a proposer with no neural drafter commit by copying continuations found in the prompt and earlier …
- **Did:** Replayed 48 lookup settings on a CPU over the saved sequential quantized answers for the same 12 prompts, with a 60-row budget. *Era:* september.
- **Found:** The chosen setting commits 1.248 tokens per round overall and 1.268 on held-out prompts, against 4.292 for the EAGLE-3 control. Counting target time only, that is 8.06 tokens per second, against 20.235 for the control with all its costs.
- **Takeaway:** Lookup without a neural drafter is barely better than plain decoding on chat prompts, so it cannot stand alone. Revisit it only as a cheap add-on for copy-heavy tasks.
- **Reopen if:** Copy-heavy workloads such as source editing or document copying.
- **Where:** `research2/specmquant_20260929/experiments/spare_rows`, `research2/specmquant_20260929/experiments/spare_rows/README.md` · family E39

### Deeper EAGLE-3 trees at the same 24 nodes (2026-10-04, negative)

- **Asked:** Does letting the EAGLE-3 tree go deeper than five levels, at the same 24 nodes, raise throughput?
- **Did:** Ran real EAGLE-3 proposals on a GPU at depth 9 and 13, with and without reserving one deepest path, and scored them against the saved sequential … *Era:* september.
- **Found:** Depth nine raises tokens per round from 4.292 to 4.386 but lowers modeled speed from 20.235 to 18.291 tokens per second (-9.6%), because every extra level is another drafter pass. Even with drafting made free it would reach only 1.29x the control.
- **Takeaway:** Depth is paid for in serial drafter passes, so a deeper EAGLE-3 tree loses even though it breaks the seven-token cap. Longer accepted runs must come from a drafter that proposes many tokens in one pass, not from more levels.
- **Reopen if:** A drafter whose cost does not grow with depth, or much higher acceptance at depth.
- **Where:** `research2/specmquant_20260929/experiments/spare_rows`, `research2/specmquant_20260929/experiments/spare_rows/README.md` · family E40

### Target cost at 37 and 61 rows for the forecast-bank layouts (2026-10-05, negative)

- **Asked:** What would one target pass cost at the forecast bank's row counts, and how many tokens per round would doubling the old decoder …
- **Did:** Compiled an ordinary NF4 target at 37 and 61 rows on the September 7 hardware setting and divided each cost by the time per token that doubling the … *Era:* september.
- **Found:** The target pass alone costs 176.488 ms at 37 rows and 197.568 ms at 61 rows. Doubling the old decoder would then need 7.143 and 7.996 committed tokens per round even if everything else were free.
- **Takeaway:** On the 32 GB/s setting, 37 to 61 rows are not free: the target pass alone already demands seven to eight committed tokens per round for a doubling, far more than the forecast bank committed.
- **Reopen if:** These are September-compiler points at 32 GB/s with the 64-lane vector fallback, so recompile on the calibrated compiler before …
- **Where:** `research2/specmquant_20260929/experiments/future_features`, `research2/specmquant_20260929/experiments/future_features/README.md` · family E44

### Two compiler commits give the same Llama-2-7B verification cost (September check) (2026-09, infrastructure)

- **Asked:** Do compiler commit 9dc7e5b8 and the pinned September snapshot 67a0e907 give the same cost for verifying 1, 6 and 64 tokens in one …
- **Did:** Compiled one decoder layer of the quantized Llama-2-7B target at 1, 6 and 64 token rows with each of the two compiler commits, scaled each estimate … *Era:* september.
- **Found:** Both commits give 138.101 ms for a one-token pass. For a six-token pass they give 142.876 and 142.870 ms, and for a 64-token pass 215.203 and 215.197 ms, so the two compilers agree almost exactly.
- **Takeaway:** For this graph the two commits behave as one cost model, which supports, but does not prove, comparing other September results compiled with either; the habit that survives is running a few fixed compile points before trusting a new compiler commit.
- **Where:** `voyager_out/llama2_7b_spec_verify_32gbs_1p75m_mxnf4_attn_head_int6/summary.json`, `voyager_out/llama2_7b_spec_verify_32gbs_1p75m_mxnf4_attn_head_int6_upstream_67a0e90/summary.json` · family E48

### Keeping the drafter at sixteen-bit while the target stays four-bit (2026-09-23, negative)

- **Asked:** Does keeping the drafter at sixteen-bit precision, with the target still at four-bit, beat quantizing the drafter too?
- **Did:** Compiled one- and two-position cost probes for four drafters at BF16 (16-bit floating point weights, activations and cache). *Era:* september.
- **Found:** A sixteen-bit drafter agrees with the quantized target's text more often, but each drafter pass costs about three times as much (14.93 ms against 4.85 ms for the larger JackFram drafter).
- **Takeaway:** Quantize the drafter along with the target: on this basis the extra agreement of a sixteen-bit drafter never paid for a drafter pass about three times dearer, and the November chain baseline likewise prices the drafter at the target's precision …
- **Reopen if:** Worth another look only if quantization costs a drafter far more agreement than it did here, or on a cost basis where a …
- **Where:** `voyager_out/standard_sd_search_20260907/costs_bf16`, `voyager_out/standard_sd_search_20260907/policy_search/jack160_bf16/all_policies.json`

### Seven-token cap of depth-five EAGLE-3 trees and the bar for doubling speed (2026-10-04, positive)

- **Asked:** Why do extra tree rows add so few committed tokens, and how many tokens per round would double the speed of the existing EAGLE-3 …
- **Did:** Re-counted the saved September 7 replay traces (no new run) to see how often a round commits the longest path the tree can offer. *Era:* september.
- **Found:** A depth-five tree can commit at most 7 tokens per round, counting the already-known first token, and 24.5% of rounds of the small selected tree and 33.3% of rounds of the large default tree hit that cap.
- **Takeaway:** The flattening of tokens per round with tree size was partly the drafter's depth limit, not a hardware ceiling, so extra width could never pass seven tokens.
- **Caveat:** Main caveat: hitting the cap does not show the next tokens would have matched.
- **Where:** `research2/specmquant_20260929/briefing`, `research2/specmquant_20260929/briefing/spare_rows_research.md`

### Research note: ways to spend spare rows on useful future work (2026-10-04, infrastructure)

- **Asked:** Which published mechanisms could turn spare array rows into a doubling of the existing EAGLE-3 decoder's speed, and in what order …
- **Did:** Read recent parallel-drafting papers and sized each idea against the Sphinx row budget and scratchpad, after the first spare-row experiments had … *Era:* september.
- **Found:** Doubling the control means at most 24.709 ms per committed token, against 49.419 ms now.
- **Takeaway:** Rows are cheap only for work that uses the same weights as verification; anything that brings its own weights or a large output matrix must be priced.
- **Where:** `research2/specmquant_20260929/briefing`, `research2/specmquant_20260929/briefing/useful_compute_directions.md`

## October: acceptance audits, spare rows and forecasting

### Filling spare verification rows with tokens copied from earlier text (2026-10-04, negative)

- **Asked:** Can spare verification rows be filled with tokens copied from earlier text to commit more tokens per round?
- **Did:** Replayed 48 prefix-lookup settings on CPU against the saved sequential quantized answers (a lookup proposes the tokens that followed the same recent … *Era:* october.
- **Found:** Lookup alone commits little: the setting chosen on the tuning questions gives 1.248 tokens per round overall and 1.268 on held-out questions.
- **Takeaway:** On general chat prompts there is little repeated text to copy, so lookup branches add almost no accepted tokens while every extra row still costs target time; do not fill spare rows with prompt-copy candidates on this kind of benchmark.
- **Reopen if:** A workload with much repeated text, such as code editing or document copying, with the lookup search and controller time charged …
- **Where:** `research2/specmquant_20260929/experiments/spare_rows`, `research2/specmquant_20260929/experiments/spare_rows/README.md` · family E39

### Deeper EAGLE-3 trees and reserved long paths in spare rows (2026-10-04, negative)

- **Asked:** Do deeper EAGLE-3 trees, or trees that reserve rows for one long path, commit enough extra tokens to pay for the extra drafter …
- **Did:** Ran the real EAGLE-3 drafter on a GPU for 24-node trees at depth 9 (width 4) and depth 13 (widths 2 and 4), each with and without reserving rows for … *Era:* october.
- **Found:** A depth-nine tree commits slightly more, 4.386 tokens per round, but projected speed falls from 20.235 to 18.291 tokens per second; depth thirteen falls to 16.316. Reserving rows for the single deepest path loses more.
- **Takeaway:** Depth is paid in drafter passes that run one after another, so deeper EAGLE-3 trees lose speed even when they accept slightly more; the November sensitivity study on calibrated costs also found that trees deeper than the default lose speed.
- **Reopen if:** A drafter whose extra depth does not cost one more pass per level (a parallel or block drafter), or a much cheaper drafter pass.
- **Where:** `research2/specmquant_20260929/experiments/spare_rows/README.md`, `research2/specmquant_20260929/experiments/spare_rows/neural.json` · family E40

### Shared-backbone forecasting pilot: the target predicts ahead in spare rows (2026-10-04, negative)

- **Asked:** Can the frozen target itself, with small adapters on extra mask rows, forecast the next block of tokens while it verifies the …
- **Did:** Trained 12 learned mask rows and small rank-eight adapters on the query and value projections of the frozen target for 120 steps on six prompts, then … *Era:* october.
- **Found:** Held-out acceptance is 1.918 tokens per round: the first forecast token is accepted in 69.4% of rounds, the first two in 21.2%, the first three in 1.18% and four never.
- **Takeaway:** Keeping forecast rows from leaking into verification is easy; getting several correct tokens in a row out of a lightly adapted target is the hard part. Isolation is also not the same as matching ordinary sequential execution, so no exactness claim follows.
- **Reopen if:** Far more teacher data and training than six prompts and 120 updates, a conditional sampler, and a test with wrong starting …
- **Where:** `research2/specmquant_20260929/experiments/spare_rows`, `research2/specmquant_20260929/experiments/spare_rows/README.md` · family E41

### Forecasting future tokens in spare rows of the frozen target (small pilot) (2026-10-04, negative)

- **Asked:** Can extra rows in the frozen target's own pass, fed learned placeholder inputs, predict several future tokens at once?
- **Did:** Added 12 learned placeholder rows and small rank-8 adapters on the attention query and value projections (3,457,024 trainable parameters) to the … *Era:* october.
- **Found:** On the held-out prompts the pilot committed 1.918 tokens per round, counting the one token the target always supplies. At least one forecast token was accepted in 69.4% of rounds and at least two in 21.2%.
- **Takeaway:** Nothing on the current basis builds on this pilot; the lesson that survives is that isolating forecast rows from verification rows does not make a packed pass equal to ordinary decoding.
- **Reopen if:** The larger follow-up a day later (E43: more prompts, a pretrained block drafter and a conditional head) also fell short, so …
- **Where:** `research2/specmquant_20260929/experiments/spare_rows`, `research2/specmquant_20260929/experiments/spare_rows/README.md` · family E41

### Persistent Jacobi refinement by the target, with no drafter (2026-10-04, negative)

- **Asked:** Can the target refine its own carried-over guesses in spare rows, with no drafter, and commit several tokens per round?
- **Did:** Implemented guesses that the target refines on every pass, with the cache kept for the accepted prefix and rolled back on rejection, at 8, 16 and 32 … *Era:* october.
- **Found:** The emitted sequences average between 1.026 and 1.036 tokens per round across the three sizes, barely above plain decoding. Only 9, 8 and 6 of the 12 outputs match sequential greedy decoding, so it fails exactness as well.
- **Takeaway:** A cold-start, single-chain Jacobi scheme buys almost nothing and is not even exact here, so do not spend rows on it. This says nothing about the full Lookahead method with an n-gram pool, which was not built.
- **Reopen if:** The full Lookahead algorithm with an n-gram pool, or Jacobi refinement of an already good draft by a small trained module (the …
- **Where:** `research2/specmquant_20260929/experiments/spare_rows`, `research2/specmquant_20260929/experiments/spare_rows/README.md` · family E42

### Jacobi decoding: the target refines its own guesses, no drafter (2026-10-04, negative)

- **Asked:** Can the target refine a block of its own guesses in parallel, with no drafter and no training, and still give the exact greedy …
- **Did:** Ran a simple Jacobi-style decoder that guesses a block of 8, 16 or 32 future tokens, lets the target re-predict all of them in one pass, keeps the … *Era:* october.
- **Found:** At every block length the decoder emitted between 1.026 and 1.036 tokens per round, so almost no guess was ever kept. At best 9 of the 12 outputs matched ordinary greedy decoding, and at the longest block only 6 did.
- **Takeaway:** This simple version gives no speed and does not reproduce the greedy answer, so no direction from it survives on the current basis.
- **Reopen if:** Only as the full Lookahead method, with a pool of candidate word sequences checked in spare rows, and only after finding why this …
- **Where:** `research2/specmquant_20260929/experiments/spare_rows`, `research2/specmquant_20260929/experiments/spare_rows/README.md` · family E42

### All-endpoint forecast grid with a late conditional head (DPara-style) (2026-10-05, negative)

- **Asked:** Can a drafter forecast the next block for every possible acceptance point before verification finishes, and then repair it with a …
- **Did:** Adapted the released DFlash block drafter with small low-rank adapters and a new rank-64 head in three training campaigns (plain, normalized inputs … *Era:* october.
- **Found:** The unmodified DFlash control commits 3.567 tokens per round on held-out prompts; the best grid commits 2.200 and the two later campaigns 2.120 and 2.150.
- **Takeaway:** Covering every acceptance point did not help, because a forecast made without the correction token is weak from its first token. First build a strong block predictor that sees the correction token; only then is it worth hiding it behind verification.
- **Reopen if:** A drafter that already has a trained conditional head (the published method starts from one), or far more than the 509 training …
- **Where:** `research2/specmquant_20260929/experiments/future_features`, `research2/specmquant_20260929/experiments/future_features/README.md` · family E43

### Shared-target future-feature bank riding the verification pass (2026-10-05, negative)

- **Asked:** Can extra forecast rows that ride the target's own weight stream, with forecast-only adapters, supply the next draft without a …
- **Did:** Added two or four forecast views of 7 or 12 future positions to the verification rows (the chosen layouts had 37 and 61 rows) and trained … *Era:* october.
- **Found:** The bank commits 1.272 tokens per round with query and value adapters and 1.326 with adapters on all projections, against 3.567 for the DFlash control.
- **Takeaway:** Lightly adapted target rows are not a usable block predictor: more adapter capacity, a changed loss and more training together barely moved acceptance, and it is weak on training prompts too, so the weakness is not just poor generalization.
- **Reopen if:** Use the bank only as extra context for an ordinary correction-conditioned DFlash drafter and compare identical drafter calls with …
- **Where:** `research2/specmquant_20260929/experiments/future_features`, `research2/specmquant_20260929/experiments/future_features/README.md` · family E43

### Forecasting the next draft before verification ends: endpoint grid and shared-target bank (2026-10-05, negative)

- **Asked:** If the next block of draft tokens is forecast before the current verification finishes, does enough of it get accepted to pay off?
- **Did:** Trained small heads and adapters in five campaigns (7,000 updates, 26 configurations) on a frozen target and a frozen DFlash drafter: an endpoint … *Era:* october.
- **Found:** The unmodified DFlash drafter committed 3.567 tokens per round on the held-out prompts, counting the token the target always supplies. The best endpoint grid reached 2.200 and the best shared-target bank 1.326.
- **Takeaway:** Forecasting ahead commits fewer tokens per round than an ordinary drafter that waits for the target's correction token, because the forecast is weak while that token is unknown; spare rows were tried again in other forms in November …
- **Reopen if:** A conditional block predictor that is strong when it is given the correction token (the README's proposed first step), or a …
- **Where:** `research2/specmquant_20260929/experiments/future_features`, `research2/specmquant_20260929/experiments/future_features/README.md` · family E43

### Cost of a target pass with forecast rows packed in (2026-10-05, negative)

- **Asked:** How long is one target pass with forecast rows packed beside the verification rows, and how many tokens per round would that need …
- **Did:** Compiled an ordinary target pass at 37 and 61 rows (13 verification rows plus 24 or 48 forecast rows) on the September compiler, with one decoder … *Era:* october.
- **Found:** An ordinary target pass costs 176.488 ms at 37 rows and 197.568 ms at 61 rows. To reach twice the old EAGLE-3 decoder's speed, a round of that length would have to commit 7.143 or 7.996 tokens on average, even with every other cost set to zero.
- **Takeaway:** The target pass alone sets a bar of tokens per round that the shared-target bank missed several times over in the companion study (E43), so the bank cannot reach the doubling goal as built; the habit that survives is pricing extra rows as an ordinary target …
- **Reopen if:** Only after a forecasting method shows acceptance close to an ordinary drafter's.
- **Where:** `research2/specmquant_20260929/experiments/future_features/README.md`, `research2/specmquant_20260929/experiments/future_features/target_N37.json` · family E44

### Where chain and tree speculative decoding with small drafters wastes tokens (2026-10-13, mixed)

- **Asked:** Where do chain and tree speculative decoding with a small language-model drafter gain and lose tokens, and is any cheap change to …
- **Did:** Re-analysed the saved September 7 and 8 traces for three drafter and target pairs, with no new model runs, comparing a fixed chain, an adaptive chain … *Era:* october.
- **Found:** Trees raise the accepted length for all three pairs, but every tuned hybrid loses to its adaptive chain on the held-out questions; the best what-if, the larger Llama-2 drafter's tree with its long main path cut short, projects 35.67 tokens per …
- **Takeaway:** A chain wastes mostly the tokens drafted behind its first mistake, so the lever that carries over is to stop or branch near the start when the drafter is unsure while keeping long chains where it is confident; agreement measured on long, repetitive answers …
- **Reopen if:** Chain decoding with a separate small drafter returns as a candidate on the current basis.
- **Where:** `deliverables/sd_acceptance_20261013`, `deliverables/sd_acceptance_20261013/report.md` · family E45

### EAGLE-3 acceptance and unused work: compact tree against large tree (2026-10-13, mixed)

- **Asked:** For EAGLE-3 on the quantized target, where do the tokens and the work go, and does the compact tree still beat the large one?
- **Did:** Re-analysed saved traces with no new inference: the September EAGLE-3 runs on the quantized target (trees with 24, 60 and 28 verification positions) … *Era:* october.
- **Found:** The compact tree turns 14.32% of the draft tokens it verifies into output against 6.47% for the large tree, and projects 20.24 tokens per second against 19.53.
- **Takeaway:** What still matters is the failure this report restates: every saved live check of quantized tree verification disagreed with sequential decoding, and a separate test showed that an attention mask does not protect committed values when the scaling factors for …
- **Reopen if:** Re-collect acceptance once speculative and committed values use separate scaling factors and live tree verification matches …
- **Where:** `deliverables/eagle_acceptance_20261013`, `deliverables/eagle_acceptance_20261013/report.md` · CLAIMS.md B2 · family E46

### Which EAGLE-3 tree branches earn their rows (CPU replay) (2026-10-14, positive)

- **Asked:** Which branches of the EAGLE-3 tree produce the accepted tokens, where does the unused verification work sit, and is the tree the …
- **Did:** Re-ran the quantized EAGLE-3 drafter on a CPU over saved target features to rebuild every round's full candidate pool for three tree shapes (1,218 … *Era:* october.
- **Found:** The CPU replay reproduces the recorded accepted length in 87.5% of rounds.
- **Takeaway:** Most unused rows sit under parents that were already wrong, so the lead was to choose nodes better rather than add rows; the November study research/make_rows_pay_20261130 followed it and found that even perfect selection adds only a little for EAGLE-3.
- **Caveat:** Main caveat: acceptance is oracle replay against a saved sequential answer, not live tree verification, and the CPU replay does …
- **Where:** `deliverables/eagle_branch_analysis_20261014`, `deliverables/eagle_branch_analysis_20261014/report.md` · CLAIMS.md A11 · family E47

### Fixed forecast endpoints and a perfect-extension ceiling on the old EAGLE-3 traces (2026-10-04, negative)

- **Asked:** If forecast rows were prepared for only a few fixed acceptance lengths, how often would a round stop at one of them, and how far …
- **Did:** Counted on the saved rounds of the 24-node EAGLE-3 control how many rounds end at the two, three or four most common acceptance lengths, with the … *Era:* october.
- **Found:** Three fixed lengths cover only 58.8% of held-out rounds and four cover 68.0%, before telling apart different branches of the same length.
- **Takeaway:** A layout that prepares forecasts for a few fixed stopping points would often have nothing usable, and a longer horizon alone stays well short of the tokens per round that doubling the old decoder needs (see the seven-token-cap entry).
- **Reopen if:** A proposer that conditions on the actual candidates and the correction token instead of fixed lengths.
- **Where:** `research2/specmquant_20260929/experiments/spare_rows`, `research2/specmquant_20260929/experiments/spare_rows/README.md`

## Other

### Inventory of raw logs and partial jobs with no report of their own (2026-10-27, infrastructure)

- **Asked:** Which saved raw outputs have no report of their own, and can a reader still find them and tell whether each run finished?
- **Did:** The October 27 research map grouped every saved file under voyager_out, run_logs, research and research2 into result-folder groups, recorded any … *Era:* other.
- **Found:** The inventory indexes 3,454 saved files, and all 65 result-folder groups are mapped to a ledger family.
- **Takeaway:** Treat this family as an index, not a result: a folder being present does not mean its run succeeded, and anything not summarised by another family has no number to quote.
- **Where:** `run_logs/archive`, `deliverables/research_map_20261027/artifact_inventory.md` · family E49
