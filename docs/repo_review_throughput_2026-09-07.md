Repository review, September 7, 2026

Scope: best Sphinx throughput for the existing Llama-2-7B and Llama-3.1-8B models. Reviewed repository HEAD `9bbdba1`, the saved experiment artifacts, and relevant local Voyager code at `4439baa5e84ea8a20567e2e4a71c4d21add41210`. The working tree was clean before this review. No cloud jobs or model downloads were launched.

**Recommendation: prioritize quantized lookup/hybrid evaluation and a matched cost model, then attack the different dominant costs for 7B and 8B.** Another broad public-drafter search is lower priority. The existing data already identifies promising draft pairs, but the current throughput tables do not yet represent the executable quantized/KIVI system tested on September 7.

The project has substantial reusable infrastructure: explicit decoder operations, per-step/component logs, official implementation comparisons, shape-based Voyager compilation, and increasingly useful provenance manifests. The reference assisted decoder rebuilds caches for inspectability; its runtime is deliberately different from the projected persistent-cache implementation. That distinction must remain part of every throughput claim.

**Current evidence, separated by what was actually measured**

| Target and method | Saved result | Interpretation |
|---|---|---|
| Llama-2-7B + AMD-135M, fixed k=14 | 6.275 tokens/step; 39.17 projected tok/s | FP16 acceptance plus older quantized schedules |
| Llama-2-7B, lookup n64/g4/m3 with AMD k14 fallback | 8.245 tokens/step; 53.24 projected tok/s | Best saved breadth-screen projection; five writing questions; repetitive base-model continuations |
| Llama-3.1-8B base + Llama-3.2-1B base, k=12 | 7.250 tokens/step; 25.98 projected tok/s | FP16 acceptance plus older quantized schedules; k=8–12 is nearly flat |
| Same 7B neural pair, September 7 quantized + KIVI replay | 6.684 tokens/logical verification | Executable quantized sequential target continuation and quantized draft replay; no matched Sphinx throughput yet |
| Same 8B neural pair, September 7 quantized + KIVI replay | 6.132 tokens/logical verification | Same limitation; the older 7.250 yield does not transfer unchanged |
| Llama-3.1-8B-Instruct + official EAGLE-3 | 28.37 projected tok/s in compiler recompile | Different target checkpoint and workload from the base-8B sweep; not a replacement ranking for base 8B |

Sources: [7B breadth](llama2_throughput_breadth_results_2026-09-02.md), [8B breadth](llama31_draft_breadth_results_2026-09-04.md), [EAGLE recompile](../voyager_out/recompile_best_4c6579f/README.md), and the two `summary.json` files under [September 7 quantized results](../run_logs/modal/quantized_standard_sd_20260907/quantized_standard_sd/). The change from 7.250 to 6.132 is a 15.4% reduction in the observed yield across these experiment setups, not an isolated measurement of quantization's causal effect: target continuations, numerical execution, and boundary handling also differ.

**Most consequential assumptions and faults**

1. **Sequential quantized replay does not validate batched quantized verification.** [run_quantized_sd_two_phase.py](../tools/run_quantized_sd_two_phase.py) constructs the target continuation using the one-token graph, then compares draft tokens against it. This is a useful, memory-efficient acceptance measurement conditional on that target function. The equivalence argument additionally requires the deployed multi-token verifier to compute compatible logits and KV state on each accepted prefix. Different execution shapes can change floating-point decisions; quantization scales, residual-cache updates, and KIVI chunk folding add further dependencies. Test N=1 versus N>1 logits, first differing argmax/margin, and committed KV state, especially around 128-token chunk boundaries. Distinguish numerical differences from cache errors. Earlier official EAGLE/Medusa runs already have unresolved exact-output mismatches, documented in [the follow-up report](eagle1_sphinx_results.md).

2. **The latest acceptance and older latency graphs describe different systems.** September 7 uses native executable graphs, `mxnf4_attn_head_int6`, baked KIVI, and compiler `4439baa`. The older schedules use custom wrappers and different cache representations, with legacy/inferred revisions or the `4c6579f` recompile. Rerun a small set of representative target/draft shapes on one pinned revision with the actual cache format before multiplying these numbers together. A correct acceptance numerator cannot repair an unmatched latency denominator.

3. **The N=1 to N>1 cost jump deserves investigation before another large tree sweep.** On the internally matched `4c6579f` Llama-3.1 one-layer-plus-norm/head probes, N=1 costs 6.434 ms and N=6 costs 12.236 ms, while DRAM reads only rise from 384.81 to 386.27 MB. The 32-layer affine estimates are 69.596 ms and 128.714 ms. N=60 is 143.388 ms. This is consistent with a major execution-path change, not twice as many weight bytes. N=1 uses the vector/GEMV path; N>1 uses matrix execution. Investigate tile padding, matrix weight layout, packed-weight decoding, vector fusion, bank movement, and resource waits. This evidence does not prove a compiler bug or imply the entire penalty can be eliminated. Sources: [L1 CSV](../voyager_out/recompile_best_4c6579f/target_quant_L1/decode_sweep.csv), [L2 CSV](../voyager_out/recompile_best_4c6579f/target_quant_L2/decode_sweep.csv), [mapping explanation](voyager_latency_explainer_for_mentor.md).

4. **The hybrid cost model omits draft-cache catch-up.** [summarize_llama2_throughput_breadth.py](../tools/summarize_llama2_throughput_breadth.py) sums target verification and `neural_draft_calls × one_token_draft_ms`. During a successful lookup-only stretch, an idle neural assistant's KV cache falls behind the committed target prefix. Before neural drafting resumes, those accepted tokens must be processed by the assistant, or the cache must have been maintained along the way. The reference decoder hides this in its full-prefix rebuild. Neither policy is separately priced in the hybrid projection. Fully accepted conventional draft blocks also need careful bonus-token/cache accounting. Define the persistent-cache execution schedule and log its actual input widths before treating 53.24 tok/s as a complete cost estimate.

5. **High throughput here partly rewards repetitive text.** The latest base-model answers often echo prompts or invent repeated User/Assistant exchanges. On the quantized neural traces, steps beginning before output token 128 yield 4.72 tokens/step for 7B and 4.89 for 8B; later-starting steps yield 7.79 and 6.73. These bins assign whole steps by their starting offset, so they are not exact cropped-generation results. Keep the same target models, but include held-out natural continuations, code, and document-conditioned tasks; report repetitive-tail and early-output behavior separately. Five writing questions are adequate for screening, not broad optimality claims. Use question-level resampling rather than treating thousands of correlated tokens as independent trials.

6. **Zero in the KV traffic column does not mean zero KV traffic.** The August context campaign found exactly the expected context-dependent BF16 and INT6-plus-scale payload in `dram_weight_bytes`. Adding a separate full KV charge would double-count that payload for those graphs. Fix classification and check cache reads, writes, residual folding, and compaction individually. The historical static-cache result does not validate native KIVI traffic. See [context audit](../voyager_out/compiler_campaign_20260831/02_kv_context/summary.md).

7. **The older roofline and novelty statements overreach.** Peak 8.192 TOPS describes the matrix datapath; N=1 follows a different execution path. The simple `N* = bytes_per_weight × TOPS / (2 × bandwidth)` is intuition, not a free-verification guarantee. Activation/KV traffic, repeated tiles, numerical format, and mapping efficiency matter. N* is inversely proportional to bandwidth; an older sentence in CLAUDE.md says “linearly” before contradicting itself. Quantization and speculation speedups measured independently should not be multiplied as if their interaction were absent; sequential speedup factors with correctly matched baselines do multiply by definition.

   Hardware-aware tree optimization already exists in [Sequoia](https://arxiv.org/abs/2402.12374). [Speculative Decoding Meets Quantization](https://arxiv.org/abs/2505.22179) explicitly investigates the quantized verification penalty. [SMART](https://arxiv.org/abs/2604.09731) uses runtime marginal benefit/cost for tree construction. A Sphinx-specific contribution needs to identify a new mechanism or constraint, such as quantized cache commit behavior combined with the actual matrix/vector scheduling choices.

8. **There are small, concrete reporting/provenance defects.** In `replay_turn`, `speculative_appended = len(target_tokens) - boundary_steps` also includes terminal non-speculative steps. The 8B summary reports 5,112 speculative tokens while the CSV's speculative rows sum to 5,109; 7B reports 5,113 versus 5,112. Overall tokens/logical-verification is unaffected. Trace reuse validates target identity and tokenizer length but does not fully validate target quantization/cache settings or token-to-ID compatibility. The Modal script records a hardcoded compiler commit while copying the local checkout. Pin/check the copied source, hash target traces, validate reused settings, and derive subgroup statistics directly from step kinds. README, early CLAUDE sections, LESSON, and the old comparison tables also disagree about the active leader; use dated results and raw artifacts as the present evidence.

**A new, inexpensive direction check performed during this review**

I replayed the existing `find_prompt_lookup_draft` function against the September 7 quantized target continuations. At each step it only sees the committed prefix; the saved future tokens stand in for a deterministic target verifier. The experiment reserves a correction/bonus slot and applies the current KIVI boundary guard. No neural draft or target model ran.

| Lookup width; minimum suffix match 3, maximum 4 | 7B tokens/logical verification | 8B tokens/logical verification |
|---|---:|---:|
| 8 | 5.198 | 3.497 |
| 16 | 6.957 | 4.093 |
| 32 | 8.591 | 4.617 |
| 64 | 10.199 | 4.890 |
| 96 | 10.492 | 4.895 |
| Existing quantized neural replay | 6.684 (k=14) | 6.132 (k=12) |

The result supports testing quantized lookup directly, including on 8B where avoiding the 1B drafter may compensate for fewer tokens per verification. It does not establish throughput or generalization. Width 96 adds little acceptance over 64, particularly for 8B, and may cross an expensive matrix tile boundary. A hybrid can improve difficult stretches but must include assistant-cache catch-up. Test lookup-only as a baseline rather than assuming the hybrid must win on the new quantized continuations.

Reproduce with `python scratch/repo_review_20260907/replay_lookup_audit.py`. [Audit source](../scratch/repo_review_20260907/replay_lookup_audit.py) and [full results](../scratch/repo_review_20260907/acceptance_audit.json) are saved. Input `run_logs` are gitignored, so reproducing this requires preserving those target traces separately.

**Where reducing cost has the largest effect**

Use `throughput = total committed tokens / total modeled time`, with target, draft, cache catch-up/commit, and control costs in the denominator. Price observed widths and context lengths; include prefill when reporting whole-request throughput. Optimize a ratio of totals rather than averaging per-turn token rates.

| Existing projection | Target fraction | Draft fraction | Priority suggested by this decomposition |
|---|---:|---:|---|
| 7B hybrid n64 + AMD k14 | 84.9% | 15.1% | Reduce target calls and verification cost |
| 7B AMD k14 | 79.5% | 20.5% | Lookup or useful branching; cheaper verification |
| 8B 1B-draft k12 | 46.6% | 53.4% | Reduce sequential draft work or replace it |

These fractions describe the older projections and exclude the missing costs above. Holding acceptance and other terms fixed, halving 8B's draft cost would improve its projected throughput by about 36%; halving the 7B hybrid's draft cost would improve it by only about 8%. Those are sensitivity calculations, not promised implementation gains.

**Recommended experiment order**

1. **Make a small, matched quantized reference.** Pin compiler, checkpoints, quantization settings, and cache policy. Validate one-token versus block verification around rejection and residual-cache boundaries. Compile target N={1,2,8,16,32,64,65} and the dominant neural verification widths, using isolated processes. Start with one/two-layer probes to diagnose mapping, then verify representative deeper/full-model points before extrapolating. Compile draft catch-up widths as well as single-token passes. Repeat at a few context lengths that cover the actual logs. Resolve the real bandwidth/buffer assumptions with the hardware owner; 64 GB/s is still a modeling assumption in the repo.

2. **Screen quantized lookup, neural, and hybrid policies on the existing two targets.** Start with lookup widths {16,32,64}, suffix minimum {3,4}; keep AMD k14 and 1B k12 as controls. For the hybrid, log fallback transitions and exactly how many assistant-cache positions require catch-up. Reuse saved target continuations for cheap policy screening, then execute block verification for finalists. Add held-out continuations before selecting a winner.

3. **Retune neural width using quantized agreement and cost.** For 7B start k={8,12,14,16}; for 8B start k={4,6,8,10,12}. The older 8B k=8,10,12 estimates differ by less than 1%, so calling k12 a robust optimum is premature. A confidence- or recent-agreement-based controller should optimize expected accepted tokens per millisecond and include the option to stop drafting. The existing +2/-1 heuristic losing to fixed k does not rule out a cost-aware controller.

4. **Investigate the matrix/vector transition and shallow draft trees.** Use the matched N sweep to locate actual cost plateaus and jumps. With the existing 1B or AMD draft, test a few shallow trees that batch siblings in each draft forward and verify within a favorable target tile budget. This trades some sequential depth for alternatives at the same future position. Price wider draft forwards: width is not automatically free on Sphinx. Evaluate controller/top-k and KV selection overhead, and do not assume simultaneous target/draft execution can overlap their shared memory traffic without contention.

5. **For a larger research investment, make the 8B drafter cheaper at comparable agreement.** Distill a compact drafter against the deployed quantized target, evaluate precision separately for target and draft, or investigate parallel block drafting. Bad 340M/500M public checkpoints show those checkpoints were poor matches on the gate workload, not that every small drafter is inadequate. Parameter count alone is not the objective: sequential pass count, vocabulary projection, cache traffic, and acceptance all matter.

   [DFlash](https://arxiv.org/abs/2602.06036) is especially relevant because it proposes a token block in one feature-conditioned draft pass. An official [Llama-3.1-8B-Instruct draft checkpoint](https://huggingface.co/z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat) exists. That checkpoint targets Instruct; transfer to the current base 8B must be measured or trained, and no matching base/7B checkpoint was established by this review. Its GPU speedups are not Sphinx predictions. Treat this as a later experiment after the inexpensive current-model policies.

**Verification completed for this review**

`python tools/smoke_algorithm_decoders.py` passed its n-gram, Medusa slow/tree, and EAGLE toy checks. `python tools/smoke_eagle_drafter.py` passed both random-model greedy-output checks and exercised tree cache compaction. These smoke tests do not settle official-checkpoint differences or quantized block verification. Raw CSV totals were reconciled with the newest quantized summaries, and the lookup screen preserves each saved continuation's token count. Changes in this review are the review document and local audit artifacts; decoder behavior is unchanged.
