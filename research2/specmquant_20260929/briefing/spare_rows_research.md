**Using the spare matrix rows for a 2× batch-one improvement — October 4, 2026**

The strongest research direction is to make the target backbone generate the next proposal while verifying the current one. Verification rows and learned forecasting rows share the same base weight matrices, so the extra work can occupy the existing weight-reuse window. The intended gains are both fewer separate drafting passes and longer accepted prefixes. This is a research proposal, not a demonstrated speedup. The existing numerical-isolation defect must be repaired for exact quantized verification.

This follows the [batch-one analysis](batch1_efficiency_analysis.md), but changes the central algorithm rather than optimizing the current EAGLE tree. Numerical diagnostics are saved in [spare_rows_diagnostics.json](spare_rows_diagnostics.json). The diagnostics use the saved September 7 oracle-replay traces; no new model inference, training or compiler run was performed.

**A new trace finding strengthens the case for changing the prediction horizon.** The selected configuration uses depth five, but its carry predicts the first speculative level before five frontier expansions. Including the known root, the saved decoder can append at most seven tokens per round. Both the 24-node and 60-node configurations have this limit.

| Configuration | Mean committed tokens | Rounds at seven-token cap | Fraction |
|---|---:|---:|---:|
| 24 / depth 5 / width 6 | 4.292 | 104 / 424 | 24.5% |
| 60 / depth 5 / width 10 | 4.815 | 126 / 378 | 33.3% |

Excluding each request's final, potentially length-censored round gives 25.2% and 33.6%. Sources: the trace paths recorded in [quant_final_summary.json](../../../voyager_out/eagle3_search_20260907/quant_final_summary.json); generation logic in [eagle3_search.py](../../../tools/eagle3_search.py); carry/frontier construction in [cnets.py](../../../scratch/eagle3_search_20260907/EAGLE/eagle/model/cnets.py).

The extra width increases the chance of reaching the same depth limit. It cannot generate an eight-, twelve-, or sixteen-token accepted path. Thus the observed concavity is specific to the proposer and its horizon; it does not establish a hardware ceiling at 4.8 tokens. Hitting the cap does not prove that the next tokens would have matched, but it identifies useful places to test extension.

Simply extending those successful rounds is also insufficient by itself. Even eight perfectly correct extra tokens on every capped 24-node round add only about 0.245 × 8 = 1.96 tokens to its mean, before extra cost. A larger gain must also reduce early rejections or reduce drafting cost. The proposed target-backed forecaster aims at both.

**Define 2× against the existing speculative decoder, not against AR.** The saved 24-node run projects 20.235 tokens/s, or 49.419 ms per committed token, including its specified control allowances. Doubling this means at least 40.470 tokens/s, or at most 24.709 ms/token.

| Hypothetical complete new round | Required mean committed tokens for 2× |
|---|---:|
| 200 ms | 8.09 |
| 220 ms | 8.90 |
| 240 ms | 9.71 |

These are acceptance requirements, not new latency measurements. Both sides must use the same 32 GB/s/64-lane/1.75 MiB basis as the saved 24-node acceptance campaign. The later 64 GB/s profiles have no matched live acceptance measurement; compare there only after rebaselining. Generally, the requirement is tau_new >= 2 × tau_old × R_new/R_old.

**The spare rows can cheaply use the same weights, not arbitrary other weights.** Here “40 spare rows” means additional token work that can fit in the weight-reuse interval. It does not mean 40 unused physical PE rows that can freely run an unrelated network. Adding an independent drafter would require its weights and schedule. Adding forecasting tokens to the same backbone can preserve the base linear weight stream.

For each base projection W, the proposed computation has this form:

\[
Y_v=X_vW,\qquad Y_f=X_fW+g(X_f),
\]

where v denotes verification rows, f forecasting rows, and g is a small learned, draft-only adapter. The large XW operation is shared across the packed rows. The adapter has additional cost and generally cannot be merged into W because it must be disabled for verification rows. Attention, output storage, heads, quantization, and adapter work still grow.

Keep verification attention strictly causal/ancestor-only, with no access to forecasting rows. Forecast rows can read their designated candidate prefix and other permitted forecast rows. Only genuine verified-token KV enters the committed cache. Masked forecasting KV does not become a verified token cache merely because its output token was predicted correctly. All quantization groups must respect these separations.

**The first design is a bounded-row version of joint forecasting and verification.** An initial allocation is 24 verification positions plus four groups of ten forecasting positions. The 24 verification positions must themselves be redesigned to contain a long main continuation, with selected alternatives; retaining a depth-five verification tree would retain the seven-token ceiling.

| Rows | Role |
|---|---|
| 24 | Verify the current long proposal and selected alternatives using the original target |
| 10 | Forecast a continuation from likely acceptance endpoint A |
| 10 | Forecast a continuation from likely acceptance endpoint B |
| 10 | Forecast a continuation from likely acceptance endpoint C |
| 10 | Forecast a continuation from likely acceptance endpoint D |

During pass t, each forecast group uses a prefix hypothesis available at the start of that pass. After verification resolves the actual accepted prefix, choose the corresponding forecast, handling the newly produced correction/bonus token explicitly. The selected tokens remain proposals; pass t+1 verifies them. This is temporal pipelining of one request, not batching independent requests and not using a result before it exists.

The desired advantage over EAGLE is substantial model capacity for forecasting: the spare rows traverse the target backbone rather than a shallow recurrent adapter. Better agreement is a hypothesis, not a consequence of parameter count. Train draft-only adapters on the corrected quantized target, with losses and rollouts emphasizing long surviving prefixes and first-rejection recovery. Later-token accuracy alone is insufficient.

There is direct precedent. [BiTA](https://arxiv.org/html/2401.12522v2) uses frozen-model prompt/mask tokens and separates their attention from ordinary tokens. [Your LLM Knows the Future](https://arxiv.org/html/2507.11851v1) uses draft-only gated LoRA and a small sampler. [TiDAR](https://arxiv.org/html/2511.08923v1) jointly trains diffusion and causal modes and combines next-step drafting with current-step verification. TiDAR changes the backbone; it is not exact acceleration of the original unchanged checkpoint. These mechanisms deserve evaluation here, without transferring their published speedup claims to Sphinx.

**The main obstacle is endpoint coverage.** A fully covered joint scheme drafts a whole next block for every possible current acceptance length. TiDAR's documented row count is K(K+1). At K=16 this is 272 rows, far outside the approximately 64-row inexpensive region. Even K=8 requires 72 rows. Its implementation cannot be transplanted unchanged on the assumption that all its work is free.

The proposed bounded allocation chooses a few likely endpoint/prefix hypotheses, allows variable continuation lengths, and falls back on misses. Endpoints are actual prefix paths, not just integer acceptance lengths. The known correction token may need a cheap conditional sampler or a fallback too.

Use the measured full decoding process to price this. If a forecast is usable with probability q, produces a subsequent mean a tokens when usable, and the miss path produces b tokens with extra cost F, a simplified stationary model is:

\[
\tau=q a+(1-q)b,\qquad R=R_{\rm joint}+(1-q)F.
\]

It wins by 2× only when tau/R >= 2 tau_old/R_old. In practice the state-dependent process must be measured rather than collapsed to this mixture. Static coverage is not enough: the three most common acceptance lengths cover only 58.3% of old 24-node rounds, even before distinguishing different branches at the same length. A predictor conditioned on the current candidates must improve this, or the fallback must remain productive.

Compare at least three allocations: 24 verification + 4×10 forecast rows; 24 verification + 3×12 forecast rows (60 total); and 16 verification + 3×16 forecast rows (64 total). The last trades current branch coverage for longer future blocks. None is a predetermined optimum.

**A second, more speculative design replaces endpoint replication with a small conditional sampler.** The expensive backbone computes 40 forecast representations, but does not irrevocably choose every future token before the verifier decides where it stopped. After verification, a small learned sampler receives the actual accepted endpoint's hidden state, the correction token, and those forecast representations, then proposes a coherent 12–16-token continuation.

The intended benefit is that one set of expensive forecast features can serve several possible acceptance outcomes. This trades repeated full-backbone rows for cheap conditional decoding. It is uncertain whether the representations contain enough information after a substantial prefix correction. They may simply encode the wrong future; that is the central risk to test.

Keep sequential work in the sampler small. Re-reading the full 128,256-token output-head matrix for every sampled token would destroy the intended benefit. Candidate shortlists can be emitted during the already shared head pass, or the sampler can use a separately costed compact vocabulary/head. A shortlist may limit the draft, but must never limit the target's corrective distribution.

Train the sampler on real accepted/rejected prefixes and endpoint changes, not only on clean teacher-forced full acceptance. Use a joint/coherent proposal objective. [Parallel Token Prediction](https://arxiv.org/html/2512.21323v1) is relevant because it uses shared auxiliary variables to coordinate parallel tokens. Its reported Vicuna task-average acceptance of 4.18 also warns against assuming parallel prediction alone achieves the eight-to-ten-token goal.

This design is my higher-risk extension of existing MTP ideas. The first useful experiment is an oracle shortlist/feature test: after selecting the true endpoint, do the forecast candidates contain a long correct continuation? If the oracle cannot recover enough tokens, a lightweight sampler will not solve the problem. If the oracle succeeds but the learned sampler fails, sampler capacity/training is the bottleneck.

**Long, coherent blocks require high conditional prefix survival.** As an illustration only, for K draft tokens with constant conditional survival p, the mean including a guaranteed/correction token is sum from j=0 to K of p^j. For K=12, p=0.80 yields 4.73 tokens, p=0.90 yields 7.46, and p=0.94 yields 9.21. This p is not marginal token accuracy, and the model is not an empirical fit. It shows the magnitude of agreement needed. The point of full-backbone forecasting and a coherent sampler is to improve survival at early uncertain positions as well as lengthen the horizon.

The older full-backbone MTP paper does not already establish the required result: its eight-mask Tulu-3 table reports mean acceptance 3.17 across its tasks and 5.35 on HumanEval. Its “speedup” table uses tokens per generation step, not a Sphinx wall-clock result. The row budget and actual acceptance must therefore be tested rather than inferred from headline numbers.

**A third direction can reach 2× on copying-heavy work without achieving nine tokens on every round.** Retain a compact reliable proposal, but devote most spare rows to a 24–32-token continuation copied from source code, a document, previous generated output, or a structured template. This is a long-span candidate, not another layer of near-root sibling guesses. Verify it under the unchanged target along with the base candidates.

For example, retain 24 base positions and append at most 32 continuation positions plus eight alternatives, merging any shared prefixes. In a deliberately hypothetical 250 ms full round, suppose the long candidate yields 32 committed tokens on fraction q of rounds and misses preserve the old 4.292-token average. Then 2× over the saved baseline requires q >= 21.0%. The assumed hit rate has not been measured; a full greedy span match is much stronger than finding a related passage. It can be realistic enough to test for edits, extraction, repeated boilerplate, and copying, but is not a general-chat prediction. Retrieval, candidate assembly, changed attention and fallback costs must fit that 250 ms budget.

**There is also a training-free comparison worth implementing before a large training run.** Use the spare rows for target-evaluated Jacobi/lookahead hypotheses carried between rounds, rather than new shallow EAGLE siblings. [Lookahead Decoding](https://arxiv.org/abs/2402.02057) is the principal precedent. It can turn otherwise unused target arithmetic into future proposals without an external drafter. It does not permit committing a corrected suffix whose earlier context changed. Only a valid verified prefix is committed. The open question is whether persistent target-refined hypotheses reach the same eight-to-ten-token threshold; existing results do not establish that here.

**Several tempting shortcuts do not provide a valid 2× argument.** Forty extra positions cannot execute forty sequential exact token decisions in one transformer pass: outputs from the final layer are not available as inputs to earlier layers of that same pass. A larger beam at fixed depth cannot exceed its depth cap. A second unrelated model cannot use spare token rows without loading its weights. A corrected earlier token invalidates downstream target KV computed under a different prefix. Rejected hidden states may inform a draft, but are not exact committed state. A naive 16-token fully covered MTP grid cannot be costed as a 64-row pass.

If changing the target checkpoint is allowed, TiDAR-style backbone retraining or structured target compression expands the design space. That would be a separately quality-evaluated model. The frozen-target proposals above are the first line because they preserve the project's existing comparison target in principle.

**The recommended experiment is a direct test of shared-backbone forecasting.** First establish a correct quantization-isolated target and compile mixed causal/forecast masks at 48–64 rows with representative draft-only adapter ranks. Export the real operator schedule and confirm that base weights stream once; account for adapter/head reloads and scratchpad spills. A cheap row count is not sufficient evidence of a cheap graph.

Next, train a modest pilot that forecasts 12–16 tokens from the frozen NF4 target, and record conditional prefix survival, actual endpoint coverage, fallback cost, and corrected end-to-end committed tokens. Evaluate the sparse-endpoint layout and conditional-sampler variant separately. Compare with EAGLE, a separate parallel drafter, and target lookahead on the same prompt set and cost basis. Include initial pipeline fill and draining for short outputs.

Use an explicit stopping criterion: on the saved 32 GB/s basis, a 220 ms complete round needs at least 8.90 mean committed tokens to establish 2× over the old selected result. A nominal nine-token result that excludes miss recovery or controller work does not meet this criterion. If acceptance remains near five, adjust the research direction instead of polishing small kernels and calling that a path to 2×.

The highest-upside general design is **full-backbone forecasting in the spare rows, with exact verification in the remaining rows and a mechanism that avoids quadratic endpoint duplication**. The strongest workload-specific alternative is **very long copy/retrieval continuations**. Both change the amount of useful output a weight pass can support; neither has yet been demonstrated on this implementation.
