# Can the spare verifier rows buy 20% more throughput?

Two pilots use the rows differently. The first verifies a small tree, uses early target states to propose new branches, and finishes verification on the expanded tree. The second leaves the tree at 24 tokens and uses 48 rows inside the feed-forward network (FFN). Both compete with the tuned 24-row DFlash + DDTree decoder.

## Basis

Llama-3.1-8B-Instruct at revision `0e9e39f`, DFlash UltraChat at `d3af30d`, the repo's Sphinx mixed fake quantization, and floating-point KV. The GPU code reuses the archived five DFlash feature taps and the checked quantizer. Its target uses `nf4_6` linear inputs and INT6 attention/head inputs as specified by that implementation. Tests use the first turns of MT-Bench 86, 96, 106, 116 and 126, covering writing, roleplay, reasoning, math and coding. Each answer ends at a stop token or 160 generated tokens. The original produced 741 tokens, including its stop token. Eight other prompts (81, 91, 101, 111, 121, 131, 141, 151) provide calibration. The five questions are disjoint from calibration and were reused to assess the follow-up repair.

All Sphinx times are Voyager projections for a 64×64 array, 1 GHz, NF4 at 32 GB/s, 2 MiB scratchpad, 1,024-token prefix and one compiled layer extrapolated across the model. Compiler revision `db08440` has the repo's configurable feed-rate patch at its default 1×. The target cost uses the repo's chain-layout approximation for tree attention. Drafting takes 31.482 ms in this model. Controller work, KV commit/gather, prefill and host overhead fall outside these prices. Five original prompts give 22.92 tokens/s, so the 20% target is 27.50 tokens/s. [Original 24-row compile](../fig2_sphinx_calibrated_20261103/runs/target_nf4_n24_bw32/summary.json) · [Existing cost table](../sphinx_vllm_methods_20261113/sphinx_numbers.csv)

## Four forks from the first 24 rows

The drafter first proposes 23 nodes plus the root. Select four non-root nodes and add up to ten descendants at each. On the GPU the first eight target layers see a packed tree with ancestor-only attention and depth-correct positions. A rank-256 regression estimates the missing DFlash features and the final target state from layer 8. A projected exit probability selects four anchors. DFlash proposes ten descendants from each selected anchor. Final commits are scored against cached sequential greedy tokens. This gives real proposal measurements and an oracle final verifier. The six earlier live quantized-tree checks diverged from the sequential target, so a lossless implementation remains open. [GPU round traces](fork_gpu.json) · [Existing exactness checks](../../CLAIMS.md#b-open-questions-that-can-change-section-a)

| Proposal and anchor choice | Rounds for 741 tokens | Tokens per round |
|---|---:|---:|
| Ordinary DFlash, 24 rows | 166 | 4.46 |
| Ordinary DFlash, 64 rows | 159 | 4.66 |
| Layer-2 retrieval blended with draft scores, four draft-ranked anchors | 165 | 4.49 |
| Layer-8 selector and estimated features, four DFlash expansions | 156 | 4.75 |
| Four draft-ranked anchors with full reference features on the correct path | 132 | 5.61 |
| Best anchor in hindsight with full reference features | 108 | 6.86 |

The last two rows query archived DFlash scores re-anchored at successive reference positions. The hindsight result is a ceiling for these ten-node, best-first, full-feature DFlash extensions. A dynamic program allowing shorter commits also takes 108 rounds. A different proposal model can generate different descendants. The cheap layer-2 comparison projects the first feature tap to 128 dimensions, looks up eight neighbors among 1,167 fit positions, and blends their DFlash distributions with the original draft. The matched draft-score-only control takes 164 rounds. Only on-path proposals need evaluation because each chosen anchor has its own ten-node allocation. [Full-feature replay](fork_oracle.json) · [Low-cost comparison](cheap_fork.json)

The layer-8 version used 34–64 unique rows, averaging 55.5. Even pricing all its rounds at the original 24-row price gives only +6.4%. Splitting the first eight layers into an original-tree pass and a new-node pass gives 255.42 ms/round on average and 18.60 tokens/s, before charging the prediction head or any of the four extra DFlash expansions. This estimate interpolates the saved per-layer costs by actual unique row count and assumes the first pass's states can be retained. At a fixed 64 rows the corresponding round costs 262.81 ms and needs 7.23 tokens to clear +20%. Even the hindsight 6.86 falls short on that schedule. [Pricing calculation](summarize.py)

## Two views through shared FFN weights

For 24 token rows, stack the original FFN input and an elementwise-transformed copy into a 48-row matrix. Both views go through the same physically stored half-width gate, up and down projections. Scale and add the two output rows for each token. Attention and KV still have 24 logical positions. The compiler graph includes the transform, concatenation, both output scales and addition. The scale and add appear after the last named FFN kernel, so we use the change in complete one-layer program latency to price each modified layer. Comparing the complete programs includes those operations on every layer.

The paired program saves 1.373 ms per modified layer. Changing all 32 brings the round from 194.80 to 150.87 ms, or 1.29× throughput at unchanged acceptance. A conventional single-view half-width FFN saves 1.483 ms per layer. The paired path must therefore justify its extra cost through better quality or acceptance. In isolated dense BF16 matrix kernels on one A100-80GB, the median of the three measured layer medians was 0.282 ms for full width, 0.159 ms for one view and 0.175 ms for paired views. This benchmark uses BF16 weights, 24 token inputs, and CUDA events over repeated invocations. End-to-end GPU throughput and native low-bit GPU kernels remain unmeasured. [Paired compile](paired24_manifest.json) · [Complete kernel timeline](paired24_kernels.json) · [One-view compile](half24_summary.json) · [GPU timings and first-pass answers](ffn_gpu.json)

The first repair kept half the 64-neuron groups in every FFN and fitted three diagonal vectors against the original layer outputs. Across the 741 original token positions the intact teacher-forced model agreed with its own saved sequential tokens on 92.0%. The one-view model agreed with the intact teacher-forced model on 49.8%, and the paired repair on 46.4%. Their mean teacher KL was 2.29 and 2.57 nats, respectively. In free generation both repeated fragments or formatting, including the paired marketplace response consisting mostly of blank lines.

The follow-up selected individual neurons, fitted a ridge correction against the teacher's FFN output and folded it into the stored down projection before re-quantization. Six calibration prompts fit the weights. The other two selected a second-view gain per output channel and identified six sensitive layers to keep at full width in both variants. Both use 26 compressed layers and the same selected neurons. Each changed target generated new sequential answers and KV/feature histories. The frozen DFlash drafter was replayed on those new histories to measure the change in speculative acceptance. [Follow-up implementation](folded_repair.py)

| 24-row verification of each model's own output | Original target | One-view repair, 26 layers | Paired repair, 26 layers |
|---|---:|---:|---:|
| Agreement with original teacher on original prefixes | 100% | 60.9% | 59.5% |
| Mean KL from original teacher, nats | 0 | 1.71 | 1.63 |
| Output tokens across five prompts | 741 | 526 | 630 |
| Answers reaching a stop token by the cap | 1 | 3 | 2 |
| DFlash rounds against own sequential output | 166 | 105 | 133 |
| Tokens per round | 4.46 | 5.01 | 4.74 |
| Projected ms/round | 194.80 | 156.25 | 159.11 |
| Projected tokens/s | 22.92 | 32.06 | 29.77 |
| Projected decode seconds for five capped outputs | 32.34 | 16.41 | 21.16 |

The paired repair gains 29.9% in projected raw throughput. The one-view control gains 39.9%. The underlying answers have very different lengths and content. Short repetitive outputs can make DFlash's job easier. The timing measures generation to the cap or a stop token. Quality-adjusted completion latency would require usable completed answers. [Aggregates](summary.json) · [Generated answers and per-prompt scores](folded_gpu.json)

### Direct inspection of the five answers

This is an unblinded inspection of the first 160 tokens, with one example per category. The original also struggles on the reasoning, math and code questions.

| Prompt | Original NF4 target | One-view repair | Paired repair |
|---|---|---|---|
| Marketplace description | Describes bread, spices, vendors calling and stalls | Degenerates into repetition of “perfumes” | Finishes a paragraph but repeatedly says “a unique experience for the senses” and describes smell as a sound |
| Explain a language model and its training data | Explains next-word prediction and unlabeled text | Stops after 20 tokens with a circular definition | Repeats a circular definition and omits the training-data answer |
| Fruit prices | Gives the wrong answer “uncertain” (the answer is true) | Repeats a phrase about a machine | Repeats the three available choices |
| Express x − y | Substitutes correctly but hits the cap before reaching zero | Stops without solving | Rewrites the product equation incorrectly and repeats it |
| Median of two arrays | Begins code that allocates a merged list, violating the space requirement | Restates the prompt in prose | Repeats nested bullet points without an implementation |

Original full-width answers are stored in [ffn_gpu.json](ffn_gpu.json). Stronger repairs and their own greedy generations are in [folded_gpu.json](folded_gpu.json). Inspection explains why the nominal gains fail the comparable-text-quality goal.

## Decision and next experiment

Retire the tested eight-layer fork schedule and both paired FFN repairs. Their controls isolate two different problems. Using early target states raised accepted length too little to pay for the second pass over those layers. Sharing FFN weights across two views lowered weight traffic and kernel time, but the extra view failed to earn its cost against ordinary pruning, and both compressed targets lost basic answer quality. The paired linear transforms are related to BatchEnsemble's low-cost transformations of shared weights. Hardware-aware structured pruning has established baselines such as ZipLM. [BatchEnsemble](https://arxiv.org/abs/2002.06715) · [ZipLM](https://arxiv.org/abs/2302.04089)

The next fork experiment I would prioritize is to choose all 64 nodes **before** starting the target pass. Fit a branch-conditioned scoring head on committed states from the previous round and the current DFlash logits. Train it to preserve long, correct prefixes. Give it a 5 ms incremental cost allowance. At 234.43 ms/round, it needs at least **6.45 tokens per round** against 4.66 for ordinary 64-row DDTree on these five prompts. Test that threshold against ordinary DDTree and the existing fork-aware scorers on fresh held-out prompts before investing in a live decoder. The 6.86 hindsight result uses privileged features and applies to a different candidate generator. [Existing row-selection study](../make_rows_pay_20261130/README.md) · [Fork-aware literature and comparisons](../../deliverables/dse_framing_20261027/related_work_index_2026-10-29.md)

## Reproduce and account for cost

From the repository root, regenerate the aggregate table from saved outputs with `python research/row_pilots_20261130/summarize.py`. The free full-feature replay uses the previous top-k archive via `OMP_NUM_THREADS=1 python research/row_pilots_20261130/fork_replay.py`. The paired compiler manifest records the command and configuration. The separate 24-row one-view run uses the same compiler flags with `profile_target.py --config-json research/row_pilots_20261130/half_width.json`. No model weights are needed for the compiles. [Compiler manifest](paired24_manifest.json)

The Modal entry point is `MODAL_PROFILE=ryan10035869 modal run --env main research/row_pilots_20261130/modal_pilot.py --phase both`. The other phases are `cheap` for the CPU lookup comparison and `repair` for the folded reconstruction. The GPU phases share the existing read-only weights cache, reuse saved reference data and check for completed phase outputs. GPU timeouts are 1,500 seconds, with one A100-80GB and zero automatic retries per invocation.

Estimated campaign compute cost was **$0.49**. The estimate charges each of the six app lifetimes, including three unsuccessful startup attempts, at the full requested resources. The two completed GPU apps ran for 276 and 225 seconds from creation to stop; the CPU comparison took 25 seconds on the same basis. The rate calculation excludes credits, any storage or egress charge, and later billing adjustments. All six apps stopped. [Spend ledger](spend.json) · [Modal prices](https://modal.com/pricing)
