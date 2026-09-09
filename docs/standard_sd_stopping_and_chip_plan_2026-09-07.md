Standard-SD stopping and the chip deadline — September 7, 2026

**Recommendation: prioritize a small stopping controller around the working Llama-2-7B / Llama-3-8B chip kernels.** The user confirmed those models have run successfully. The remaining compatibility question is whether the newer speculative verification graphs match that working execution path. No physical-chip decoder is deployed by this experiment.

The simplest candidate uses the gap between the draft model's highest and second-highest logits. It requires no new weights or neural architecture. A more effective candidate uses a small lookup table to estimate acceptance from confidence, but may require more verification widths. Context buckets are a reasonable second step. EAGLE tree changes and parallel block drafting carry substantially more integration work.

**What was implemented and measured**

The [stopping tool](../tools/standard_sd_stopping.py) supports a confidence threshold, a top-two-logit-gap threshold, and an acceptance-probability product fitted on tuning data. It checks after proposing a token, so obtaining the stopping signal does not require an extra unpriced draft forward. It can stop after every token or only at selected precompiled widths. The original output-limit and 128-slot fold guards remain in place.

We collected the actual greedy draft continuation after every first mismatch, then reused these branches to screen **96 policies per model, 192 total** locally. All **10,240 committed-prefix predictions, confidences and margins matched the earlier collection**. Collection ran **34,816 neural forwards**. A policy reads only already generated draft scores; target tokens are used afterward for verification. Reading true-prefix scores after a wrong guess would have cheated, so that substitution is explicitly rejected.

Selection used questions 81–83 only. Questions 84–85 were evaluated afterward for three predefined finalist categories: strongest overall, strongest with selected widths, and strongest margin rule with selected widths. These are the existing campaign's held-out questions, not fresh external validation. Every row below uses the same 5,120 target tokens per model and the original 32 GB/s, 1.75 MiB, context-1024, 2048-slot cost model. Cache-bucket savings are not added.

| Setup / rule | All tok/s | Tuning tok/s | Existing held-out tok/s |
|---|---:|---:|---:|
| 7B frozen heuristic 4–32 | 35.32 | 32.41 | 40.83 |
| 7B calibrated survival < 0.3, max 32, every token | **37.19** | **34.46** | **42.21** |
| 7B calibrated survival < 0.3, max 32, selected widths | 35.65 | 32.99 | 40.57 |
| 7B margin < 0.5, max 24, selected widths | **35.90** | 32.91 | **41.58** |
| 8B frozen recent-acceptance 4/12 | 16.56 | 13.81 | 23.61 |
| 8B calibrated survival < 0.5, max 32, every token | **18.49** | **15.25** | **27.17** |
| 8B calibrated survival < 0.7, max 24, selected widths | 17.88 | 14.86 | 25.71 |
| 8B margin < 1.0, max 24, selected widths | **17.63** | 14.54 | **25.85** |

The strongest rules improve the combined projection by **5.3% for 7B** and **11.7% for 8B**. The simpler margin candidates improve it by **1.7% and 6.4%**, respectively. The margin family was selected as an implementation option before held-out scoring; it is not being relabeled as the unconstrained tuning winner. The small 7B gain may not justify much integration effort before the deadline. Start with 8B if engineering time is scarce.

These are **conditional Sphinx projections**, using actual neural draft scores and simulated target verification. They do not prove batched quantized target equivalence or a chip speedup. Initial prefill and the unresolved cache-fold timing correction are excluded, consistently with the reference. New scoring/control receives 10 microseconds per proposed token, including tokens between stopping checkpoints; 0/10/50/100-microsecond sensitivities are saved. Under 100 microseconds, the margin candidates still project 35.74 and 17.60 tok/s. This allowance is not a measured firmware cost.

**How the practical rule works**

Suppose the draft's leading logits are 7.0 and 6.9. Its gap is 0.1: it has two close choices. If they are 7.0 and 3.0, the gap is 4.0: its preference is much clearer. The gap is an empirical predictor of agreement, not proof of correctness.

For the simplest candidates:

1. Draft a token and update the smallest gap seen in this proposal.
2. At draft counts **1, 2, 4, 8, 12, 16, or 24**, stop if any gap has fallen below the configured threshold; otherwise continue, up to the safe cap.
3. Verify the proposed tokens with the target, accept the matching prefix, and commit the target correction/bonus.

The gap thresholds are **0.5 for JackFram-160M/7B** and **1.0 for Llama-3.2-1B/8B** in this small screen. These are logit units, not probabilities, and are specific to the models and precision tested. Both use the same checkpoint mask `0x1011116`. The required verification widths are **N={1,2,3,5,9,13,17,25}**, including ordinary decoding. When the remaining output or residual capacity cannot fit a checkpoint, the controller rounds down to a supported count; it does not pad unsafe speculative nodes.

The [portable C header](../decoders/sd_stopping_controller.h) implements the fold/output cap and this stopping logic. It compiles as C11 with warnings treated as errors. The [host validation](../voyager_out/standard_sd_stopping_20260907/controller_validation.json) checks **9,975 boundary cases** and exactly reproduces the replay's **686 7B and 877 8B step decisions**. This is a host compilation test, not a Sphinx build. Integration still needs a top-two logit reduction, the supported-width kernel dispatcher, and the working decoder's cache commit API.

The stronger calibrated rule fits ten acceptance estimates from confidence bins on tuning questions. It multiplies those estimates across the current draft and stops when the estimated probability of accepting the entire proposal gets too small. That probability product is a heuristic approximation, not an assumption that token errors are truly independent. A small host lookup table suffices; a fixed-point firmware implementation would need its own decision-equivalence check. Hindsight can locate the actual future rejection, but a deployable rule can only predict it from current scores.

**Long outputs: “flatter,” not “flatten”**

The earlier statement meant that long outputs make the benchmark look more favorable. It did not mean standard SD becomes slower later. On these base-model continuations, later tokens are increasingly repetitive and easier for the drafter to match:

| Output positions | 7B draft agreement | 8B draft agreement |
|---|---:|---:|
| 0–127 | 82.2% | 85.5% |
| 128–255 | 93.4% | 89.3% |
| 256–383 | 94.4% | 92.9% |
| 384–511 | 95.4% | 94.2% |

By the final window, 100% of 7B's rolling four-token sequences and about 89% of 8B's had already occurred earlier in that generated answer. This measures repeated short sequences, not literal identity of whole answers. It explains why cheap speculation works especially well in the later portion of this dataset.

We tested the proposed late-output shortening causally, using the frozen adaptive policies but capping their budget after token 256. A cap of four lowers **7B from 35.32 to 27.73 tok/s** and **8B from 16.56 to 15.41**. Caps of eight also hurt; the full set is in [output_position.json](../voyager_out/standard_sd_stopping_20260907/output_position.json). The unchanged-cap control reproduces the original accounting.

Therefore shorten when the current draft becomes uncertain, or when recent acceptance falls—not just because the answer is long. If “in the back” means the later guesses within one proposal, that is exactly what the stopping rule addresses. Near a known maximum output length, the existing decoder already shortens the draft to avoid requesting unused tokens. The future EOS position is not known in advance.

**Cache slots and context buckets, in concrete terms**

A transformer saves attention keys and values for previous tokens so that it does not recompute them on every step. A **cache slot** is the storage for one token position's saved K/V vectors. It is not a byte or a compute core. The full cache generally lives in DRAM; the 1.75 MiB scratchpad holds working tiles.

Consider a cache allocated for 2048 positions, with 1024 already occupied, while we verify a block of 17 input positions:

| Slot range | Contents |
|---|---|
| 0–1023 | Saved context |
| 1024–1040 | Current verification block |
| 1041–2047 | Unused positions, hidden by the attention mask |

A mask prevents unused positions from contributing to the answer. It does not automatically remove their memory reads and arithmetic from a dense compiled graph. Our current profiles still pay for the allocated span.

**Context-bucketed attention** means preparing a small menu of fixed-shape attention programs—such as one covering 1152 positions and a fallback covering 2048—and choosing the smallest one that holds the live context plus the verification block. Both must operate on the same full backing cache, with correct addresses, strides, quantization groups and runtime positions. We retain the complete context; this is not a sliding window or truncation of old tokens.

The audit measured 5–12% target-cost reductions from smaller spans. In this follow-up, the 8B N17/1152-slot case also **successfully emitted actual Voyager protobuf IR**, a 325,509-byte binary. See [codegen_status.json](../voyager_out/standard_sd_stopping_20260907/codegen_N17/codegen_status.json), [IR](../voyager_out/standard_sd_stopping_20260907/codegen_N17/model.txt), and [runner](../tools/check_standard_sd_codegen.py). This is stronger evidence than a schedule report, but it does not verify a shared 2048-slot backing allocation or execute the device backend. Those are the remaining integration checks.

**Verifier correctness and hardware support are different checks**

Verifier correctness asks: **does proposing extra guesses change the target's answer?** In greedy decoding, a correct speculative decoder should reproduce the same deployed target running one token at a time. If the draft proposes A, B, C and the target would produce A, B, X, accept A/B and append X. Discard C's speculative state. A rejected token must not alter earlier attention scales, later committed cache contents, or an irreversible cache fold.

Our EAGLE prototype currently fails that check: all six quantized tree rollouts diverged, and a separate numerical example demonstrates scale contamination across masked speculative values. Standard SD's draft replay validation does not by itself verify the batched target implementation. Use the actual chip's working numerical target as the reference, rather than silently substituting a different precision path.

Hardware support asks: **can the emitted operation and datatype execute on the actual datapath?** BF16 softmax on a BF16 vector unit and a BF16 matrix multiply on an INT6 matrix unit are different requirements.

The local Voyager backend checkout `23e956f05fd587cd9df5b0f6a0e53a81303de601` defines MXNF4 matrix inputs as uint2/int4/int6 in `src/ArchitectureParams.h`; its BF16 datatype is available on the vector unit. Our emitted native verification IR includes `aten::matmul` residual operands of shapes `[1,1,17,128]` and `[1,1,128,128]`, both BF16. They do not directly fit that INT6 matrix configuration. The local backend has a BF16-capable vector matrix-vector routine, which is a possible building block for a row-wise fallback; no such multi-row lowering or performance has been validated here.

There is also a version boundary: the pinned compiler emits the newer `voyager_ir.proto` format; the local backend Makefile still references `param.proto`. This establishes why inspecting that local checkout is not proof that these files can be loaded into the user's already working chip setup. Match the emitted format and datatype route to the backend revision used for those successful runs. This finding does not contradict the user's confirmation that the two models already run.

**Which directions fit the deadline?**

| Direction | New requirements | Priority |
|---|---|---|
| Margin-based standard-SD stopping | Top-two score reduction, small controller, existing verification widths, correct cache commit | **First.** Lowest incremental hardware complexity; portable controller provided. |
| Calibrated confidence stopping | Confidence calculation, small LUT/product, potentially more verification widths | Next if the dispatcher already supports arbitrary short widths. |
| Context buckets | Additional static programs sharing the same cache addresses/layout | Second hardware optimization; IR emission passed, integration untested. |
| Shorter drafts solely late in the answer | Budget cap in controller | Easy, but the measured direction is unfavorable. |
| Attention fusion / cache precision changes | Compiler transformations, supported numerical route, renewed equivalence checks | Do only what is needed to reuse or repair the working verifier before broad optimization. |
| EAGLE or larger standard-SD trees | Branch masks, logical positions, feature handling for EAGLE, verified-path gather, scale isolation | Higher risk before the deadline; current EAGLE correctness failure remains. |
| Parallel block drafting | Matched trained drafter, target feature export, block attention graph, quantization and new validation | Separate follow-up project. |

**Parallel block drafting**

Conventional drafting generates token 1, feeds it back to predict token 2, then repeats. Each sequential pass rereads draft weights. A parallel block drafter predicts several future positions together in one neural forward pass; the target then verifies the block as usual. It needs a model trained for that task.

[DFlash](https://arxiv.org/abs/2602.06036) conditions such a block drafter on target hidden features. An [8B-Instruct adapter](https://huggingface.co/z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat) exists, which could avoid training from scratch for that matching target. It is not established as compatible with the base-model searches here. Implementation would require loading a matched adapter, exporting its required target features, preparing masked future slots and its attention mask, quantizing/lowering the new draft graph, and validating target verification and cache updates. GPU speedups from the paper are not Sphinx projections. This is promising because drafting dominates standard 8B's cost, but it is more work than the controller already tested.

**Validation, cost and artifacts**

Eight Python stopping/replay checks passed. The portable controller passed the C compilation and decision comparisons above. Neural collection matched all original committed-prefix statistics. One representative verifier emitted IR. No SystemC, RTL or physical-chip execution was performed for these changes.

The two timed A100 collection calls cost approximately **$0.43** using the campaign's resource rates. An initial runner import failed before collection; its startup time is unmetered here. The estimate excludes startup/build/storage and is not an invoice. Both experiment apps were stopped. No local prompts or traces were uploaded; the collector reused the user's existing cloud results.

Detailed outputs: [7B screen](../voyager_out/standard_sd_stopping_20260907/jack160.json), [8B screen](../voyager_out/standard_sd_stopping_20260907/llama1b.json), [output-position study](../voyager_out/standard_sd_stopping_20260907/output_position.json), [C controller validation](../voyager_out/standard_sd_stopping_20260907/controller_validation.json), [Modal runner](../scripts/run_standard_sd_stopping_on_modal.py).

For the immediate integration, use the existing known-good chip verifier and bring up the **8B margin controller** against it first. Compare tokens and committed KV state with ordinary decoding on a few rejection and fold-boundary cases, then measure throughput on the same workload. Add the 7B controller only if the shared integration is cheap; its current gain is small. Promote context buckets after they pass the same checks with shared backing storage.
