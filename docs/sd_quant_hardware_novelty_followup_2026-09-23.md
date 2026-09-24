# Novelty screening: precision has a memory

September 23, 2026. Follow-up to the [initial notebook](sd_quant_hardware_research_notebook_2026-09-23.md). **New Modal spend: $0.00; zero Modal jobs.** All new experiments used local CPU inference and previously cached weights. [Budget record](../voyager_out/research_novelty_20260923/budget.json).

**Recommendation:** investigate precision allocation according to the future lifetime of the state it creates. Keep quantized verification correctness as a required foundation. Deprioritize scale-sharing alone and precision-disagreement branching. The new cache-refinement prototype is a distinct mechanism worth having tested, but it does **not** yet establish a competitive new decoding method. None of this round's results is a measured accelerator speedup.

The strongest finding is causal: changing precision for eight draft steps changes later predictions after execution returns to the same A4 configuration. Restoring the original KV cache erases the effect. Consequently, a controller that estimates acceptance solely from current precision, draft length and hardware can miss a material state variable: **the precision history of the cache**. This is a better starting problem than another generic mixed-precision sweep.

![Novelty screens](../voyager_out/research_novelty_20260923/novelty_screen.png)

## What would actually be new?

The contribution must be more specific than combining three established techniques. The following comparisons changed the proposed scope:

| Closest prior work | Established idea we should credit | Narrow question still worth testing |
|---|---|---|
| [QSpec](https://aclanthology.org/2025.emnlp-main.240/) | Different activation precision for draft/verify, shared weights and cache reuse | Can an **external** drafter buy durable improvements to its own state without executing a high-precision target-equivalent forward? |
| [QuantSpec](https://arxiv.org/abs/2502.10424) | Hierarchical cache precision and full-precision residual buffers that handle rejection | How does the precision used to **produce** a draft cache entry affect future acceptance, separately from its storage bit width? |
| [SPEQ](https://arxiv.org/abs/2510.18525), [SPECTRA](https://arxiv.org/abs/2609.24847) | Bit sharing and reconfigurable hardware; tensor/vector execution choices | When should a scratchpad retain pre-quantization draft activations for later accepted-path refinement? |
| [Verification-Aware Training](https://arxiv.org/abs/2608.30135), [acceptance-aware optimization](https://arxiv.org/abs/2609.24150) | First rejection, survival and acceptance length already inform training | Credit a precision intervention for **future rounds**, including cache persistence and repair cost, rather than claim a new acceptance loss |
| [LLM-42](https://arxiv.org/abs/2601.17768) | Shape-consistent verification and rollback address floating-point nondeterminism | Separate quantizer visibility violations from reduction-order effects; do not claim that numerical determinism itself is new |
| [DeepSeek-V4 tree adaptation](https://arxiv.org/abs/2609.24698) | Branch-specific compressed states and accepted-path refresh | Exact equivalence classes of quantization scales are narrower than generic compressed-state isolation, but our measured extra reuse is small |
| [H-Spec](https://arxiv.org/abs/2609.24197) | A parallel drafter can avoid a private draft KV cache using target context | Limit the proposed mechanism to drafters with meaningful private state; a cache-free architecture is an important competing design |

Also identified: [TransKV, primary preprint PDF](https://d197for5662m48.cloudfront.net/documents/publicationstatus/307056/preprint_pdf/197af17fbcff12ca9844d78e933bd197.pdf). Its indexed abstract describes committed/pending KV separation under paged memory. Full-text retrieval failed, so this is a flagged overlap requiring review, not a fully audited comparison. Generic transactional buffering should not be presented as our invention.

The searches did not identify an exact match for **accepted-path K/V reprojection from retained pre-quantization inputs of an external draft**. That is a provisional novelty boundary, not proof of first publication. Memoization, mixed precision, cache repair, and selective recomputation individually are established techniques.

## Experiment 1: sharing by numerical scale state

**Mechanism.** For a logical token group `g`, output channel `c`, and query node `u`, compute the INT6 scale using only ancestors visible to `u`. Nodes with the same rounded scale may reuse encoding work for common cells. The key is `(logical group, channel, rounded scale)`; ancestry masks remain separate. Equal scales never make a sibling visible.

This is more specific than copy-on-write buffering: it tries to share computation across different branches because their **numerical states** coincide. Completed committed groups are reused directly. Existing prefix encodings are credited to both methods.

The numerical target for this experiment is deliberately explicit: an FP32 `JackFram/llama-160m` with FP32 Q/K and a Voyager-compatible INT6 V-operand quantizer, group size 64 along logical token positions, E5M3 scales and BF16 lookup intermediates. Each attention row uses its own visible prefix. This is **not** KIVI's delayed residual-fold policy or a fully quantized production Llama target.

We ran all 12 layers on 14 cases: two real token streams, prefix lengths 31/63/64/65/127, and binary/chain/wide candidate layouts. Alternatives are real vocabulary tokens taken from the continuation, but are not quality-optimized draft trees. We also reversed physical node order and compared independent sequence forwards.

| Check | Result |
|---|---:|
| Candidate nodes across full-model cases | 196 |
| Factored versus canonical tree logits, same reduction schedule | Bitwise equal in all 14 cases |
| Unsafe physical token grouping | 2/196 next-token argmax changes |
| Independent sequence comparisons | 0/156 argmax changes; max logit error 0.01966 |
| Reversed physical packing | 0/196 argmax changes; max logit error 0.03839 |
| Property suite | 504 FP32/BF16 prefix-view comparisons, 36 packing checks, 42 accepted-path extractions passed |

The nonzero sequence/repacking errors matter: exact encoded cells do not make differently shaped floating-point model executions bitwise identical. The implementation fixes multiplication layout and reduction order when comparing the two same-shape backends. We therefore claim exact factoring of the quantizer under that contract, **not universal lossless sampling across kernels**.

**The strong baseline kills the apparent large win.** Naively rebuilding every prefix requires 78,612,480 encoded values. Sharing requires 2,886,019, which could be advertised misleadingly as 27.24x less work. However, branch-local incremental reuse already needs only 2,933,029. The real additional reduction is **1.60%**. The proposed one-byte routing representation totals 2,488,320 bytes across the campaign, against only 35,258 bytes of saved packed INT6 codes. These totals are workload sums, not peak SRAM requirements; a native design could compress routing. They still make a standalone speedup claim unconvincing.

**Decision:** retain the legality rule and numerical test harness; do not make cross-branch scale sharing the headline architecture without a substantially different workload or representation. [Implementation](../tools/research_scale_state_sharing.py), [data](../voyager_out/research_novelty_20260923/scale_states.json), [tests](../tools/test_research_scale_state_sharing.py).

## Experiment 2: precision disagreement as a source of branches

**Mechanism.** Execute one common W4A4 draft trunk, then evaluate a shared W4 vocabulary head using A8 and A4 hidden inputs. Keep the A8 top token. Choose a distinct backup using the A4 logits or `z8 + λ(z8 − z4)` for `λ ∈ {0, 0.5, 1, 2, 4}`. This tests whether quantization response supplies useful alternatives outside ordinary top-2; `λ=0` is exactly that baseline.

The diagnostic integer format uses symmetric block-32 quantization and upward-rounded power-of-two scales. Attention, accumulation and cache storage remain FP32. This is not Voyager NF4, OCP MXINT8, or a measured low-bit kernel. Qwama's tied embedding is preserved; only its separate head copy is quantized.

Each model used 1,280 teacher-forced positions: writing questions 81–83 for selection, writing 84–85 and mixed questions 86/96/106/116/126 for evaluation. These evaluation questions have been used previously; they are not a pristine final test set. Jack160 uses its Llama-2 target fixture; Qwama uses its base-Llama-3.1 target fixture. Their absolute coverage numbers should not be pooled.

| Draft | Training-selected backup | Evaluation ordinary top-2 coverage | Evaluation selected coverage |
|---|---|---:|---:|
| 160M | `λ=0`, the baseline | 700/896 | 700/896 |
| Qwama 0.5B | `λ=0.5` | 732/896 | 730/896 |

The A4-only backup also loses. Some alternatives rescue tokens outside top-2, but lose other useful second choices. An extra head projection is not free merely because weights could be reused in a fused implementation.

**Decision:** reject this candidate in its current form. It has no held-out coverage gain to pay for extra computation. [Implementation](../tools/research_precision_branches.py), [160M data](../voyager_out/research_novelty_20260923/precision_branches_jack160.json), [Qwama data](../voyager_out/research_novelty_20260923/precision_branches_qwama.json).

## Experiment 3: precision has a persistent cache effect

We used the same diagnostic W4/A4/A8 format on the real 160M model. Starting from identical A4 history, raise selected projection inputs to A8 for eight cached steps, then return to A4 for 56 steps. Tokens are teacher-forced from the fixed target path, but the KV cache is actually produced and mutated under each precision policy. No static trace splicing is used.

The comparison isolates **cache production precision**, not KV storage quantization: storage remains FP32. Q/O is a useful equal-MAC-count control for K/V on this MHA model; this equality does not hold automatically for Qwama's GQA.

Across the seven evaluation questions, all measurements below concern the 392 steps **after** the precision pulse ended:

| Eight-step intervention | Matches after pulse | Difference from A4 | Changed argmax predictions |
|---|---:|---:|---:|
| None | 288 | — | — |
| All decoder linears A8 | 297 | +9 | 73 |
| K/V projection inputs A8 | 298 | +10 | 76 |
| Q/O projection inputs A8 | 293 | +5 | 65 |
| Only layer 4 A8 | 296 | +8 | 65 |
| All-A8 pulse, then restore original cache | 288 | 0 | 0 |

The +10 K/V result is a 2.55 percentage-point agreement increase, with a paired-question 95% interval of approximately **[-0.77, +5.87] percentage points**. It is not statistically decisive. All four pulse-benefit intervals include zero. The stronger conclusion is the causal persistence, including beneficial and harmful changes, and the reset control.

A second comparison holds current computation at A8 while changing only initial A4/A8 history. Predictions differ at **68/640 positions** across the ten questions. Thus “A8 draft acceptance” is not a unique scalar independent of how the cache was constructed. This is an experimentally supported state variable, not an assertion that every precision pulse helps. [Implementation](../tools/research_precision_memory.py), [data](../voyager_out/research_novelty_20260923/precision_memory.json).

## Experiment 4: refine accepted state instead of every speculative token

**New prototype.** During cheap drafting, retain the pre-quantization input shared by each layer's Q/K/V projections. After verification, discard rejected-path activations. Reproject only accepted inputs through W4 K/V weights using A8 inputs, apply the corresponding RoPE positions, and patch the **draft** cache. The MLP, attention and vocabulary head are not replayed. The target is untouched.

This produces a new approximate draft state. Because retained inputs came from the low-precision trajectory, it does **not** reconstruct a canonical all-A8 forward. That limitation is central to assessing the method. Unlike a self-speculative scheme, it does not assume that the target can donate compatible K/V tensors to the external drafter.

First, a one-time eight-token refinement changed future matches by +9/392 for K/V and +6/392 for V-only. Cache-reset controls again erased the effect. The intervals include zero. [Pulse data](../voyager_out/research_novelty_20260923/commit_refinement.json).

Then we executed **120 greedy draft-rollout configurations**: six precision/refinement policies × two proposal lengths (`k=4,8`) × ten questions, each emitting 128 target tokens. Draft candidates, including rejected suffixes, were actually generated; cache cropping, full-accept catchup, correction tokens and accepted-path repair were executed. Verification used the saved deterministic target trajectory as an oracle, so this measures draft behavior and operation counts, **not target execution time**. All runs reproduced that trajectory. This is not a sampling-distribution experiment.

| Evaluation policy | Verification rounds, k=4 | Draft forward calls, k=4 | Verification rounds, k=8 |
|---|---:|---:|---:|
| Uniform A4 | 345 | 1,452 | 301 |
| Uniform A8 | 297 | 1,285 | 236 |
| K/V inputs always A8 | 333 | 1,409 | 281 |
| V inputs always A8 | 352 | 1,484 | 296 |
| Accepted K/V refinement | 333 | 1,412 **plus repair** | 289 |
| Accepted V refinement | 343 | 1,445 **plus repair** | 302 |

These are 896 emitted tokens per policy/length. Refinement improves over A4, but K/V-always-A8 is a stronger comparison: at k=4 it gets the same number of rounds with fewer forwards and no replay, while k=8 has fewer rounds. Uniform A8 reduces rounds further. The costs of those different precisions still depend on the accelerator.

We therefore screened two explicit idealized endpoints. A weight-bandwidth endpoint charges equal W4 weight reads per draft call plus reread repair weights. A bit-serial compute endpoint charges twice the arithmetic for A8 versus A4, with the head already A8. Both include rejected work and non-final catchup. Both omit launch, vector, routing and activation-stash overheads. Target verify/AR time is assumed flat across widths, and its ratio to a baseline draft call is swept over 2/5/10/20/50. **AR is an available baseline.** Precision policy and k are selected on the three training questions separately for each regime.

Refinement achieves 0.81–1.04x the throughput of the training-selected existing baseline across these ten assumptions. The best-looking point is +3.57% in the bit-serial endpoint at ratio 10, but a simple K/V-always-A8 configuration is still faster on evaluation; the gain there reflects which baseline generalized best. Refinement loses to the post-hoc existing-policy envelope at **every** tested point. The post-hoc envelope is a diagnostic, not a deployable held-out selection procedure. These estimates do not warrant an end-to-end speedup claim. [Rollout code](../tools/research_commit_refinement_sd.py), [aggregated results](../voyager_out/research_novelty_20260923/summary.json).

## The next defensible project

**Problem statement:** how should a heterogeneous accelerator allocate precision to short-lived speculative computation versus persistent draft state, when precision changes future acceptance through the cache and state refinement competes for SRAM, memory bandwidth and vector/tensor execution?

The specific research hypothesis is **lifetime-weighted precision**: a precision intervention should receive credit for all subsequent committed tokens affected by the state it writes, while paying for discarded speculative work, activation retention and repair. A suitable state includes cache age, production precision and past repair actions. A memoryless `acceptance = f(current bits, k)` model should be an explicit ablation, not the only planning model.

Three routes remain worth investigating, with clear failure conditions:

1. **Predict durable value before spending precision.** Train a small selector for which layer/head/block should receive an A8 write or refinement, using measured future committed-token benefit. Compare against always-A8, uniform K/V or V upgrades, current-step margin gating, and a state-history-blind selector. The new contribution would have to be inter-round state credit and measured hardware savings; first-rejection awareness alone is already prior art.
2. **Retain a small repair representation in scratchpad.** Test whether recorded residual inputs or a compact correction can improve accepted draft state at much lower cost than full K/V reprojection. Selection and correction must be trained on separate data. Do not assume a low-rank correction works: it is an untested hypothesis, and incoherent partially repaired states may hurt agreement.
3. **Compile numerical legality with execution cost.** Specify scale support and reduction order as part of quantized verification's contract, then choose legal chain/tree/tile layouts. The full-model failure here motivates a correctness contribution; scale sharing alone does not currently justify special hardware.

For Qwama's actual dimensions, retaining eight FP32 QKV inputs across 24 layers needs **672 KiB**; BF16 would need **336 KiB**, but that storage conversion was not validated in these probes. K/V reprojection has 5,505,024 weights: **2.625 MiB at nominal W4**, excluding scales/packing. At the requested 64 GB/s that weight stream alone is a **43.0 µs ideal lower bound**; 44,040,192 MACs at 8.192 TOPS gives a **10.75 µs compute lower bound**. Actual cost is at least the larger bound and also includes quantization, RoPE, transfers and control. These are analytic Qwama estimates, not timings imported from the 160M experiment. Its narrow GQA K/V projections make it a sensible next real-runtime test; the MHA probe is not a performance proxy.

The 2 MiB scratchpad constraint now has a concrete role: retaining activations for future repair consumes capacity that could otherwise hold weights, residual cache or double buffers. Test CPU/GPU controls and a programmable accelerator with separate tensor/vector resources; Sphinx can supply compiler sensitivity points. Do not assume a commercial device has native support for this diagnostic W4A8 format or call the current results MXINT8.

**No-brainer baseline:** finish the existing matched Qwama NF4-versus-INT6 decoder-activation comparison before implementing a complex controller. Earlier compiler results made that precision upgrade almost free on the tested schedule. If uniform higher activation precision is effectively free on a device, dynamic activation precision needs a different benefit to justify itself.

**Decision gate:** spend on larger GPU/accelerator trials only after a candidate beats the strong baselines on fresh prompts, with real mixed histories, retuned k, exact target semantics, and all state-management costs included. This round found a sharper problem and ruled out weak mechanisms; it did not establish a publishable novel speedup.

## Reproduction and artifacts

```bash
python tools/research_scale_state_sharing.py
python -m unittest tools.test_research_scale_state_sharing
python tools/research_precision_branches.py --model jack160
python tools/research_precision_branches.py --model qwama
python tools/research_precision_memory.py
python tools/research_precision_memory.py --late --output voyager_out/research_novelty_20260923/commit_refinement.json
python tools/research_commit_refinement_sd.py
python tools/research_commit_refinement_sd.py --policies v8 --output voyager_out/research_novelty_20260923/commit_refinement_sd_v8.json
python tools/research_commit_refinement_sd.py --k 8 --output voyager_out/research_novelty_20260923/commit_refinement_sd_k8.json
MPLCONFIGDIR=/tmp/matplotlib python tools/report_research_novelty.py
```

The scripts record cached model revisions and input-file hashes. Models and target fixtures must already be available. The separate V8 file records the extra control added during this campaign; the current default rollout command includes it, and the report checks and deduplicates identical results. [Machine-readable summary](../voyager_out/research_novelty_20260923/summary.json), [exportable figure](../voyager_out/research_novelty_20260923/novelty_screen.pdf), [artifact hashes](../voyager_out/research_novelty_20260923/manifest.json).
