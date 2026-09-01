# Speculative-decoding experiment progress ledger

Last reconciled: 2026-08-31

This is the canonical index of completed software measurements, Voyager
compiler sweeps, combined performance projections, superseded results, and
known missing experiments. Detailed derivations remain in the linked source
artifacts; this document records enough metadata to determine whether two
numbers are actually comparable.

## 1. How to read this ledger

### Evidence classes

- **GPU-MEASURED**: generated-token counts, speculative-step counts,
  acceptance, output text, or judge scores obtained from model execution.
- **VOYAGER-MODELED**: cycles, latency, and DRAM traffic from Voyager's
  analytical schedule.
- **COMBINED PROJECTION**: GPU-measured output tokens/step divided by a
  Voyager-modeled step cost.
- **ANALYTICAL**: operation-count or roofline calculation.
- **ASSUMED**: hardware or system parameter that has not been confirmed on
  Sphinx silicon.
- **INVALID/SUPERSEDED**: retained for provenance but not suitable for a
  current headline.

The central equation is

```text
predicted speedup =
    measured output tokens per speculative step
    * modeled normal-decode latency
    / modeled speculative-step latency
```

No token/s result in this ledger is measured Sphinx throughput. GPU wall-clock
time is not substituted for Sphinx time.

### Status vocabulary

- **Current**: the newest usable result for its exact scope.
- **Directional**: useful for choosing the next experiment, but under-sampled
  or otherwise not publication-ready.
- **Component only**: compiler result without a matching acceptance run.
- **Superseded**: replaced by a better-scoped or corrected run.
- **Invalid**: a discovered mismatch makes the numerical result unusable.
- **Not run**: required experiment for which no result currently exists.

## 2. Current headline results

These rows combine FP16 GPU acceptance with Voyager latency at modeled
context/KV length 512. Quantized rows reuse FP16 acceptance and are therefore
projections pending quantized model execution.

| Target and method | Output tok/step | BF16 step ms | BF16 tok/s | BF16 speedup | Sphinx-quant step ms | Sphinx-quant tok/s | Quant speedup | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Vicuna-7B v1.3 normal | 1.0000 | 219.623 | 4.553 | 1.000x | 74.003 | 13.513 | 1.000x | Current baseline |
| Medusa-1, N=32, heads P=1 | 2.2817 | 255.198 | 8.941 | 1.964x | 142.073 | 16.060 | 1.188x | P=1 is a proposed reorder |
| Medusa-1, N=64, heads P=1 | 2.4039 | 268.497 | 8.953 | 1.966x | 153.352 | 15.676 | 1.160x | P=1 is a proposed reorder |
| Vicuna-7B v1.3 + Llama-160M, standard SD K=5 | 2.5114 | 249.056 | 10.084 | 2.214x | 139.986 | 17.940 | 1.328x | Current matched control |
| Medusa-2 Vicuna-7B v1.5, N=64 | 2.8887 | 268.497 | 10.759 | 2.363x | 153.352 | 18.837 | 1.394x | Official acceptance; shape-matched Medusa cost |
| EAGLE-1 Vicuna-7B v1.3, N=26 | 3.6092 | 301.419 | 11.974 | 2.630x | 170.838 | 21.126 | 1.563x | Official acceptance |
| Llama-3.1-8B + Llama-3.2-1B, standard SD K=5 | 4.7996 | 458.283 | 10.473 | 2.606x | 190.094 | 25.249 | 1.740x | Current Llama control |
| Llama-3.1-8B-Instruct + EAGLE-3, N=60 | 5.1289 | 341.427 | **15.022** | **3.737x** | 181.819 | **28.209** | **1.944x** | Current leader |

Interpretation:

- EAGLE-3 is the current projected throughput and normalized-speedup leader.
- Raw token/s across Vicuna and Llama checkpoints is not perfectly
  apples-to-apples. Speedup against each matching normal baseline is the safer
  algorithm comparison.
- Quantization raises absolute throughput but reduces the speculative
  multiplier. For example, EAGLE-3 changes from 3.737x over BF16 normal decode
  to 1.944x over quantized normal decode.
- The Medusa-1 P=1 rows assume posterior selection occurs before evaluating the
  heads for the next step. The current first-principles decoder evaluates heads
  at P=N.

Primary machine-readable source:
`voyager_out/followups_steps1_3_ctx512_20260816/comparison.json`.

## 3. Shared experiment parameters

### 3.1 Current presentation-aligned Sphinx/Voyager configuration

Source of truth: `docs/sphinx_hardware_parameters.md` and
`tools/voyager_common.py`.

| Parameter | Value | Evidence |
|---|---:|---|
| Matrix array | 64 x 64 MACs | Presentation-stated |
| Matrix-vector width | 128 lanes | Presentation-stated; mapped through `vector_unit_width` |
| Frequency | 1.0 GHz | Conservative use of presentation's 1 GHz+ |
| General scratchpad | 2 MiB | Presentation-stated |
| L2 double buffering | enabled | Presentation-derived |
| Matrix input buffer | 512 elements | Inferred from 24 KiB packed INT6 |
| Matrix weight buffer | 1152 elements | Inferred from 54 KiB packed INT6 |
| Matrix accumulation buffer | 512 elements | Inferred from 64 KiB, 16-bit accumulation |
| Accumulation-buffer double buffering | enabled | Presentation-derived |
| DRAM bandwidth | 64 GB/s | **ASSUMED** |
| DRAM access latency | 100 ns | **ASSUMED** |
| DRAM capacity | 64 GB | **ASSUMED** |
| L2 banks | 16 | **ASSUMED** |
| Bank width | 128 bytes | **ASSUMED** |
| Batch size | 1 | Project scope |
| Layout policy | systolic | Compiler setting |

The Voyager checkout currently present and used by the August compiler work is
`2fc1428b0348da5397243cc458338642b5c49501`.

### 3.2 Quantization configuration

| Operation/data | Mode |
|---|---|
| Linear inputs and weights | `nf4_6`, microscaling block 64, FP8 E5M3 scales |
| Attention matmuls | INT6 microscaling, block 64, FP8 E5M3 scales |
| `lm_head` | INT6 input, `nf4_6` weight, block 64, FP8 E5M3 scales |
| Attention mask | INT1 |
| KV cache in current comparisons | BF16 |
| Activation outlier percentage | unset in current headline results |

The Sphinx presentation's KIVI-style 2-bit KV path has not yet been represented
in the current end-to-end comparison.

### 3.3 Current compiler scope

- Context/KV length is fixed at 512 for headline schedules.
- Token embeddings are precomputed; the embedding lookup/gather is excluded.
- Decoder layers, warm-cache attention, final RMSNorm where noted, and
  `lm_head` are included.
- Full-model quantized compilation is replaced by independent one- and
  two-layer probes and an affine extrapolation:

```text
full metric = L1 metric + (full layer count - 1) * (L2 metric - L1 metric)
```

- Dynamic candidate construction, top-k, posterior checks, accepted-path
  selection, KV compaction, and controller synchronization are excluded.
- Several cached-attention reports return `dram_kv_bytes = 0`; this remains an
  unresolved reporting/modeling issue.

## 4. GPU/software measurement ledger

### 4.1 Shared Modal environment for first-principles runs

Runner: `scripts/run_on_modal.py`

| Parameter | Value |
|---|---|
| GPU | NVIDIA A10G by default |
| Python | 3.11 |
| PyTorch | 2.11.x |
| Transformers | 5.6.2 |
| Precision | FP16 |
| Dataset | MT-Bench questions |
| Primary completed scope | first 20 questions, two turns/question |
| Maximum generated tokens | 512/turn |
| Decode mode | greedy unless explicitly marked typical |
| Results volume | `specdecoding-results` |
| Model cache volume | `specdecoding-hf-cache` |

The full harness now defaults to 80 questions and 1024 tokens, but the
headline runs stored locally and used in the current projections are primarily
20 questions x 512 tokens.

### 4.2 Medusa-1 tree-size acceptance sweep

Models:

- target: `lmsys/vicuna-7b-v1.3`
- heads: `FasterDecoding/medusa-vicuna-7b-v1.3`
- five heads, one residual layer/head
- official Vicuna-7B tree-choice order truncated to the requested total node
  count

Common settings:

- `top_k=10`
- `choice_preset=official-vicuna-7b`
- `verifier=tree`
- eager attention so the custom 4D tree mask is honored
- KV cache enabled
- no slow fallback
- 20 MT-Bench questions, two turns/question, up to 512 new tokens/turn
- CUDA FP16

| Tree nodes N | Greedy output tok/step | Greedy accept length tau | Typical T=0.7 output tok/step | Status |
|---:|---:|---:|---:|---|
| 4 | 1.7436 | 0.7436 | 1.8551 | Current measured acceptance |
| 8 | 1.9108 | 0.9108 | 2.0186 | Current measured acceptance |
| 16 | 2.0728 | 1.0728 | 2.2514 | Current measured acceptance |
| 32 | 2.2817 | 1.2817 | 2.4563 | Current measured acceptance |
| 64 | 2.4039 | 1.4039 | 2.5806 | Current measured acceptance |

Typical-mode parameters additionally use:

- `acceptance=typical`
- `temperature=0.7`
- `posterior_threshold=0.09`
- `posterior_alpha=0.3`
- `top_p=0.8`

Typical acceptance is lossy and should not be combined with the greedy
lossless baseline as if it were the same workload. FastChat single-answer
judging with GPT-4 produced the following means over 40 turns:

| Output | Judge score |
|---|---:|
| Greedy baseline | 6.96 |
| Typical N=4 | 7.59 |
| Typical N=8 | 7.68 |
| Typical N=16 | 7.25 |
| Typical N=32 | 7.44 |
| Typical N=64 | 7.40 |

The judgment file is outside this repository at
`~/Desktop/FastChat/fastchat/llm_judge/data/mt_bench/model_judgment/gpt-4_single.jsonl`.
A matched plain temperature-0.7 baseline was not run, so treat the apparent
quality improvement as directional rather than an isolated effect of typical
acceptance.

Artifacts:

- `run_logs/modal/gpu_suite_limit20/medusa_tree{4,8,16,32,64}_answers.*`
- `run_logs/modal/gpu_suite_limit20/medusa_tree*_typical_t0.7_answers.*`
- per-step normalized logs: corresponding `*.steps.csv`
- per-forward logs: corresponding `*.components.csv`
- representative provenance:
  `run_logs/modal/gpu_suite_limit20/medusa_tree32_answers.run_config.json`

### 4.3 Standard speculative decoding: Vicuna-7B + Llama-160M

| Parameter | Value |
|---|---|
| Target | `lmsys/vicuna-7b-v1.3` |
| Draft | `JackFram/llama-160m` |
| Draft budget | K=5 |
| Assistant schedule | constant |
| Mode | greedy |
| Workload | 20 MT-Bench questions, two turns, up to 512 tokens/turn |
| Device/precision | A10G CUDA FP16 |
| Speculative steps | 3,643 |
| Draft calls | 18,200 |
| Draft calls/step | 4.9959 |
| Accepted assistant tokens | 5,506 |
| Appended tokens | 9,149 |
| Output tokens/step | **2.5114** |

The runner validates:

```text
appended tokens = accepted assistant tokens + one target token per step
target verification width = actual draft calls + 1
```

Artifacts:

- `run_logs/modal/gpu_suite_limit20/assisted_k5_answers.*`
- `voyager_out/vicuna_assisted_sphinx_ctx512_20260816/comparison.json`
- runner: `tools/run_assisted_mtbench.py`

### 4.4 Standard speculative decoding: Llama-3.1-8B + Llama-3.2-1B

| Parameter | Value |
|---|---|
| Target | `meta-llama/Meta-Llama-3.1-8B` |
| Draft | `meta-llama/Llama-3.2-1B` |
| Draft budget | K=5 |
| Assistant schedule | constant |
| Mode | greedy |
| Prompt style | plain, with `User:` and `Assistant:` stop strings |
| Workload | 20 MT-Bench questions, two turns, up to 512 tokens/turn |
| Device/precision | A10G CUDA FP16 |
| Speculative steps | 4,267 |
| Draft calls | 21,197 |
| Draft calls/step | 4.9677 |
| Accepted assistant tokens | 16,213 |
| Appended tokens | 20,480 |
| Output tokens/step | **4.7996** |

This pair is unusually well matched: the 1B model is distilled from the 8B
family, and the base-model prompting/stop behavior can produce long,
predictable continuations. Keep that context attached to the high acceptance
number.

Artifacts:

- `run_logs/modal/gpu_suite_limit20_llama31/assisted_k5_answers.*`
- `voyager_out/llama_assisted_sphinx_ctx512_20260814-004300/comparison.json`
- `docs/llama_assisted_sphinx_results.md`

### 4.5 Llama standard-SD draft-budget sweep

Status: **Directional**, because it uses only MT-Bench question IDs 81--85.

Common settings:

- same Llama-3.1-8B target and Llama-3.2-1B draft
- constant K
- FP16 GPU acceptance
- five questions, two turns/question, up to 512 tokens/turn
- K values: 5, 8, 10, 12, 18, 32

| K | Steps | Output tok/step | Draft calls/step | BF16 tok/s | BF16 speedup | Quant tok/s | Quant speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 1,099 | 4.6588 | 4.9654 | **10.168** | **2.530x** | 24.511 | 1.690x |
| 8 | 855 | 5.8936 | 7.9497 | 10.068 | 2.505x | 25.788 | 1.778x |
| 10 | 765 | 6.5869 | 9.9085 | 9.847 | 2.450x | 25.955 | 1.789x |
| 12 | 695 | 7.2504 | 11.8820 | 9.628 | 2.395x | **25.980** | **1.791x** |
| 18 | 616 | 8.3117 | 17.7695 | 8.279 | 2.060x | 23.428 | 1.615x |
| 32 | 540 | 9.3315 | 31.2926 | 5.909 | 1.470x | 17.660 | 1.217x |

Result: more accepted tokens do not imply higher throughput. BF16 peaks at
K=5 on this subset, while the quantized projection is nearly flat at K=10--12
and peaks at K=12.

Artifacts:

- `voyager_out/llama_assisted_k_sweep_ctx512_20260814/comparison.json`
- `voyager_out/llama_assisted_k_sweep_ctx512_20260814/summary.md`
- runner/assembler: `tools/run_llama_assisted_k_sweep.py`

### 4.6 Official EAGLE-1, Medusa-2, and EAGLE-3 runs

Runner: `scripts/run_followups_on_modal.py`

Pinned upstream revisions:

- EAGLE-1: `996026ef8645b1205f51109c654c5d4a4b7922ab`
- Medusa-2: `e2a5d20c048a9b0a4092e6933c34313687422518`
- EAGLE-3: `cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b`

Common workload: first 20 MT-Bench questions, two turns/question, up to 512
new tokens/turn.

| Method | Target / drafter | Main settings | Steps | Appended tokens | Output tok/step |
|---|---|---|---:|---:|---:|
| Official EAGLE-1 | Vicuna-7B v1.3 / `yuhuili/EAGLE-Vicuna-7B-v1.3` | official static N=26 tree | 2,528 | 9,124 | **3.6092** |
| Official Medusa-2 | jointly trained `medusa-v1.0-vicuna-7b-v1.5` | official 64-node tree, temperature 0 | 2,974 | 8,591 | **2.8887** |
| Official EAGLE-3 | Llama-3.1-8B-Instruct / `EAGLE3-LLaMA3.1-Instruct-8B` | dynamic tree, `total_token=60`, depth 5, top-k 10 | 2,382 | 12,217 | **5.1289** |

Official EAGLE-1 was also run at 20 questions x 1024 tokens for the
local-versus-official differential:

- steps: 2,770
- appended tokens: 10,026
- output tokens/step: 3.6195

Artifacts:

- `run_logs/modal/followups_20260816/`
- `voyager_out/followups_steps1_3_ctx512_20260816/comparison.json`
- `docs/eagle1_sphinx_results.md`

### 4.7 Output-agreement checks

Theoretical greedy verification is lossless relative to the target logits it
computes. Batched/tree forwards can still differ numerically from sequential
forwards, and the current official results are not text-identical on every
turn.

| Comparison | Exact turns | Exact questions | Status |
|---|---:|---:|---|
| Official EAGLE-1 vs its sequential baseline, 512-token scope | 33/40 | 15/20 | Needs first-divergence analysis |
| Official Medusa-2 vs its sequential baseline | 24/40 | 9/20 | Needs first-divergence analysis |
| Official EAGLE-3 vs its sequential baseline | 27/40 | 12/20 | Needs first-divergence analysis |
| Local EAGLE-1 vs official EAGLE-1, 1024-token scope | 4/40 | 0/20 | Local result invalid |

Do not describe the three official runs as bitwise lossless until the first
divergent token has been explained.

### 4.8 Smoke and superseded software runs

| Run | Result | Status/reason |
|---|---|---|
| Tiny no-download decoder smoke | n-gram, Medusa slow/tree, and EAGLE shell produce expected toy tokens | Current smoke |
| Modal smoke, 1 question x 32 tokens | Medusa-64 2.00, assisted K=5 1.78, baseline 1.00 tok/step | Pipeline smoke only |
| Modal EAGLE smoke, 1 question x 32 tokens | Local EAGLE-1 2.78 and typical Medusa-64 2.46 tok/step | Pipeline smoke only |
| July one-question, 16-token Medusa greedy | 1.778 and 2.000 tok/step across two turns | Superseded: severe short-generation bias |
| July one-question, 16-token Medusa typical | 2.667 tok/step | Superseded: incomplete command provenance |
| Local EAGLE-1, 20 questions x 1024 | 3.1193 tok/step | **Invalid**: only 4/40 turns and 0/20 questions matched official |
| HF-assisted differential | Stripped assisted decoding compared step-by-step with HF candidate generation | Current mechanism check |
| Local MPS absolute token/s | approximately 0.02 tok/s in old runs | Invalid for performance: host was swapping model weights |

## 5. Voyager/compiler sweep ledger

### 5.1 Historical single-layer target-width sweep

Artifact:
`voyager_out/milestone1_64gbs/decode_sweep.csv`

Scope:

- Vicuna-7B one decoder layer plus `lm_head`
- cached decode/tree-verification proxy
- Sphinx mixed precision
- context 512
- Voyager `2fc1428b...`
- **historical hardware mapping**: 64 vector lanes and 2.5 MiB scratchpad

| Verification positions N | Scheduled ms |
|---:|---:|
| 1 | 5.800 |
| 2 | 5.959 |
| 4 | 5.990 |
| 8 | 6.036 |
| 16 | 6.129 |
| 24 | 6.222 |
| 32 | 6.314 |
| 40 | 6.406 |
| 48 | 6.499 |
| 64 | 6.667 |
| 96 | 9.493 |
| 128 | 12.452 |

Result: latency is nearly flat through N=64 and becomes compute-bound above
that range. A two-line fit placed the schedule-dependent knee near N=65--66.
This sweep is valuable for mechanism, but its absolute times are not
presentation-aligned.

### 5.2 Historical Medusa-head position sweep

Artifact directory: `voyager_out/milestone3_64gbs_current/`

Scope:

- five Vicuna Medusa heads
- each head: one `4096 -> 4096` residual projection and one
  `4096 -> 32000` vocabulary projection
- historical 64-lane/2.5-MiB mapping
- `nf4_6`/INT6 mixed precision

| Evaluated positions P | Cycles | Scheduled ms | Weight traffic |
|---:|---:|---:|---:|
| 1 | 11,685,804 | 11.686 | 381.2 MB |
| 4 | 12,054,710 | 12.055 | 381.2 MB |
| 8 | 12,097,796 | 12.098 | 381.2 MB |
| 16 | 12,197,948 | 12.198 | 381.2 MB |
| 32 | 12,399,220 | 12.399 | 381.2 MB |
| 64 | 12,798,376 | 12.798 | 381.2 MB |

The P=1 and P=64 costs are close because P=1 maps as a narrow GEMV while P=64
fills the matrix array. Removing 64x logical work only saves about 1.11 ms in
this schedule.

Historical combined result using these heads:

| N | Current-code P=N speedup | Selected-position P=1 speedup |
|---:|---:|---:|
| 4 | 1.538x | 1.542x |
| 8 | 1.670x | 1.675x |
| 16 | 1.771x | 1.778x |
| 32 | **1.872x** | **1.881x** |
| 64 | 1.824x | 1.837x |

These are the source of the frequently cited “Medusa peaks at 1.87x” result.
They must remain labeled historical because the newer presentation-aligned
configuration has a 128-lane MVU and 2 MiB scratchpad.

### 5.3 Historical affine-uint2 Medusa-head experiment

Artifact:
`voyager_out/milestone3_2bit_64gbs_current/heads_sweep.csv`

| P | Historical NF4 ms | Affine uint2 ms | Uint2 weight traffic | Result |
|---:|---:|---:|---:|---|
| 1 | 11.686 | 21.925 | 205.3 MB | Uint2 is much slower |
| 64 | 12.798 | 12.743 | 205.3 MB | Roughly tied |

Voyager lowers affine uint2 through explicit FP16 dequantization rather than a
native low-bit matrix operation. Lower storage precision therefore did not
automatically improve latency. Acceptance with real quantized head weights was
not measured.

### 5.4 Presentation-aligned Medusa P=1 target/tree sweep

Artifacts:

- direct BF16 N=1 full-model baseline:
  `voyager_out/vicuna_bf16_decode_ctx512_20260813-220519/`
- dense BF16 N=1--128 run:
  `voyager_out/medusa_p1_bf16_sweep_ctx512_20260813-231923/`
- BF16:
  `voyager_out/medusa_p1_bf16_selected_isolated_ctx512_20260813/`
- quantized:
  `voyager_out/sphinx_quantized_selected_comparison_ctx512_20260813-235830/`

Scope:

- Vicuna-7B v1.3
- context 512, batch 1
- direct full 32-layer BF16 baseline at N=1
- multi-N target points compiled at one and two layers and extrapolated to 32
- all five heads evaluated at P=1
- BF16 P=1 heads: 23.788 ms
- quantized P=1 heads: 6.281 ms
- current 128-lane/2-MiB hardware configuration

| N | BF16 target ms | BF16 target+heads ms | Quant target ms | Quant target+heads ms | Acceptance available? |
|---:|---:|---:|---:|---:|---|
| 1 | 219.623 | 243.411 | 74.003 | 80.284 | Baseline only |
| 4 | 220.831 | 244.620 | 125.491 | 131.772 | Yes |
| 8 | 222.377 | 246.165 | 126.974 | 133.255 | Yes |
| 16 | 225.426 | 249.215 | 129.926 | 136.207 | Yes |
| 32 | 231.410 | 255.198 | 135.791 | 142.073 | Yes |
| 64 | 244.709 | 268.497 | 147.071 | 153.352 | Yes |
| 96 | 278.221 | 302.009 | 207.310 | 213.591 | No |
| 120 | 327.407 | 351.195 | 254.557 | 260.838 | No |
| 128 | 334.613 | 358.401 | 270.353 | 276.634 | No |

Key observation: the quantized target jumps from 74.0 ms at N=1 to about
125.5 ms at N=4, while BF16 stays nearly flat. This appears to be a compiler
mapping discontinuity between GEMV and small-N GEMM, not an inherent language
model effect. It materially depresses all current quantized speculative
speedups.

### 5.5 Standard-SD target and draft component sweeps

#### Llama-3.1-8B target + Llama-3.2-1B draft

Compiled target widths:

```text
N = 1, 2, 3, 4, 5, 6, 9, 11, 13, 19, 33
```

The dominant widths correspond to K+1 for K={5,8,10,12,18,32}. Rare
EOS-shortened widths are linearly interpolated between compiled anchors.

One-token draft costs:

| Precision | Llama-3.2-1B draft decode |
|---|---:|
| BF16 | 42.244 ms |
| Sphinx quantized | 12.541 ms |

Twenty-question K=5 weighted target costs:

| Precision | Weighted target verification | Weighted draft work | Total step |
|---|---:|---:|---:|
| BF16 | 248.430 ms | 209.853 ms | 458.283 ms |
| Sphinx quantized | 127.796 ms | 62.299 ms | 190.094 ms |

#### Vicuna-7B target + Llama-160M draft

Observed/compiled target widths are primarily N=6, with shortened N={1,3,4}
cases.

One-token draft costs:

| Precision | Llama-160M draft decode |
|---|---:|
| BF16 | 5.500 ms |
| Sphinx quantized | 2.757 ms |

Weighted K=5 result:

| Precision | Weighted target verification | Weighted draft work | Total step |
|---|---:|---:|---:|
| BF16 | 221.579 ms | 27.477 ms | 249.056 ms |
| Sphinx quantized | 126.213 ms | 13.773 ms | 139.986 ms |

The Llama-160M compilation uses a `12x64 -> 6x128` attention-head
repartitioning workaround. Projection shapes and total attention arithmetic are
preserved, but per-head attention shapes are approximate.

### 5.6 EAGLE-1 drafter-width sweep

The official EAGLE-1 steady-state tree has five frontier widths:

```text
P = 4, 8, 8, 3, 2
```

One additional carry-forward call ingests the preceding step's appended
feature/token pairs. The final step of each turn does not pay a carry call.

| P | BF16 drafter ms | Quantized drafter ms |
|---:|---:|---:|
| 1 | 12.022 | 6.029 |
| 2 | 12.016 | 6.193 |
| 3 | 12.033 | 6.204 |
| 4 | 12.050 | 6.213 |
| 5 | 12.067 | 6.217 |
| 6 | 12.083 | 6.225 |
| 8 | 12.116 | 6.254 |

Artifacts:

- BF16: `voyager_out/eagle_drafter_fp16_ctx512_20260816/` and
  `eagle_drafter_fp16_p5p6_ctx512_20260816/`
- quantized: `voyager_out/eagle_drafter/` and
  `eagle_drafter_quant_p5p6_ctx512_20260816/`
- assembler: `tools/summarize_voyager_eagle1.py`

Using official 3.6092 tok/step acceptance:

| Precision | N=26 target | Five frontiers | Amortized carry | Step | Tok/s |
|---|---:|---:|---:|---:|---:|
| BF16 | 229.232 ms | 60.332 ms | 11.855 ms | 301.419 ms | 11.974 |
| Quantized | 133.628 ms | 31.117 ms | 6.093 ms | 170.838 ms | 21.126 |

### 5.7 EAGLE-3 drafter sweep

Model shapes match `yuhuili/EAGLE3-LLaMA3.1-Instruct-8B`. Drafter weights are
random tensors with the official dimensions; this is valid for shape-dependent
scheduling, but calibration values can affect quantization scales.

The official depth-5 configuration performs:

- five frontier forwards at P=10 each;
- one amortized carry forward between steps, with observed P in 1--7;
- one target verification at N=60.

| Component | P | BF16 ms | Quantized ms |
|---|---:|---:|---:|
| Carry | 1 | 13.880 | 3.845 |
| Carry | 2 | 13.817 | 6.028 |
| Carry | 3 | 13.832 | 6.039 |
| Carry | 4 | 13.846 | 6.048 |
| Carry | 5 | 13.861 | 6.059 |
| Carry | 6 | 13.874 | 6.066 |
| Carry | 7 | 13.890 | 6.079 |
| Frontier | 10 | 12.340 | 6.298 |

Combined official EAGLE-3 step:

| Precision | N=60 target | Five frontiers | Amortized carry | Step | Tok/s |
|---|---:|---:|---:|---:|---:|
| BF16 | 266.093 ms | 61.699 ms | 13.635 ms | 341.427 ms | 15.022 |
| Quantized | 144.488 ms | 31.492 ms | 5.839 ms | 181.819 ms | 28.209 |

Artifacts:

- `voyager_out/eagle3_drafter_bf16_ctx512_20260816/`
- `voyager_out/eagle3_drafter_quant_ctx512_20260816/`
- `voyager_out/eagle3_target_ctx512_20260816/`
- compiler script: `tools/voyager_eagle3_drafter_sweep.py`

## 6. Completed sweep matrix

| Dimension | Values completed | Scope/status |
|---|---|---|
| Medusa-1 GPU tree size | N={4,8,16,32,64} | Greedy and typical T=0.7, 20 questions x 512 |
| Medusa-1 historical target width | N={1,2,4,8,16,24,32,40,48,64,96,128} | One layer + `lm_head`, old hardware mapping |
| Medusa-1 presentation-aligned dense BF16 width | N=1--128 | Dense P=1 sweep; affine multi-N target estimates |
| Medusa-1 presentation-aligned selected widths | N={1,4,8,16,32,64,96,120,128} | BF16 and quantized; selected comparison points |
| Medusa historical head positions | P={1,4,8,16,32,64} | NF4/INT6, old hardware mapping |
| Medusa affine-uint2 heads | P={1,64} | Component-only negative result |
| Llama standard-SD draft budget | K={5,8,10,12,18,32} | Five-question directional sweep |
| Llama standard-SD target width | N={1,2,3,4,5,6,9,11,13,19,33} | BF16 and quantized |
| EAGLE-1 drafter width | P={1,2,3,4,5,6,8} | BF16 and quantized |
| EAGLE-1 verification width | N=26 | BF16 and quantized |
| EAGLE-3 carry width | P={1,2,3,4,5,6,7} | BF16 and quantized |
| EAGLE-3 frontier width | P=10 | BF16 and quantized |
| EAGLE-3 verification width | N=60 | BF16 and quantized |
| Official method acceptance | EAGLE-1, Medusa-2, EAGLE-3 | 20 questions x 512 |

## 7. Experiments not yet completed

### Priority 0: validity of current headlines

- [ ] Locate the first divergent output token for official EAGLE-1, Medusa-2,
  and EAGLE-3 versus their sequential baselines.
- [ ] Run actual Sphinx-style quantized model inference and measure acceptance,
  generated text, and quality. Current quantized rows reuse FP16 acceptance.
- [ ] Add a matched temperature-0.7 plain baseline before interpreting the
  typical-acceptance judge scores.

### Priority 0: compiler/cost-model correctness

- [ ] Explain or fix the large quantized N=1 to N>1 scheduling discontinuity.
- [ ] Determine whether `dram_kv_bytes=0` means omitted traffic or only
  misclassification.
- [ ] Directly compile a full multi-layer target or validate the affine
  extrapolation against a full-model schedule.
- [ ] Price candidate construction, top-k, posterior evaluation, controller
  synchronization, and selected-path KV gather/compaction.

### Priority 1: algorithm and hardware sweeps

- [ ] Sweep EAGLE-3 tree size/`total_token`, depth, and top-k/frontier width.
- [ ] Measure EAGLE-3 acceptance at each hardware design point instead of
  assuming the N=60 yield transfers.
- [ ] Sweep drafter/head precision using real weights and record both latency
  and acceptance.
- [ ] Sweep context length and weight costs by the actual context distribution
  observed in generation traces.
- [ ] Sweep assumed DRAM bandwidth and access latency.
- [ ] Export and cost the KIVI-style 2-bit KV representation.
- [ ] Sweep activation-outlier percentage and sparse-unit usage.
- [ ] Measure Medusa acceptance at N={96,120,128} if those points remain useful
  after the quantized mapping issue is fixed.

### Priority 2: final evidence

- [ ] Run the complete 80-question MT-Bench workload at the canonical
  generation length.
- [ ] Report per-category and per-question acceptance variance.
- [ ] Validate major component schedules operation-by-operation against RTL.
- [ ] Replace projected latency with Sphinx silicon measurements when
  available.

## 8. Recommended next execution order

1. **Correctness differential:** find the first differing token and compare the
   relevant target logits, tree/chain position IDs, masks, and cache state.
2. **Quantized acceptance:** run real or faithful fake-quantized EAGLE-3 and the
   Llama standard-SD control on the same questions.
3. **Voyager mapping repair:** resolve the quantized small-N discontinuity and
   KV accounting before adding more algorithm rows.
4. **EAGLE-3 design sweep:** jointly sweep N/depth/top-k and acceptance; optimize
   predicted latency per output token rather than acceptance alone.
5. **Scale the workload:** rerun the selected configurations over all 80
   MT-Bench questions with context-weighted costing.
6. **RTL/silicon validation:** only after the numerator and compiler denominator
   are stable.

Adding another speculative-decoding family is lower value than resolving the
current numerator and denominator uncertainties.

## 9. Required metadata for every future run

Copy this template into a run config or summary:

```text
Run ID and date:
Status: current / directional / component-only / superseded / invalid

Repository:
  specDecoding git commit:
  dirty working tree:
  runner/script:
  exact argv:

Software:
  Python:
  PyTorch:
  Transformers:
  CUDA/device:
  random seed:

Models:
  target ID and revision:
  drafter/head ID and revision:
  tokenizer ID and revision:
  prompt/chat template:
  stop-token/string policy:

Algorithm:
  method:
  greedy/sampling mode:
  tree nodes N:
  head/drafter positions P:
  draft budget K:
  depth/top-k/tree preset:
  temperature/top-p/posterior parameters:
  cache policy:

Workload:
  dataset and source revision:
  question IDs or limit/offset:
  turns:
  max new tokens:
  batch size:

Measured outputs:
  total speculative steps:
  total output tokens:
  accepted draft tokens:
  output tokens/step:
  acceptance histogram:
  exact-output agreement:
  quality/judge result:
  answers/traces/components paths:

Voyager:
  compiler revision:
  graph scope:
  model layer count:
  context/KV length:
  direct full model or extrapolation:
  precision and quantization specs:
  calibration runs/seed:
  hardware configuration:
  cycles and ms:
  DRAM bytes by category:
  scratchpad peak:
  report/Perfetto paths:

Combined result:
  modeled normal baseline:
  modeled speculative step:
  latency/output token:
  token/s:
  speedup:
  break-even output tokens/step:
  omissions/assumptions:
```

## 10. Update protocol

1. Add a new row or subsection; do not silently overwrite a historical result.
2. Store exact parameters in a machine-readable `run_config.json` or
   `comparison.json`.
3. Label GPU measurements, compiler outputs, and analytical extrapolations
   separately.
4. If a run supersedes another, preserve the old artifact and record the reason.
5. Never quote local MPS absolute time or apply FP16 acceptance to quantized
   latency without the word **projected**.
6. Before changing a headline, update this ledger and the machine-readable
   comparison artifact first; plots, slides, and posters should consume those
   sources.

## 11. Primary source index

- Hardware source of truth: `docs/sphinx_hardware_parameters.md`
- Direct full-model BF16 Vicuna baseline:
  `voyager_out/vicuna_bf16_decode_ctx512_20260813-220519/`
- Current official-method rollup:
  `voyager_out/followups_steps1_3_ctx512_20260816/comparison.json`
- Medusa-1 BF16/quantized comparison:
  `voyager_out/sphinx_quantized_selected_comparison_ctx512_20260813-235830/comparison.json`
- Llama K=5 comparison:
  `voyager_out/llama_assisted_sphinx_ctx512_20260814-004300/comparison.json`
- Llama K sweep:
  `voyager_out/llama_assisted_k_sweep_ctx512_20260814/comparison.json`
- Vicuna standard-SD control:
  `voyager_out/vicuna_assisted_sphinx_ctx512_20260816/comparison.json`
- EAGLE-1 component assembly:
  `voyager_out/eagle1_comparison_ctx512_20260816/comparison.json`
- Historical Medusa compiler report:
  `docs/voyager_medusa_results_2026-08-12.md`
- Open compiler issues: `VOYAGER_BUG_REPORT.md`
- Plot provenance: `docs/plots/latency_breakdowns/README.md`
- Modal GPU runners: `scripts/run_on_modal.py` and
  `scripts/run_followups_on_modal.py`
