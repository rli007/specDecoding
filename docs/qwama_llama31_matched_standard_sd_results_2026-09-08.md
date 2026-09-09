# Qwama / Llama-3.1-8B matched quantized standard-SD results

## Correction

This is the current comparison basis for Qwama. It uses the same target
configuration and hardware model as the September 7 standard-SD search:

- `mxnf4_attn_head_int6` target and draft cost schedules;
- BF16 norms/softmax and KIVI uint2 KV with a 128-token residual;
- context-cost shape 1024 and a static 2048-slot cache;
- 32 GB/s DRAM, 1.75 MiB scratchpad, 16 banks x 32 B, a 64x64 array,
  and 1 GHz.

The earlier Qwama K sweep used the August context-512, 64 GB/s cost model and
must not be compared directly with the current 160M, 135M, or 1B projections.

## Results

| Workload | Selection | Policy | Output tok/step | Proposal acceptance | Full blocks | Projected tok/s | Speedup |
|---|---|---|---:|---:|---:|---:|---:|
| Writing 81--85 | all-question screen | `heuristic_4_32` | 4.313 | 49.3% | 23.3% | **17.53** | 2.620x |
| Writing 81--85 | best fixed | `fixed_k6` | 3.762 | 49.2% | 33.6% | **16.35** | 2.445x |
| Writing 81--85 | selected on 81--83 | `recent_4_8_0.6` | 3.824 | 55.4% | 33.2% | **17.20** | 2.572x |
| Mixed 86/96/106/116/126 | mixed-set screen | `recent_4_8_0.6` | 3.597 | 51.7% | 28.6% | **16.26** | 2.431x |
| Mixed 86/96/106/116/126 | best fixed | `fixed_k5` | 3.383 | 50.2% | 32.6% | **15.58** | 2.329x |
| Mixed 86/96/106/116/126 | frozen writing-selected | `recent_4_8_0.6` | 3.597 | 51.7% | 28.6% | **16.26** | 2.431x |

The robust result is the writing-training-selected `recent_4_8_0.6`: 17.20
tok/s on writing and 16.26 tok/s without retuning on the mixed set. For fixed
vanilla drafting, use k=6 on writing and k=5 on mixed. Under this cost model the
normal Llama-3.1-8B target rate is 6.688 tok/s.

## Component cost

| Component | N=1 | N=2 |
|---|---:|---:|
| Qwama `mxnf4_attn_head_int6` | 13.072 ms | 13.209 ms |
| Llama-3.1-8B target | 149.525 ms | 148.692 ms |

For the robust writing policy, the average target cost is 155.278 ms/step,
the average draft cost is 67.016 ms/step, and total latency is 58.135 ms per
committed output token.

## Quantized acceptance fix and validation

The earlier failure was misdiagnosed as an activation-codebook gather. A
synchronous CUDA trace showed that the failing operation was the tied embedding
lookup. Qwama's tokenizer exposes pad-token alias ID 128256 while its model
vocabulary has rows 0--128255. Real prompt and target IDs are in range, but the
prefill helper right-padded prompts to a 64-token block with the invalid alias.

The helper now substitutes an in-vocabulary EOS only when a tokenizer's pad ID
is outside the model vocabulary. These right-padding positions are beyond the
last real prompt token and are discarded when the cache is loaded, so the
substitution cannot affect the retained prompt logits or cache.

Quantized `fixed_k12` autoregressive rollout replay passed all ten writing and
all ten mixed turns. The one-turn diagnostic also found no cache differences at
the 128, 256, 384, or 512 boundaries. Raw teacher-forced argmax agreement fell
from 92.32% BF16 to 82.25% quantized on writing, and from 92.37% to 79.36% on
mixed. This is why the corrected throughput is materially lower than the old
BF16-agreement projection.

## Artifacts

- Quantized writing policies:
  `voyager_out/qwama_standard_sd_20260908/policy_search/qwama_mxnf4_attn_head_int6_quantized/all_policies.json`
- Quantized mixed policies:
  `voyager_out/qwama_standard_sd_20260908/diverse5_quantized.json`
- Direct cost probes:
  `voyager_out/standard_sd_search_20260907/costs/qwama/{N1,N2}/`
- Quantized agreement sources:
  `run_logs/standard_sd_search_20260907/results/qwama_mxnf4_attn_head_int6_kivi_turns10_quantized*/`
- Superseded BF16-agreement projections are retained under the corresponding
  `*_bf16agreement*` paths for provenance.
