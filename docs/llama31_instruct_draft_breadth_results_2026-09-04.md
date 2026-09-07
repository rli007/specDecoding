# Llama-3.1-8B-Instruct conventional draft breadth screen

## Outcome

The best tested conventional draft is `meta-llama/Llama-3.2-1B-Instruct`. The Sphinx-quantized optimum is fixed `k=5` at 19.42 tok/s (1.339x over normal decode). The BF16 optimum is fixed `k=4` at 8.08 tok/s (2.009x).

## One-question gate (`k=8`, 128 tokens per turn)

| draft | output tok/step | decision |
|---|---:|---|
| `meta-llama/Llama-3.2-1B-Instruct` | 4.339 | promoted to full width sweep |
| `meta-llama/Llama-3.2-1B` | 3.084 | rejected: same cost and lower acceptance |
| `meta-llama/Llama-3.2-3B-Instruct` | 5.953 | promoted to bounded comparison |

The base 1B draft is strictly dominated by 1B-Instruct: both have the same execution shape, while the aligned Instruct draft accepts 40.7% more output tokens per target step at the gate. The 3B-Instruct draft accepts the most tokens, so it was retained for a conservative cost-bound check.

## Five-question 1B-Instruct width sweep

| k | output tokens | output tok/step | quantized tok/s | quant speedup | BF16 tok/s | BF16 speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 2998 | 2.965 | 18.01 | 1.241x | 7.93 | 1.973x |
| 4 | 3002 | 3.358 | 18.93 | 1.305x | 8.08 | 2.009x |
| 5 | 2998 | 3.692 | 19.42 | 1.339x | 8.06 | 2.005x |
| 6 | 2998 | 3.904 | 19.25 | 1.327x | 7.81 | 1.942x |
| 8 | 2989 | 4.204 | 18.48 | 1.274x | 7.22 | 1.797x |
| 12 | 2989 | 4.620 | 16.70 | 1.151x | 6.20 | 1.542x |
| 16 | 3219 | 4.991 | 15.30 | 1.054x | 5.49 | 1.366x |

## 3B-Instruct optimistic bound

| k | output tok/step | quantized tok/s upper bound | BF16 tok/s upper bound |
|---:|---:|---:|---:|
| 5 | 4.167 | <= 16.48 | <= 5.57 |
| 8 | 4.998 | <= 15.28 | <= 4.79 |

The 3B entries assume ideal raw parameter streaming at 64 GB/s with zero scale, activation, launch, or other execution overhead. Even this physically optimistic bound loses to the 1B winner, so a full 3B Voyager compile would not change the breadth decision.

## Scope, method, and cost

- Target: `meta-llama/Llama-3.1-8B-Instruct`; Llama 3 chat template and the model's full EOS/EOT token list.
- Workload: MT-Bench writing questions 81–85, both turns, greedy FP16 acceptance on A10G, up to 512 generated tokens per turn.
- Method: fixed-width, conventional neural speculative decoding only. No prompt lookup, tree drafting, adaptive schedules, Medusa, or EAGLE.
- Cost model: context-512 Voyager schedules reused by shape from Llama-3.1-8B and Llama-3.2-1B; Instruct variants have the same execution shapes. The reference PyTorch runner rebuilds KV state and its wall time is not used for ranking.
- Greedy outputs vary slightly across widths because FP16 target verification is batched at different shapes. Throughput is therefore a small-sample workload estimate, not a bit-identical-output claim.
- New generation time: approximately 0.55 A10G-hours, excluding model/container loading.

## Artifacts

- Machine-readable comparison: `voyager_out/llama31_instruct_draft_breadth_ctx512_20260904/comparison.json`
- Logs: `run_logs/modal/gpu_suite_limit{1,5}_llama31_instruct_*`
- Reused hardware schedules: `voyager_out/llama_assisted_k_sweep_ctx512_20260814/comparison.json`
- Modal matrix: `scripts/run_on_modal.py`
- Summarizer: `tools/summarize_llama31_instruct_draft_breadth.py`
