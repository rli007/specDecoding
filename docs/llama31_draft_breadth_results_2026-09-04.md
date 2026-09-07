# Llama-3.1-8B conventional draft-model breadth screen

## Outcome

`meta-llama/Llama-3.2-1B` remains the best conventional neural draft. The Sphinx-quantized optimum is fixed `k=12` at 25.98 tok/s (1.791x). The BF16 optimum is `k=5` at 10.17 tok/s (2.530x).

## Candidate gate (`k=8`, one question, 128 tokens/turn)

| draft | parameters | output tok/step | decision |
|---|---:|---:|---|
| `meta-llama/Llama-3.2-1B` | 1.24B | 3.710 | winner; existing five-question K sweep reused |
| `meta-llama/Llama-3.2-1B-Instruct` | 1.24B | 3.160 | rejected at gate |
| `meta-llama/Llama-3.2-3B` | 3.21B | 4.491 | graduated to five-question K={3,5,8} sweep |
| `Axcel7766/Llama3.1-8b-drafter-340m` | 338M | 1.158 | rejected at gate |
| `Axcel7766/Llama3.1-8b-drafter-500m` | 494M | 1.108 | rejected at gate |
| `Axcel7766/Llama3.1-8b-drafter-500m-from-Llama3.2-1b` | 494M | 1.036 | rejected at gate |

## Five-question comparison

| draft | k | output tok/step | quantized tok/s | BF16 tok/s |
|---|---:|---:|---:|---:|
| Llama-3.2-1B | 5 | 4.659 | 24.51 | 10.17 |
| Llama-3.2-1B | 8 | 5.894 | 25.79 | 10.07 |
| Llama-3.2-1B | 10 | 6.587 | 25.95 | 9.85 |
| Llama-3.2-1B | 12 | 7.250 | 25.98 | 9.63 |
| Llama-3.2-1B | 18 | 8.312 | 23.43 | 8.28 |
| Llama-3.2-1B | 32 | 9.331 | 17.66 | 5.91 |
| Llama-3.2-3B | 3 | 3.578 | <=17.71 | <=6.54 |
| Llama-3.2-3B | 5 | 4.981 | <=19.73 | <=6.67 |
| Llama-3.2-3B | 8 | 6.547 | <=19.97 | <=6.26 |

The 3B entries are strict optimistic upper bounds, not scheduled estimates. Even assuming ideal 4-bit/BF16 parameter streaming at 64 GB/s and zero scale, activation, or execution overhead, the 3B model cannot reach the 1B winner. This makes a full 3B Voyager compile unnecessary for the breadth decision.

## Interpretation

- The official 3B model improves `k=8` acceptance from 5.894 to 6.547 output tokens/step, only 11.1%, while containing 2.59x as many parameters.
- The official 1B-Instruct variant is the same size as the 1B base draft but has lower acceptance against the base 8B target, so it is dominated.
- The community 340M/500M checkpoints are tokenizer-compatible and loadable, but their near-one-token-per-step gate results make them unusable here.
- No prompt lookup, tree drafting, adaptive schedule, or other hybrid method was used. Every ranked run is fixed-length, lossless neural speculative decoding.

## Scope and cost

The full comparisons use MT-Bench questions 81–85, both turns, greedy FP16 acceptance on A10G, and up to 512 generated tokens per turn. Gate runs use question 81 and 128 tokens per turn. The five-question Llama-3.2-1B results and Voyager schedules were reused from the prior sweep.

New generation time was approximately 0.27 A10G-hours, excluding model/container loading. Throughput combines measured acceptance with context-512 Voyager schedules; the 3B values are physical upper bounds as described above.

## Artifacts

- Machine-readable comparison: `voyager_out/llama31_draft_breadth_ctx512_20260904/comparison.json`
- New logs: `run_logs/modal/gpu_suite_limit{1,5}_llama31_*`
- Reused 1B comparison: `voyager_out/llama_assisted_k_sweep_ctx512_20260814/comparison.json`
- Modal matrix: `scripts/run_on_modal.py`
- Summarizer: `tools/summarize_llama31_draft_breadth.py`
