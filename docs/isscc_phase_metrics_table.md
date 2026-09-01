# ISSCC phase metrics: prefill, decode, and averaged results

Reviewed 2026-08-25. This table deliberately excludes static hardware rows.
`N/R` means not reported. `Derived` values are calculations from a paper's
raw number, not numbers printed by the authors.

## Phase-metric table

| Work and evaluated model | Prefill / first-token result | Decode result | Average or unsplit result | Energy result | Denominator and essential caveat |
|---|---|---|---|---|---|
| **ISSCC'25 23.1 T-REX** — ViT-B / RD-NMT / S2T-M / BERT-L | N/A; paper does not report LLM prefill | N/A; paper does not report autoregressive LLM decode | Reported system token latency: 567 / 68 / 233 / 475µs/token | 3.662 / 0.407 / 1.645 / 3.946µJ/token | Non-generative transformer workloads. Dynamic batch is 1, 2, or 4 inputs according to input length. Latency and energy use different operating points. |
| **ISSCC'25 23.8** — GPT-2 Small / OPT-1.3B / LLaMA-2-7B | N/R | No separately labeled TTL | Figure's raw `Latency (ms)`: 40.3 / 419.4 / 2139 single-chip; 6.72 / 68.9 / 356.5 with 6 chips | 3.11 / 36.2 / 194.1µJ/token, author-labeled system level with EMA | Paper references a 1024-token generation but does not state the latency denominator clearly. Total-generation interpretation is power-consistent; per-token interpretation is not. External-memory parameters are absent. |
| **ISSCC'26 31.1** — Vicuna-1B / LLaMA-2-7B / LLaMA-3-8B | Prefill latency and energy separately: N/R | Reported throughput: 135.69 / 17.82 / 14.08 token/s. Derived latency: 7.370 / 56.117 / 71.023ms/output-token | N/R | 18.26 / 123.41 / 151.59mJ per paper-denominator token | Throughput denominator is output length/decode latency. Energy denominator is total energy/(prompt + output tokens), so it is not energy per generated token. Four chips in parallel. |
| **ISSCC'26 31.2 Revolver** — LLaMA-3-8B-Distilled | Prefill energy: 837.9mJ/inference. Derived at input length 256: 3.273mJ/input-token. Prefill latency: N/R | PAPS-8/3: 979.8ms/token = 1.0206 token/s. PAPS-8/4: 1197.8ms/token = 0.8349 token/s | N/R | Decode energy/token: N/R | The screenshot's 3.27 and 1.02 are derived values with different denominators. Faster PAPS-8/3 loses 4.7 GSM8K accuracy points; PAPS-8/4 loses 1.3 points. |
| **ISSCC'26 31.3** — LLaMA-2-13B / LLaMA-2-7B / LLaMA-3.2-3B | N/R | No separate FTL/TTL. For a 1024-token generation: total latency 2628 / 1432 / 621ms; derived per-token latency 2.566 / 1.398 / 0.606ms; derived throughput 389.65 / 715.08 / 1648.95 token/s | Same 1024-token generation; these are accelerator-level averages, not serving measurements | 267.1 / 130.9 / 51.6µJ/generated-token | Latency is at peak-performance point; energy is at best-efficiency point. The implied throughput is not credible with ordinary off-chip weight streaming; external-memory bandwidth is not specified. |
| **ISSCC'26 31.8** — Gemma-3-1B / Phi-2-2.7B / LLaMA-2-7B | FTL for input length 1024: 108.3 / 287.2 / 703.8ms. Summary average: 105.4 / 279.4 / 684.9µs/token; multiplying by 1024 reproduces FTL, so this is strongly inferred to be amortized prefill/input-token latency | TTL: 33.9 / 89.7 / 220.0ms/token. Derived throughput: 29.499 / 11.148 / 4.545 token/s | Prompt 1024 followed by 50 generated tokens. SD produces four tokens/iteration in the TTL setup | 15.2 / 44.9 / 112.2µJ/token, averaged over 1024 tokens at the energy-efficiency point | Average-token latency is not TTL. Token energy pairs dimensionally with the average-token metric, not with TTL. DBTM is lossy; LLaMA-2-7B accuracy drops 0.3 point. |
| **Sphinx / this work deck** — LLaMA-3.1-8B quality evaluation | N/R | N/R | N/R | N/R | Deck reports quality and hardware targets only. Any Voyager value must be labeled compiler projection, batch/context, and acceptance-source assumptions. |

## Conditions and parameters

| Work | Precision at the phase result | Batch / parallelism | Prompt and output lengths | Operating point | External-memory treatment | Quality condition |
|---|---|---|---|---|---|---|
| ISSCC'25 23.1 | Hardware supports INT4/8/16; application MM evaluation is INT8/16 | Dynamic batching: batch 1 for length 65–128, batch 2 for 33–64, batch 4 for ≤32 | Maximum input 128; dataset-dependent lengths | Latency at highest V/f; energy at most-efficient V/f | LPDDR3 latency/energy estimated | Four non-LLM transformer benchmarks; do not label as LLaMA |
| ISSCC'25 23.8 | A BF16; W INT8 with ABAF | Raw result single chip; parenthetical latency uses 6 chips in parallel. User batch N/R | References generation of 1024 tokens; exact latency denominator ambiguous | System-table operating point not unambiguously tied to the 1V/460MHz on-chip plot | Claims EMA included, but BW/energy assumptions N/R | PPL: 30.85 (+0.90), 15.50 (+0.88), 5.66 (+0.19) |
| ISSCC'26 31.1 | TLM W4A8; DLM W4A8 with 2-bit/value BVQ | 4 chips working in parallel; user batch N/R | Normalized comparison uses average prompt 454, output 512; own MT-Bench lengths vary | On-chip measured at 1.40V/285MHz | Modeled LPDDR3 included | PPL: Vicuna 9.41 (+0.23), LLaMA-2 5.68 (+0.21), LLaMA-3 6.71 (+0.57) |
| ISSCC'26 31.2 | Prefill uses high-precision weights; decode PAPS HP/LP 8/3 or 8/4; hardware A/W INT4/8/12/16 | Batch N/R; one sequence implied | Input 256; LLaMA example input/output 256/256 | Comparison uses maximum-performance condition; chip max 250MHz/0.9V | Assumes 32Gb/s external bandwidth and modeled DRAM energy | PAPS-8/3: 73.0 vs 77.7 baseline; PAPS-8/4: 75.7 |
| ISSCC'26 31.3 | A4W4KV4 with rotation/RBLUT | Batch N/R; single chip | 1024 generated tokens; context length N/R | Latency at peak performance; energy at optimal efficiency | Paper says included for energy, but gives no BW/capacity | PPL: 5.33 (+0.45), 6.03 (+0.56), 9.39 (+1.58) |
| ISSCC'26 31.8 | Target FP16/BF16; draft FP8; DBTM target heads FP16/FP8/pruned | Single chip; user batch N/R; top-2, depth-4 tree | FTL/TTL task: prompt 1024, output 50; energy average uses 1024 tokens | Throughput/latency at performance setup; energy at 0.68V/300MHz | Energy evaluation says EMA with DDR3-800 | Accuracy loss: Gemma -0.5, Phi -0.2, LLaMA -0.3 point |
| Sphinx | Per-operation BF16/FP8/INT6/NF4; 2-bit KV path | N/R | N/R | 7nm/1GHz+ design target; not measured runtime | DRAM parameters N/R | Quality shown only for LLaMA-3.1-8B; LongBench conditions incomplete |

## Recommended rows for the user's comparison table

The existing values are already throughputs, so rename the row rather than
calling it latency:

| Metric | ISSCC'26 31.1 | ISSCC'26 31.2 | ISSCC'26 31.3 | ISSCC'26 31.8 |
|---|---:|---:|---:|---:|
| Selected model | LLaMA-3-8B | LLaMA-3-8B-Distilled | LLaMA-2-7B | LLaMA-2-7B |
| **Decode throughput (token/s)** | **14.08 reported** | **1.0206 derived** | **715.08 derived** | **4.545 derived** |
| Corresponding latency | 71.023ms/output-token derived | 979.8ms/token reported | 1432ms total/1024 = 1.398ms/token derived | 220ms/token TTL reported |
| Prefill entry | N/R | 837.9mJ/inference; 3.273mJ/input-token derived | N/R | 703.8ms FTL; 684.9µs/input-token inferred |
| Energy entry | 151.59mJ per prompt+output denominator token | Decode N/R | 0.1309mJ/generated-token | 0.1122mJ/token; different experiment from TTL |

Do not create a single “average latency” row unless its denominator is written
inside each cell. These papers use at least four different meanings of
“average”: per processed token, total latency averaged over a generation,
amortized prompt latency, and inverse decode throughput.

## Evidence locations

| Work | Source location used |
|---|---|
| ISSCC'25 23.1 | `ai_acc_paper.pdf`, paper text p.3 and Figs. 23.1.6–23.1.7 on pp.4–5 |
| ISSCC'25 23.8 | `ai_acc_paper.pdf`, paper text p.24 and Figs. 23.8.6–23.8.7 on pp.25–26 |
| ISSCC'26 31.1 | `ISSCC 2026 Session 31D.pdf`, pp.3–5 |
| ISSCC'26 31.2 | `ISSCC 2026 Session 31D.pdf`, pp.6–8 |
| ISSCC'26 31.3 | `ISSCC 2026 Session 31D.pdf`, pp.9–11 |
| ISSCC'26 31.8 | `ISSCC 2026 Session 31D.pdf`, pp.24–26 |
| Sphinx / this work | `Sphinx Presentation.pdf`, slides 11, 33, 40, and 42 |

The longer evidence audit records the derivations and sanity checks in
`docs/isscc_table_evidence_audit.md`.
