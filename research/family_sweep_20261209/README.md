# Does the balance rule hold on other array sizes, precisions and models? (2026-12-09)

Card: [H31](../../lab/cards/H31_balance_rule_across_hardware.md). 53 laptop compiles, then twelve short Modal
jobs (estimated $3.04) that measured EAGLE-3 and DFlash acceptance on Qwen3-8B and Qwen3-4B.

## Question

CLAIMS.md A2 says verifying a tree costs about one plain decode step as long as memory delivers no more weights per
cycle than the array loads ("balance"). Every compile behind it is Llama-3.1-8B on an array with 64 rows. Does the
rule hold on 32x32 and 128x128 arrays, at INT8 and BF16, and on Qwen3? Which other hardware numbers matter? And do
the speedups carry over to Qwen3?

## Answer

**Yes at 24 rows, given a matrix-vector unit twice as wide as the array.** On the eleven systems below, the cost of a
24-row pass over a plain step is within 8.62% of the saved 64x64 Llama value at the same precision and balance. The
kill line was 10%. Qwen3-4B is the weak case: 1.20 at 24 rows, and 1.61 at 64 rows against Llama's 1.34.

| System | Balance | Plain step | 24-row pass / plain | Same on 64x64 Llama |
|---|---|---:|---:|---:|
| NF4, 32x32, 16 GB/s | 1 | 291.03 ms | 1.11 | 1.10 |
| NF4, 128x128, 64 GB/s | 1 | 80.75 ms | 1.13 | 1.10 |
| NF4, 32x32, 32 GB/s | 2 | 151.72 ms | 1.84 | 1.80 |
| NF4, 128x128, 128 GB/s | 2 | 43.64 ms | 1.72 | 1.80 |
| INT8, 32x32, 32 GB/s | 1 | 272.62 ms | 1.07 | 1.06 |
| INT8, 128x128, 128 GB/s | 1 | 76.64 ms | 1.09 | 1.06 |
| BF16, 32x32, 64 GB/s | 1 | 261.40 ms | 1.04 | 1.04 |
| Qwen3-8B, NF4, 64x64, 32 GB/s | 1 | 152.04 ms | 1.14 | 1.10 |
| Qwen3-8B, NF4, 64x64, 64 GB/s | 2 | 80.38 ms | 1.83 | 1.80 |
| Qwen3-4B, NF4, 64x64, 32 GB/s | 1 | 93.29 ms | 1.20 | 1.10 |
| Qwen3-4B, NF4, 64x64, 64 GB/s | 2 | 50.63 ms | 1.79 | 1.80 |

Balance is memory's weights per cycle over the array's columns: 1 is balanced, 2 is twice the balanced bandwidth.

<!-- checks
1.61 = research/family_sweep_20261209/models.csv :: where model=Qwen3-4B, gbps=32.0 -> verify64_over_plain
1.34 = research/family_sweep_20261209/models.csv :: where model=Llama-3.1-8B-Instruct, gbps=32.0 -> verify64_over_plain
8.62% = research/family_sweep_20261209/summary.json :: largest_departure_pct
291.03 = research/family_sweep_20261209/ratios.csv :: where array=32x32, precision=nf4, gbps=16.0 -> plain_ms
1.11 = research/family_sweep_20261209/ratios.csv :: where array=32x32, precision=nf4, gbps=16.0 -> verify24_over_plain
80.75 = research/family_sweep_20261209/ratios.csv :: where array=128x128, precision=nf4, gbps=64.0 -> plain_ms
1.13 = research/family_sweep_20261209/ratios.csv :: where array=128x128, precision=nf4, gbps=64.0 -> verify24_over_plain
151.72 = research/family_sweep_20261209/ratios.csv :: where array=32x32, precision=nf4, gbps=32.0 -> plain_ms
1.84 = research/family_sweep_20261209/ratios.csv :: where array=32x32, precision=nf4, gbps=32.0 -> verify24_over_plain
43.64 = research/family_sweep_20261209/ratios.csv :: where array=128x128, precision=nf4, gbps=128.0 -> plain_ms
1.72 = research/family_sweep_20261209/ratios.csv :: where array=128x128, precision=nf4, gbps=128.0 -> verify24_over_plain
272.62 = research/family_sweep_20261209/ratios.csv :: where array=32x32, precision=int8 -> plain_ms
1.07 = research/family_sweep_20261209/ratios.csv :: where array=32x32, precision=int8 -> verify24_over_plain
76.64 = research/family_sweep_20261209/ratios.csv :: where array=128x128, precision=int8 -> plain_ms
1.09 = research/family_sweep_20261209/ratios.csv :: where array=128x128, precision=int8 -> verify24_over_plain
261.40 = research/family_sweep_20261209/ratios.csv :: where precision=bf16 -> plain_ms
1.04 = research/family_sweep_20261209/ratios.csv :: where precision=bf16 -> verify24_over_plain
152.04 = research/family_sweep_20261209/ratios.csv :: where model=Qwen3-8B, gbps=32.0 -> plain_ms
1.14 = research/family_sweep_20261209/ratios.csv :: where model=Qwen3-8B, gbps=32.0 -> verify24_over_plain
80.38 = research/family_sweep_20261209/ratios.csv :: where model=Qwen3-8B, gbps=64.0 -> plain_ms
1.83 = research/family_sweep_20261209/ratios.csv :: where model=Qwen3-8B, gbps=64.0 -> verify24_over_plain
93.29 = research/family_sweep_20261209/ratios.csv :: where model=Qwen3-4B, gbps=32.0 -> plain_ms
1.20 = research/family_sweep_20261209/ratios.csv :: where model=Qwen3-4B, gbps=32.0 -> verify24_over_plain
50.63 = research/family_sweep_20261209/ratios.csv :: where model=Qwen3-4B, gbps=64.0 -> plain_ms
1.79 = research/family_sweep_20261209/ratios.csv :: where model=Qwen3-4B, gbps=64.0 -> verify24_over_plain
1.10 = research/family_sweep_20261209/ratios.csv :: where model=Qwen3-4B, gbps=32.0 -> reference_64x64_llama
1.80 = research/family_sweep_20261209/ratios.csv :: where model=Qwen3-4B, gbps=64.0 -> reference_64x64_llama
1.06 = research/family_sweep_20261209/ratios.csv :: where array=32x32, precision=int8 -> reference_64x64_llama
-->

### A bigger array pays off only through speculation

NF4, Llama, DFlash + DDTree with 24 rows and the saved 16-prompt NF4 acceptance. At one bandwidth:

| Bandwidth | Array | Plain | 24-row pass / plain | With speculation | Speedup |
|---:|---|---:|---:|---:|---:|
| 64 GB/s | 64x64 | 12.88 tokens/s | 1.80 | 26.36 tokens/s | 2.05x |
| 64 GB/s | 128x128 | 12.38 tokens/s | 1.13 | 40.54 tokens/s | 3.27x |

Plain decoding is limited by memory, so a bigger array does nothing for it; verification is what the array was
holding back. At 32 GB/s the same holds going down: 32x32 raises the pass to 1.84 plain steps, against 1.10 on
64x64, and leaves plain decoding at 6.59 against 6.76 tokens/s (its drafter was not compiled there).

When bandwidth grows with the array, so that each is balanced, the speedup barely moves:

| Array | Bandwidth | Plain | With speculation | Speedup |
|---|---:|---:|---:|---:|
| 32x32 | 16 GB/s | 3.44 tokens/s | 11.47 tokens/s | 3.34x |
| 64x64 | 32 GB/s | 6.76 tokens/s | 22.71 tokens/s | 3.36x |
| 128x128 | 64 GB/s | 12.38 tokens/s | 40.54 tokens/s | 3.27x |

The array's rows set the largest cheap tree: on 32x32 a 64-row pass costs 2.07 plain steps, against 1.34 on 64x64.
Of the sizes priced (24, 32 and 64 rows), 24 is best for DFlash on both new arrays; smaller trees were not compiled.

<!-- checks
12.88 = research/family_sweep_20261209/fixed_bandwidth.csv :: where gbps=64, array=64x64 -> plain_tok_s
1.80 = research/family_sweep_20261209/fixed_bandwidth.csv :: where gbps=64, array=64x64 -> verify24_over_plain
26.36 = research/family_sweep_20261209/fixed_bandwidth.csv :: where gbps=64, array=64x64 -> dflash_tok_s
2.05x = research/family_sweep_20261209/fixed_bandwidth.csv :: where gbps=64, array=64x64 -> dflash_speedup
12.38 = research/family_sweep_20261209/fixed_bandwidth.csv :: where gbps=64, array=128x128 -> plain_tok_s
1.13 = research/family_sweep_20261209/fixed_bandwidth.csv :: where gbps=64, array=128x128 -> verify24_over_plain
40.54 = research/family_sweep_20261209/fixed_bandwidth.csv :: where gbps=64, array=128x128 -> dflash_tok_s
3.27x = research/family_sweep_20261209/fixed_bandwidth.csv :: where gbps=64, array=128x128 -> dflash_speedup
1.84 = research/family_sweep_20261209/fixed_bandwidth.csv :: where gbps=32, array=32x32 -> verify24_over_plain
1.10 = research/family_sweep_20261209/fixed_bandwidth.csv :: where gbps=32, array=64x64 -> verify24_over_plain
6.59 = research/family_sweep_20261209/fixed_bandwidth.csv :: where gbps=32, array=32x32 -> plain_tok_s
6.76 = research/family_sweep_20261209/fixed_bandwidth.csv :: where gbps=32, array=64x64 -> plain_tok_s
3.44 = research/family_sweep_20261209/ratios.csv :: where array=32x32, precision=nf4, gbps=16.0 -> plain_tok_s
11.47 = research/family_sweep_20261209/summary.json :: balanced_squares["32x32"].tokens_per_s
3.34x = research/family_sweep_20261209/summary.json :: balanced_squares["32x32"].speedup
22.71 = research/family_sweep_20261209/fixed_bandwidth.csv :: where gbps=32, array=64x64 -> dflash_tok_s
3.36x = research/family_sweep_20261209/fixed_bandwidth.csv :: where gbps=32, array=64x64 -> dflash_speedup
2.07 = research/family_sweep_20261209/ratios.csv :: where array=32x32, precision=nf4, gbps=16.0 -> verify64_over_plain
1.34 = research/family_sweep_20261209/models.csv :: where model=Llama-3.1-8B-Instruct, gbps=32.0 -> verify64_over_plain
-->

### Qwen3 pays more for each tree row, the 4B most

NF4, 32 GB/s, 64x64. Quantization is plain BF16 over plain NF4. The last column borrows Llama's acceptance, so it
says only what the costs allow; the measured speedups are in the next section.

| Target | Quantization | One more row, share of a plain step | DFlash pass, share of a plain step | Speedup if acceptance matched Llama's |
|---|---:|---:|---:|---:|
| Llama-3.1-8B | 3.51x | 0.58% | 21.3% | 3.36x |
| Qwen3-8B | 3.46x | 0.67% | 23.1% | 3.23x |
| Qwen3-4B | 3.23x | 1.02% | 23.5% | 3.09x |

What a 24-row pass costs beyond a plain step, in percent of a plain step:

| Target | Attention | Linear layers | Rest of the layer | Output head | Total |
|---|---:|---:|---:|---:|---:|
| Llama-3.1-8B | 5.3 | 2.0 | 2.8 | 0.2 | 10.3 |
| Qwen3-8B | 5.8 | 2.3 | 4.2 | 1.3 | 13.7 |
| Qwen3-4B | 9.5 | 2.9 | 6.2 | 1.2 | 19.9 |

All three have 32 heads of 128 and the same cache, so attention costs the same per layer; the 4B model has fewer
weights to spread it over. The rest of the layer also grows, which fits Qwen3's extra query and key norms. The head
jump looks like a tiling artifact: 151,936 words split into 64-word tiles on Qwen3, against 256-word tiles on Llama.

<!-- checks
3.51x = research/family_sweep_20261209/models.csv :: where model=Llama-3.1-8B-Instruct, gbps=32.0 -> quantization_speedup
0.58% = research/family_sweep_20261209/models.csv :: where model=Llama-3.1-8B-Instruct, gbps=32.0 -> extra_row_pct_of_plain
21.3% = research/family_sweep_20261209/models.csv :: where model=Llama-3.1-8B-Instruct, gbps=32.0 -> dflash_pct_of_plain
3.36x = research/family_sweep_20261209/models.csv :: where model=Llama-3.1-8B-Instruct, gbps=32.0 -> speedup_with_llama_acceptance
3.46x = research/family_sweep_20261209/models.csv :: where model=Qwen3-8B, gbps=32.0 -> quantization_speedup
0.67% = research/family_sweep_20261209/models.csv :: where model=Qwen3-8B, gbps=32.0 -> extra_row_pct_of_plain
23.1% = research/family_sweep_20261209/models.csv :: where model=Qwen3-8B, gbps=32.0 -> dflash_pct_of_plain
3.23x = research/family_sweep_20261209/models.csv :: where model=Qwen3-8B, gbps=32.0 -> speedup_with_llama_acceptance
3.23x = research/family_sweep_20261209/models.csv :: where model=Qwen3-4B, gbps=32.0 -> quantization_speedup
1.02% = research/family_sweep_20261209/models.csv :: where model=Qwen3-4B, gbps=32.0 -> extra_row_pct_of_plain
23.5% = research/family_sweep_20261209/models.csv :: where model=Qwen3-4B, gbps=32.0 -> dflash_pct_of_plain
3.09x = research/family_sweep_20261209/models.csv :: where model=Qwen3-4B, gbps=32.0 -> speedup_with_llama_acceptance
5.3 = research/family_sweep_20261209/extra_cost.csv :: where model=Llama-3.1-8B-Instruct -> attention
2.8 = research/family_sweep_20261209/extra_cost.csv :: where model=Llama-3.1-8B-Instruct -> rest of the layer
10.3 = research/family_sweep_20261209/extra_cost.csv :: where model=Llama-3.1-8B-Instruct -> total
5.8 = research/family_sweep_20261209/extra_cost.csv :: where model=Qwen3-8B -> attention
4.2 = research/family_sweep_20261209/extra_cost.csv :: where model=Qwen3-8B -> rest of the layer
1.3 = research/family_sweep_20261209/extra_cost.csv :: where model=Qwen3-8B -> output head and other
13.7 = research/family_sweep_20261209/extra_cost.csv :: where model=Qwen3-8B -> total
9.5 = research/family_sweep_20261209/extra_cost.csv :: where model=Qwen3-4B -> attention
6.2 = research/family_sweep_20261209/extra_cost.csv :: where model=Qwen3-4B -> rest of the layer
1.2 = research/family_sweep_20261209/extra_cost.csv :: where model=Qwen3-4B -> output head and other
19.9 = research/family_sweep_20261209/extra_cost.csv :: where model=Qwen3-4B -> total
-->

### On Qwen3 the speedup is smaller, and the EAGLE-3 checkpoints we ran fall far behind DFlash

NF4, 32 GB/s, 64x64, each target with its own drafters, the same 16 MT-Bench first turns (160 tokens, thinking off).
DFlash + DDTree at its best size from 24 to 64 rows, which is 24 on all three; EAGLE-3 at the best of six shapes tuned
on Llama. Brackets are 95% intervals from resampling the 16 prompts, paired where two things are compared.

| Target | DFlash + DDTree tokens/round | Speedup | Tokens/s | EAGLE-3 speedup | DFlash ahead by |
|---|---:|---:|---:|---:|---:|
| Llama-3.1-8B | 4.42 | 3.36x [3.02, 3.79] | 22.71 | 3.07x | 9.5% [4.5, 15.2] |
| Qwen3-8B | 4.06 | 2.97x [2.54, 3.58] | 19.53 | 1.98x | 50.0% [33.7, 73.4] |
| Qwen3-4B | 4.00 | 2.79x [2.40, 3.40] | 29.89 | 2.01x | 39.0% [29.4, 53.6] |

- **DFlash + DDTree is still first.** Against Llama's, its speedup is -11.7% on 8B [-21.8, +0.8] and -17.1% on 4B
  [-25.9, -4.3]. The compiled costs account for 3.8 and 8.2 points of that; the lower acceptance is not established.
- **EAGLE-3 is far behind on both**, and more so on math, coding and extraction (DFlash leads by 124% and 86%) than on
  the other ten prompts (33% and 29%). It would still trail by 22% and 13% if its drafting were free. This is about
  the AngelSlim checkpoints, not the method: the repo's records disagree. The DFlash paper has EAGLE-3 far behind on
  Qwen3-8B (3.40 tokens per round at 60 nodes against 6.49); [Pando](../../lab/papers/pando.md) gets 7.57 at 128 nodes
  from DeepSeek's EAGLE-3 checkpoint; [DSpark](../../lab/papers/dspark.md), which retrains both, has them
  level on GSM8K (5.33 against 5.30, Qwen3-8B) and DFlash ahead on MT-Bench (3.07 against 2.39, Qwen3-4B).
- **A setup fault, found and fixed.** EAGLE's training code builds the drafter with a rotary position base of 10,000;
  its runtime reads 1,000,000 from Qwen3's config. The trained base commits 3.7% more tokens per round on 8B and 5.6%
  more on 4B (30 rows), and every EAGLE-3 number here uses it. Llama's drafter was never affected.
- **Quantization and speculation together** are 10.27x on Qwen3-8B and 9.00x on 4B over plain BF16, against 11.80x on
  Llama. Whether they stack as on Llama was not tested: no BF16 tree pass was compiled on Qwen3.
- **At 64 GB/s** (24 rows) DFlash + DDTree gives 1.82x on 8B and 1.84x on 4B, against 2.05x on Llama: the same drop
  above balance.
- **4-bit has no clear effect on DFlash's acceptance**: -5.3% on 8B [-9.5, -1.0], +2.0% on 4B [-6.0, +10.8], -2.7% on
  Llama [-8.0, +2.6], at 24 rows.

<!-- checks
4.42 = research/family_sweep_20261209/headline.csv :: where model=Llama-3.1-8B -> dflash_tokens_per_round
3.36x = research/family_sweep_20261209/headline.csv :: where model=Llama-3.1-8B -> dflash_speedup
3.02 = research/family_sweep_20261209/headline.csv :: where model=Llama-3.1-8B -> dflash_lo95
3.79 = research/family_sweep_20261209/headline.csv :: where model=Llama-3.1-8B -> dflash_hi95
22.71 = research/family_sweep_20261209/headline.csv :: where model=Llama-3.1-8B -> dflash_tok_s
3.07x = research/family_sweep_20261209/headline.csv :: where model=Llama-3.1-8B -> eagle_speedup
9.5% = research/family_sweep_20261209/headline.csv :: where model=Llama-3.1-8B -> dflash_lead_pct
4.06 = research/family_sweep_20261209/headline.csv :: where model=Qwen3-8B -> dflash_tokens_per_round
2.97x = research/family_sweep_20261209/headline.csv :: where model=Qwen3-8B -> dflash_speedup
2.54 = research/family_sweep_20261209/headline.csv :: where model=Qwen3-8B -> dflash_lo95
3.58 = research/family_sweep_20261209/headline.csv :: where model=Qwen3-8B -> dflash_hi95
19.53 = research/family_sweep_20261209/headline.csv :: where model=Qwen3-8B -> dflash_tok_s
1.98x = research/family_sweep_20261209/headline.csv :: where model=Qwen3-8B -> eagle_speedup
50.0% = research/family_sweep_20261209/headline.csv :: where model=Qwen3-8B -> dflash_lead_pct
33.7 = research/family_sweep_20261209/headline.csv :: where model=Qwen3-8B -> lead_lo95
73.4 = research/family_sweep_20261209/headline.csv :: where model=Qwen3-8B -> lead_hi95
4.00 = research/family_sweep_20261209/headline.csv :: where model=Qwen3-4B -> dflash_tokens_per_round
2.79x = research/family_sweep_20261209/headline.csv :: where model=Qwen3-4B -> dflash_speedup
2.40 = research/family_sweep_20261209/headline.csv :: where model=Qwen3-4B -> dflash_lo95
3.40 = research/family_sweep_20261209/headline.csv :: where model=Qwen3-4B -> dflash_hi95
29.89 = research/family_sweep_20261209/headline.csv :: where model=Qwen3-4B -> dflash_tok_s
2.01x = research/family_sweep_20261209/headline.csv :: where model=Qwen3-4B -> eagle_speedup
39.0% = research/family_sweep_20261209/headline.csv :: where model=Qwen3-4B -> dflash_lead_pct
29.4 = research/family_sweep_20261209/headline.csv :: where model=Qwen3-4B -> lead_lo95
53.6 = research/family_sweep_20261209/headline.csv :: where model=Qwen3-4B -> lead_hi95
-11.7% = research/family_sweep_20261209/headline.csv :: where model=Qwen3-8B -> speedup_vs_llama_pct
-17.1% = research/family_sweep_20261209/headline.csv :: where model=Qwen3-4B -> speedup_vs_llama_pct
124% = research/family_sweep_20261209/headline.csv :: where model=Qwen3-8B -> lead_easy_prompts_pct
86% = research/family_sweep_20261209/headline.csv :: where model=Qwen3-4B -> lead_easy_prompts_pct
33% = research/family_sweep_20261209/headline.csv :: where model=Qwen3-8B -> lead_other_prompts_pct
29% = research/family_sweep_20261209/headline.csv :: where model=Qwen3-4B -> lead_other_prompts_pct
22% = research/family_sweep_20261209/headline.csv :: where model=Qwen3-8B -> lead_if_eagle_drafting_were_free_pct
13% = research/family_sweep_20261209/headline.csv :: where model=Qwen3-4B -> lead_if_eagle_drafting_were_free_pct
3.7% = research/family_sweep_20261209/acceptance.json :: eagle_rope_base_30_rows_nf4["Qwen3-8B"].change_pct
5.6% = research/family_sweep_20261209/acceptance.json :: eagle_rope_base_30_rows_nf4["Qwen3-4B"].change_pct
10.27x = research/family_sweep_20261209/headline.csv :: where model=Qwen3-8B -> total_vs_bf16_plain
9.00x = research/family_sweep_20261209/headline.csv :: where model=Qwen3-4B -> total_vs_bf16_plain
11.80x = research/family_sweep_20261209/headline.csv :: where model=Llama-3.1-8B -> total_vs_bf16_plain
1.82x = research/family_sweep_20261209/acceptance.json :: dflash_24_rows_speedup_at_64_gbps["Qwen3-8B"]
1.84x = research/family_sweep_20261209/acceptance.json :: dflash_24_rows_speedup_at_64_gbps["Qwen3-4B"]
2.05x = research/family_sweep_20261209/acceptance.json :: dflash_24_rows_speedup_at_64_gbps["Llama-3.1-8B"]
-->

### NVFP4's bad cost was the KV cache

The compiler's `nvfp4` config also puts the attention operands through NVFP4, so each pass expands the whole KV cache
to all 32 heads and rescales it. Quantizing only the linear layers with NVFP4, and attention with 6-bit integers as in the NF4 line, removes it.

| 64 GB/s, Llama | Plain step | 24-row pass | Ratio |
|---|---:|---:|---:|
| NVFP4 as compiled until now | 191.66 ms | 261.06 ms | 1.36 |
| NVFP4 on linear layers only | 85.18 ms | 143.28 ms | 1.68 |
| NF4 | 77.61 ms | 139.97 ms | 1.80 |

The older NVFP4 prices, and the 1.27 step for NVFP4 in CLAIMS.md A2, should not be quoted.

<!-- checks
191.66 = research/family_sweep_20261209/nvfp4.csv :: where config="the compiler's NVFP4" -> plain_ms
261.06 = research/family_sweep_20261209/nvfp4.csv :: where config="the compiler's NVFP4" -> verify24_ms
1.36 = research/family_sweep_20261209/nvfp4.csv :: where config="the compiler's NVFP4" -> verify24_over_plain
85.18 = research/family_sweep_20261209/nvfp4.csv :: where config="NVFP4 linears, INT6 attention" -> plain_ms
143.28 = research/family_sweep_20261209/nvfp4.csv :: where config="NVFP4 linears, INT6 attention" -> verify24_ms
1.68 = research/family_sweep_20261209/nvfp4.csv :: where config="NVFP4 linears, INT6 attention" -> verify24_over_plain
77.61 = research/family_sweep_20261209/nvfp4.csv :: where config=NF4 -> plain_ms
139.97 = research/family_sweep_20261209/nvfp4.csv :: where config=NF4 -> verify24_ms
1.80 = research/family_sweep_20261209/nvfp4.csv :: where config=NF4 -> verify24_over_plain
-->

### Other knobs

- **Scratchpad** barely matters: 1 MiB makes a 24-row pass 2.4% slower and 4 MiB changes it by 0.1% (NF4, 32 GB/s).
- **The matrix-vector unit decides what "above balance" costs.** With 64 lanes instead of 128, a plain NF4 step at
  64 GB/s takes 133.18 ms instead of 77.61, and the same 24-row decoder reads 3.51x instead of 2.05x. If the chip
  feeds that unit only 64 weights per cycle (the open question CLAIMS.md B1), all of the drop in the multiplier
  above balance goes away. Decoding gets no faster: only the plain step it is compared with gets slower. Only the
  plain step was compiled; the 24-row and drafter passes run nothing on that unit alone.
- **A 256-lane vector unit is slower**, by 7.7% on a 24-row pass (6.5% of a round). It is wider than one attention
  head (128), so the compiler pads attention values to 256, which doubles the cache read and adds pad and slice steps.

<!-- checks
2.4% = research/family_sweep_20261209/knobs.csv :: where knob=1 MiB scratchpad, rows=24 -> change_pct
0.1% = research/family_sweep_20261209/knobs.csv :: where knob=4 MiB scratchpad, rows=24 -> change_pct
133.18 = research/family_sweep_20261209/summary.json :: matrix_vector_unit_at_64_gbps.plain_ms_64_lanes
77.61 = research/family_sweep_20261209/summary.json :: matrix_vector_unit_at_64_gbps.plain_ms_128_lanes
3.51x = research/family_sweep_20261209/summary.json :: matrix_vector_unit_at_64_gbps.dflash_speedup_64_lanes
2.05x = research/family_sweep_20261209/summary.json :: matrix_vector_unit_at_64_gbps.dflash_speedup_128_lanes
7.7% = research/family_sweep_20261209/knobs.csv :: where knob=256-lane vector unit, rows=24 -> change_pct
6.5% = research/family_sweep_20261209/knobs.csv :: where knob=256-lane vector unit, rows=24 -> round_change_pct
-->

## Against the predictions (written before the first compile)

| Prediction | Result |
|---|---|
| A: ratios within 5% of 64x64, speedups within 5% of 3.36x, 64 rows over 1.8 plain steps on 32x32 | Held |
| C: INT8 and BF16 within 5% | Held |
| C: NVFP4 plain step 80 to 86 ms, ratio 1.75 to 1.90 | Plain held; the ratio missed at 1.68, because when memory outruns the array a pass costs about the same at any bit width, and only the plain step grows with bits |
| D: both Qwen3 models 1.05 to 1.15 at 32 GB/s | 8B held; 4B missed at 1.20 (attention, above) |
| D: 1.7 to 1.9 at 64 GB/s | Held |
| D: DFlash pass 18% to 28% of a plain step (no bandwidth named) | Held at 32 GB/s; missed at 64 GB/s, 39.9% and 38.2% |
| D: 2.8x to 3.8x on Qwen3 with measured acceptance | 8B held at 2.97x; 4B missed at 2.79x (interval 2.40 to 3.40; trees under 24 rows not compiled) |
| E: scratchpad under 5%; 64-lane unit 120 to 140 ms | Held |
| E: 256-lane vector unit moves the round under 2% | Missed: 6.5% slower (padding, above) |

<!-- checks
39.9% = research/family_sweep_20261209/models.csv :: where model=Qwen3-8B, gbps=64.0 -> dflash_pct_of_plain
38.2% = research/family_sweep_20261209/models.csv :: where model=Qwen3-4B, gbps=64.0 -> dflash_pct_of_plain
6.5% = research/family_sweep_20261209/knobs.csv :: where knob=256-lane vector unit, rows=24 -> round_change_pct
-->

## Basis

Voyager `db08440` (one local patch, inactive here), one decoder layer scaled to the model's layer count, 1,024-token
prefix, 2,048 cache slots, seeded random weights, chain tree mask. Drafters: DFlash block 13 with 5 carried rows;
EAGLE-3 frontier 10 and carry 4. Tier: **projection**, and **hypothetical** for every array other than 64x64 and every
knob. Acceptance is **oracle replay**: each drafter is scored against its own target's saved greedy answer, with target
and drafter both in the Sphinx 4-bit scheme (simulated on the GPU). The control compile reproduced the saved 64x64 NF4 24-row price.

## Limits

- **The compiler was calibrated against the 64x64 chip only.** Other sizes assume the same cost rules.
- **What scales with the array is our choice**: the matrix-vector unit, vector unit and weight port grow with the
  columns; the scratchpad and the 64-value quantization block do not. The hardware generator ties the block to the
  array size, so a real 32x32 or 128x128 chip would use 32 or 128.
- **128x128 pays the vector-unit padding above**, so its numbers are slightly pessimistic; not re-compiled.
- **Balance 1 and 2 only.** Nothing below or between was compiled on the new arrays, so the threshold is not located.
- **Twenty-four rows only** at twice the balanced bandwidth and for INT8, BF16 and NVFP4.
- **Sixteen prompts, first 160 tokens.** The DFlash paper's chain averages 6.49 tokens per round on
  Qwen3-8B over seven benchmarks, against 3.43 here (BF16, full block): these prompts are hard for it.
- **Llama's acceptance is the November runs**, re-scored here but not rerun.
- **Every DFlash drafter is scored on 13-token blocks**: Qwen3's were trained on 16, Llama's on 10. On Qwen3-8B at BF16,
  the full block commits 1.0% more tokens per round at 24 rows and 9.5% more as a chain; its cost was not compiled.
- **Qwen3-4B, EAGLE-3**: the checkpoint run is the repo's first upload (attention heads of 80), the only one the official
  code can build; the compile assumed heads of 128, which charges it slightly too much. A newer upload exists.
- **Qwen3-4B's output head** is tied to the embedding in the model; here both the compile and the 4-bit run give the
  head its own weights.

<!-- checks
1.0% = research/family_sweep_20261209/acceptance.json :: qwen3_8b_bf16_block_length["24"].change_pct
9.5% = research/family_sweep_20261209/acceptance.json :: qwen3_8b_bf16_block_length.chain.change_pct
-->
- The exclusions of CLAIMS.md B3 and B8 apply.

## Reproduce

```bash
python3 research/family_sweep_20261209/compile.py
```

```bash
python3 research/family_sweep_20261209/analyze.py
```

The first needs the compiler worktree and about an hour; finished jobs are skipped. The second is free. The acceptance
runs cost about $3 on Modal (`modal_prefetch.py`, then `acceptance.sh` with each target, drafter and precision;
results in `run_logs/qwen3_acceptance_20261209/`). This scores them:

```bash
OMP_NUM_THREADS=1 /opt/anaconda3/bin/python research/family_sweep_20261209/acceptance.py
```
