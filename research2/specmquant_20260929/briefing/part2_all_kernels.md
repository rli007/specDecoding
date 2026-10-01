# Part 2 supplement — every kernel, all seven target schedules

This is an integral supplement to Part 2. Rank is by full-target contribution: layer kernels ×32; setup/head ×1. Kernel aliases only remove `model_model_layers_0_` / `model_model_`; `lm_head` is `model_lm_head`. Source for each table is its linked `operations.json`: `kernels[].{kernel,span,bound}`; compute counts and per-op utilization come from `operations[].{key,count,units,utilization}`. Service-demand explanations use `records[].{start,end,kind,resource}` expanded by `skips[].{template,repeats}`. Full-model multipliers are `analysis.json[name].kernels[].layer_multiplier`.

`unclassified` is an empty saved bound, not an invented bottleneck label. C and D denote compute-union and DRAM service, not an additional elapsed-time sum. Utilization lists each distinct compute op; shapes and counts are retained in the source JSON. Copy-only kernels have no arithmetic denominator.

## target_nf4_n1

Source: [operations.json](/Users/rli7/Desktop/specDecoding/research/specmquant_20260929/runs/target_nf4_n1/operations.json).

| Rank | Kernel | Probe span cycles | Factor | Full target ms | Saved bound | Why / evidence | Per-op utilization × invocation count |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | mlp_up_proj_fused | 509,990 | 32 | 16.319680 | dma | repeated DRAM service > compute | `mlp_up_proj_fused`: 99.225% ×56 (MVU) |
| 2 | mlp_down_proj_fused | 504,368 | 32 | 16.139776 | dma | repeated DRAM service > compute | `mlp_down_proj`: 99.225% ×1 (MVU); `mlp_down_proj_fused_1`: 99.225% ×54 (MVU); `mlp_down_proj_fused`: 99.225% ×1 (MVU) |
| 3 | mlp_gate_proj_fused | 498,717 | 32 | 15.958944 | dma | repeated DRAM service > compute | `mlp_gate_proj_fused`: 99.225% ×56 (MVU) |
| 4 | self_attn_o_proj_fused | 150,205 | 32 | 4.806560 | dma | repeated DRAM service > compute | `self_attn_o_proj_fused`: 99.225% ×16 (MVU) |
| 5 | self_attn_q_proj_fused | 148,477 | 32 | 4.751264 | dma | repeated DRAM service > compute | `self_attn_q_proj_fused`: 99.225% ×16 (MVU) |
| 6 | lm_head | 4,395,153 | 1 | 4.395153 | dma | repeated DRAM service > compute | `lm_head`: 99.225% ×501 (MVU) |
| 7 | matmul_mx_default_fused | 136,987 | 32 | 4.383584 | unclassified | no classified period; C ≥ D (133,120/38,596 cycles) | `matmul_mx_default_fused`: 49.231% ×32 (MVU) |
| 8 | matmul_mx_default_1_fused | 136,883 | 32 | 4.380256 | unclassified | no classified period; C ≥ D (133,120/40,352 cycles) | `matmul_mx_default_1_fused`: 49.231% ×32 (MVU) |
| 9 | quantize_mx_default_9 | 97,816 | 32 | 3.130112 | dma | repeated DRAM service > compute | `quantize_mx_default_9`: 24.615% ×16 (MVU) |
| 10 | self_attn_k_proj_fused | 40,513 | 32 | 1.296416 | unclassified | no classified period; C < D (33,280/36,457 cycles) | `self_attn_k_proj_fused`: 98.462% ×8 (MVU) |
| 11 | self_attn_v_proj_fused | 40,513 | 32 | 1.296416 | unclassified | no classified period; C < D (33,280/36,457 cycles) | `self_attn_v_proj_fused`: 98.462% ×8 (MVU) |
| 12 | softmax_fused | 7,920 | 32 | 0.253440 | unclassified | no classified period; C ≥ D (6,912/4,032 cycles) | `softmax_softmax_fused`: 7.407% ×4 (MVU) |
| 13 | input_layernorm_fused | 1,457 | 32 | 0.046624 | unclassified | no classified period; C ≥ D (768/689 cycles) | `input_layernorm_layer_norm_fused`: 4.167% ×1 (MVU) |
| 14 | post_attention_layernorm_fused | 1,457 | 32 | 0.046624 | unclassified | no classified period; C ≥ D (768/689 cycles) | `post_attention_layernorm_layer_norm_fused`: 4.167% ×1 (MVU) |
| 15 | mul_4_fused | 1,001 | 32 | 0.032032 | unclassified | no classified period; C < D (192/809 cycles) | `mul_4_fused`: 16.667% ×1 (MVU) |
| 16 | mul_5 | 752 | 32 | 0.024064 | unclassified | no classified period; C < D (192/560 cycles) | `mul_5`: 16.667% ×1 (MVU) |
| 17 | mul_6_fused | 677 | 32 | 0.021664 | unclassified | no classified period; C < D (96/581 cycles) | `mul_6_fused`: 8.333% ×1 (MVU) |
| 18 | cat_1 | 556 | 32 | 0.017792 | unclassified | copy service; no compute event | no compute event |
| 19 | mul_7 | 464 | 32 | 0.014848 | unclassified | no classified period; C < D (96/368 cycles) | `mul_7`: 8.333% ×1 (MVU) |
| 20 | neg | 456 | 32 | 0.014592 | unclassified | no classified period; C < D (128/328 cycles) | `neg`: 12.500% ×1 (MVU) |
| 21 | index_copy__1 | 365 | 32 | 0.011680 | unclassified | copy service; no compute event | no compute event |
| 22 | cat_2 | 364 | 32 | 0.011648 | unclassified | copy service; no compute event | no compute event |
| 23 | slice_1 | 328 | 32 | 0.010496 | unclassified | copy service; no compute event | no compute event |
| 24 | slice_2 | 328 | 32 | 0.010496 | unclassified | copy service; no compute event | no compute event |
| 25 | index_copy__default | 325 | 32 | 0.010400 | unclassified | copy service; no compute event | no compute event |
| 26 | neg_1 | 312 | 32 | 0.009984 | unclassified | no classified period; C < D (80/232 cycles) | `neg_1`: 5.000% ×1 (MVU) |
| 27 | index_copy__default_1 | 303 | 32 | 0.009696 | unclassified | copy service; no compute event | no compute event |
| 28 | slice_3 | 232 | 32 | 0.007424 | unclassified | copy service; no compute event | no compute event |
| 29 | slice_4 | 232 | 32 | 0.007424 | unclassified | copy service; no compute event | no compute event |
| 30 | full_default | 101 | 32 | 0.003232 | unclassified | copy service; no compute event | no compute event |
| 31 | norm_fused | 1,473 | 1 | 0.001473 | unclassified | no classified period; C ≥ D (768/705 cycles) | `norm_layer_norm_fused`: 4.167% ×1 (MVU) |
| 32 | matmul | 1,362 | 1 | 0.001362 | unclassified | no classified period; C < D (550/1,268 cycles) | `matmul`: 11.636% ×2 (MU) |
| 33 | embedding | 557 | 1 | 0.000557 | unclassified | copy service; no compute event | no compute event |
| 34 | pad_default | 457 | 1 | 0.000457 | unclassified | copy service; no compute event | no compute event |
| 35 | cos | 288 | 1 | 0.000288 | unclassified | no classified period; C < D (72/216 cycles) | `cos`: 1.389% ×1 (MVU) |
| 36 | mul | 288 | 1 | 0.000288 | unclassified | no classified period; C < D (72/216 cycles) | `mul`: 1.389% ×1 (MVU) |
| 37 | sin | 288 | 1 | 0.000288 | unclassified | no classified period; C < D (72/216 cycles) | `sin`: 1.389% ×1 (MVU) |
| 38 | mul_1 | 288 | 1 | 0.000288 | unclassified | no classified period; C < D (72/216 cycles) | `mul_1`: 1.389% ×1 (MVU) |
| 39 | slice_tensor | 208 | 1 | 0.000208 | unclassified | copy service; no compute event | no compute event |
| 40 | transpose | 208 | 1 | 0.000208 | unclassified | copy service; no compute event | no compute event |
| 41 | to_5 | 208 | 1 | 0.000208 | unclassified | copy service; no compute event | no compute event |
| 42 | to_6 | 208 | 1 | 0.000208 | unclassified | copy service; no compute event | no compute event |
| 43 | copy_ | 202 | 1 | 0.000202 | unclassified | copy service; no compute event | no compute event |
| 44 | to_2 | 202 | 1 | 0.000202 | unclassified | copy service; no compute event | no compute event |

Total: **77.428558 ms** (`analysis.json:total_ms`); all kernel spans partition the probe exactly.

## target_nf4_n7

Source: [operations.json](/Users/rli7/Desktop/specDecoding/research/specmquant_20260929/runs/target_nf4_n7/operations.json).

| Rank | Kernel | Probe span cycles | Factor | Full target ms | Saved bound | Why / evidence | Per-op utilization × invocation count |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | mlp_down_proj_fused | 957,255 | 32 | 30.632160 | compute | repeated compute service ≥ DRAM; MU ingestion/banks for matrix ops | `mlp_down_proj`: 10.604% ×1 (MU); `mlp_down_proj_fused_1`: 10.604% ×54 (MU+MVU); `mlp_down_proj_fused`: 10.604% ×1 (MU+MVU) |
| 2 | mlp_up_proj_fused | 955,850 | 32 | 30.587200 | compute | repeated compute service ≥ DRAM; MU ingestion/banks for matrix ops | `mlp_up_proj_fused`: 10.604% ×56 (MU+MVU) |
| 3 | mlp_gate_proj_fused | 955,635 | 32 | 30.580320 | compute | repeated compute service ≥ DRAM; MU ingestion/banks for matrix ops | `mlp_gate_proj_fused`: 10.604% ×56 (MU+MVU) |
| 4 | self_attn_o_proj_fused | 275,639 | 32 | 8.820448 | compute | repeated compute service ≥ DRAM; MU ingestion/banks for matrix ops | `self_attn_o_proj_fused`: 10.599% ×32 (MU+MVU) |
| 5 | self_attn_q_proj_fused | 275,511 | 32 | 8.816352 | compute | repeated compute service ≥ DRAM; MU ingestion/banks for matrix ops | `self_attn_q_proj_fused`: 10.599% ×32 (MU+MVU) |
| 6 | lm_head | 8,478,829 | 1 | 8.478829 | compute | repeated compute service ≥ DRAM; MU ingestion/banks for matrix ops | `lm_head`: 10.606% ×334 (MU) |
| 7 | matmul_mx_default_fused | 145,636 | 32 | 4.660352 | unclassified | no classified period; C ≥ D (140,992/51,556 cycles) | `matmul_mx_default_fused`: 10.168% ×32 (MU+MVU) |
| 8 | matmul_mx_default_1_fused | 145,132 | 32 | 4.644224 | unclassified | no classified period; C ≥ D (141,216/45,248 cycles) | `matmul_mx_default_1_fused`: 10.152% ×32 (MU+MVU) |
| 9 | quantize_mx_default_9 | 97,816 | 32 | 3.130112 | dma | repeated DRAM service > compute | `quantize_mx_default_9`: 24.615% ×16 (MVU) |
| 10 | self_attn_k_proj_fused | 69,564 | 32 | 2.226048 | compute | repeated compute service ≥ DRAM; MU ingestion/banks for matrix ops | `self_attn_k_proj`: 10.580% ×1 (MU); `self_attn_k_proj_fused_1`: 10.580% ×30 (MU+MVU); `self_attn_k_proj_fused`: 10.580% ×1 (MU+MVU) |
| 11 | self_attn_v_proj_fused | 69,564 | 32 | 2.226048 | compute | repeated compute service ≥ DRAM; MU ingestion/banks for matrix ops | `self_attn_v_proj`: 10.580% ×1 (MU); `self_attn_v_proj_fused_1`: 10.580% ×30 (MU+MVU); `self_attn_v_proj_fused`: 10.580% ×1 (MU+MVU) |
| 12 | softmax_fused | 47,322 | 32 | 1.514304 | unclassified | no classified period; C ≥ D (44,544/22,224 cycles) | `softmax_softmax_fused`: 8.046% ×8 (MVU) |
| 13 | input_layernorm_fused | 5,495 | 32 | 0.175840 | unclassified | no classified period; C ≥ D (3,840/1,655 cycles) | `input_layernorm_layer_norm_fused`: 5.833% ×1 (MVU) |
| 14 | post_attention_layernorm_fused | 5,495 | 32 | 0.175840 | unclassified | no classified period; C ≥ D (3,840/1,655 cycles) | `post_attention_layernorm_layer_norm_fused`: 5.833% ×1 (MVU) |
| 15 | mul_4_fused | 3,204 | 32 | 0.102528 | unclassified | no classified period; C < D (1,024/3,064 cycles) | `mul_4_fused`: 21.875% ×2 (MVU) |
| 16 | mul_5 | 2,320 | 32 | 0.074240 | unclassified | no classified period; C < D (1,024/2,320 cycles) | `mul_5`: 21.875% ×2 (MVU) |
| 17 | cat_1 | 2,092 | 32 | 0.066944 | unclassified | copy service; no compute event | no compute event |
| 18 | mul_6_fused | 1,350 | 32 | 0.043200 | unclassified | no classified period; C < D (288/1,062 cycles) | `mul_6_fused`: 19.444% ×1 (MVU) |
| 19 | neg | 1,296 | 32 | 0.041472 | unclassified | no classified period; C < D (576/1,296 cycles) | `neg`: 19.444% ×2 (MVU) |
| 20 | slice_1 | 1,096 | 32 | 0.035072 | unclassified | copy service; no compute event | no compute event |
| 21 | slice_2 | 1,096 | 32 | 0.035072 | unclassified | copy service; no compute event | no compute event |
| 22 | mul_7 | 976 | 32 | 0.031232 | unclassified | no classified period; C < D (352/976 cycles) | `mul_7`: 15.909% ×2 (MVU) |
| 23 | index_copy__1 | 749 | 32 | 0.023968 | unclassified | copy service; no compute event | no compute event |
| 24 | cat_2 | 748 | 32 | 0.023936 | unclassified | copy service; no compute event | no compute event |
| 25 | neg_1 | 600 | 32 | 0.019200 | unclassified | no classified period; C < D (176/424 cycles) | `neg_1`: 15.909% ×1 (MVU) |
| 26 | index_copy__default | 469 | 32 | 0.015008 | unclassified | copy service; no compute event | no compute event |
| 27 | slice_3 | 424 | 32 | 0.013568 | unclassified | copy service; no compute event | no compute event |
| 28 | slice_4 | 424 | 32 | 0.013568 | unclassified | copy service; no compute event | no compute event |
| 29 | index_copy__default_1 | 305 | 32 | 0.009760 | unclassified | copy service; no compute event | no compute event |
| 30 | add_3 | 282 | 32 | 0.009024 | unclassified | no classified period; C < D (80/202 cycles) | `add_49`: 1.250% ×1 (MVU) |
| 31 | norm_fused | 5,607 | 1 | 0.005607 | unclassified | no classified period; C ≥ D (3,840/1,767 cycles) | `norm_layer_norm_fused`: 5.833% ×1 (MVU) |
| 32 | embedding | 2,093 | 1 | 0.002093 | unclassified | copy service; no compute event | no compute event |
| 33 | matmul | 1,362 | 1 | 0.001362 | unclassified | no classified period; C < D (550/1,268 cycles) | `matmul`: 11.636% ×2 (MU) |
| 34 | pad_default | 457 | 1 | 0.000457 | unclassified | copy service; no compute event | no compute event |
| 35 | cos | 432 | 1 | 0.000432 | unclassified | no classified period; C < D (120/312 cycles) | `cos`: 5.833% ×1 (MVU) |
| 36 | mul | 432 | 1 | 0.000432 | unclassified | no classified period; C < D (120/312 cycles) | `mul`: 5.833% ×1 (MVU) |
| 37 | sin | 432 | 1 | 0.000432 | unclassified | no classified period; C < D (120/312 cycles) | `sin`: 5.833% ×1 (MVU) |
| 38 | mul_1 | 432 | 1 | 0.000432 | unclassified | no classified period; C < D (120/312 cycles) | `mul_1`: 5.833% ×1 (MVU) |
| 39 | cat | 284 | 1 | 0.000284 | unclassified | copy service; no compute event | no compute event |
| 40 | slice_tensor | 256 | 1 | 0.000256 | unclassified | copy service; no compute event | no compute event |
| 41 | transpose | 256 | 1 | 0.000256 | unclassified | copy service; no compute event | no compute event |
| 42 | to_5 | 256 | 1 | 0.000256 | unclassified | copy service; no compute event | no compute event |
| 43 | to_6 | 256 | 1 | 0.000256 | unclassified | copy service; no compute event | no compute event |
| 44 | copy_ | 202 | 1 | 0.000202 | unclassified | copy service; no compute event | no compute event |
| 45 | to_2 | 202 | 1 | 0.000202 | unclassified | copy service; no compute event | no compute event |

Total: **137.238828 ms** (`analysis.json:total_ms`); all kernel spans partition the probe exactly.

## target_nf4_n24

Source: [operations.json](/Users/rli7/Desktop/specDecoding/research/specmquant_20260929/runs/target_nf4_n24/operations.json).

| Rank | Kernel | Probe span cycles | Factor | Full target ms | Saved bound | Why / evidence | Per-op utilization × invocation count |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | mlp_down_proj_fused | 959,179 | 32 | 30.693728 | compute | repeated compute service ≥ DRAM; MU ingestion/banks for matrix ops | `mlp_down_proj`: 36.334% ×2 (MU); `mlp_down_proj_fused_1`: 36.334% ×52 (MU+MVU); `mlp_down_proj_fused`: 36.334% ×2 (MU+MVU) |
| 2 | mlp_up_proj_fused | 956,694 | 32 | 30.614208 | compute | repeated compute service ≥ DRAM; MU ingestion/banks for matrix ops | `mlp_up_proj_fused`: 36.353% ×56 (MU+MVU) |
| 3 | mlp_gate_proj_fused | 956,444 | 32 | 30.606208 | compute | repeated compute service ≥ DRAM; MU ingestion/banks for matrix ops | `mlp_gate_proj_fused`: 36.353% ×56 (MU+MVU) |
| 4 | self_attn_o_proj_fused | 276,368 | 32 | 8.843776 | compute | repeated compute service ≥ DRAM; MU ingestion/banks for matrix ops | `self_attn_o_proj_fused`: 36.336% ×32 (MU+MVU) |
| 5 | self_attn_q_proj_fused | 276,172 | 32 | 8.837504 | compute | repeated compute service ≥ DRAM; MU ingestion/banks for matrix ops | `self_attn_q_proj_fused`: 36.336% ×32 (MU+MVU) |
| 6 | lm_head | 8,480,200 | 1 | 8.480200 | compute | repeated compute service ≥ DRAM; MU ingestion/banks for matrix ops | `lm_head`: 36.362% ×334 (MU) |
| 7 | softmax_fused | 155,076 | 32 | 4.962432 | compute | repeated compute service ≥ DRAM; MU ingestion/banks for matrix ops | `softmax_softmax_fused`: 8.163% ×16 (MVU) |
| 8 | matmul_mx_default_fused | 153,883 | 32 | 4.924256 | unclassified | no classified period; C ≥ D (141,536/88,260 cycles) | `matmul_mx_default_fused`: 34.728% ×32 (MU+MVU) |
| 9 | matmul_mx_default_1_fused | 145,117 | 32 | 4.643744 | unclassified | no classified period; C ≥ D (140,768/59,104 cycles) | `matmul_mx_default_1_fused`: 34.917% ×32 (MU+MVU) |
| 10 | quantize_mx_default_9 | 97,816 | 32 | 3.130112 | dma | repeated DRAM service > compute | `quantize_mx_default_9`: 24.615% ×16 (MVU) |
| 11 | self_attn_k_proj_fused | 70,157 | 32 | 2.245024 | compute | repeated compute service ≥ DRAM; MU ingestion/banks for matrix ops | `self_attn_k_proj`: 36.257% ×1 (MU); `self_attn_k_proj_fused_1`: 36.257% ×30 (MU+MVU); `self_attn_k_proj_fused`: 36.257% ×1 (MU+MVU) |
| 12 | self_attn_v_proj_fused | 70,157 | 32 | 2.245024 | compute | repeated compute service ≥ DRAM; MU ingestion/banks for matrix ops | `self_attn_v_proj`: 36.257% ×1 (MU); `self_attn_v_proj_fused_1`: 36.257% ×30 (MU+MVU); `self_attn_v_proj_fused`: 36.257% ×1 (MU+MVU) |
| 13 | input_layernorm_fused | 14,806 | 32 | 0.473792 | unclassified | no classified period; C ≥ D (13,312/5,292 cycles) | `input_layernorm_layer_norm_fused`: 5.769% ×4 (MVU) |
| 14 | post_attention_layernorm_fused | 14,806 | 32 | 0.473792 | unclassified | no classified period; C ≥ D (13,312/5,292 cycles) | `post_attention_layernorm_layer_norm_fused`: 5.769% ×4 (MVU) |
| 15 | mul_4_fused | 9,128 | 32 | 0.292096 | unclassified | no classified period; C < D (3,200/8,316 cycles) | `mul_4_fused`: 24.000% ×2 (MVU) |
| 16 | mul_5 | 6,740 | 32 | 0.215680 | unclassified | no classified period; C < D (3,200/6,740 cycles) | `mul_5`: 24.000% ×2 (MVU) |
| 17 | cat_1 | 6,444 | 32 | 0.206208 | unclassified | copy service; no compute event | no compute event |
| 18 | neg | 3,472 | 32 | 0.111104 | unclassified | no classified period; C < D (1,664/3,472 cycles) | `neg`: 23.077% ×2 (MVU) |
| 19 | slice_1 | 3,272 | 32 | 0.104704 | unclassified | copy service; no compute event | no compute event |
| 20 | slice_2 | 3,272 | 32 | 0.104704 | unclassified | copy service; no compute event | no compute event |
| 21 | mul_6_fused | 2,927 | 32 | 0.093664 | unclassified | no classified period; C < D (896/2,826 cycles) | `mul_6_fused`: 21.429% ×2 (MVU) |
| 22 | mul_7 | 2,132 | 32 | 0.068224 | unclassified | no classified period; C < D (896/2,132 cycles) | `mul_7`: 21.429% ×2 (MVU) |
| 23 | index_copy__1 | 1,839 | 32 | 0.058848 | unclassified | copy service; no compute event | no compute event |
| 24 | cat_2 | 1,836 | 32 | 0.058752 | unclassified | copy service; no compute event | no compute event |
| 25 | neg_1 | 1,168 | 32 | 0.037376 | unclassified | no classified period; C < D (512/1,168 cycles) | `neg_1`: 18.750% ×2 (MVU) |
| 26 | slice_3 | 968 | 32 | 0.030976 | unclassified | copy service; no compute event | no compute event |
| 27 | slice_4 | 968 | 32 | 0.030976 | unclassified | copy service; no compute event | no compute event |
| 28 | index_copy__default | 879 | 32 | 0.028128 | unclassified | copy service; no compute event | no compute event |
| 29 | norm_fused | 14,902 | 1 | 0.014902 | unclassified | no classified period; C ≥ D (13,312/5,676 cycles) | `norm_layer_norm_fused`: 5.769% ×4 (MVU) |
| 30 | index_copy__default_1 | 315 | 32 | 0.010080 | unclassified | copy service; no compute event | no compute event |
| 31 | add_3 | 286 | 32 | 0.009152 | unclassified | no classified period; C < D (80/206 cycles) | `add_43`: 1.250% ×1 (MVU) |
| 32 | embedding | 6,447 | 1 | 0.006447 | unclassified | copy service; no compute event | no compute event |
| 33 | matmul | 1,362 | 1 | 0.001362 | unclassified | no classified period; C < D (550/1,268 cycles) | `matmul`: 11.636% ×2 (MU) |
| 34 | cos | 784 | 1 | 0.000784 | unclassified | no classified period; C < D (320/784 cycles) | `cos`: 7.500% ×2 (MVU) |
| 35 | mul | 784 | 1 | 0.000784 | unclassified | no classified period; C < D (320/784 cycles) | `mul`: 7.500% ×2 (MVU) |
| 36 | sin | 784 | 1 | 0.000784 | unclassified | no classified period; C < D (320/784 cycles) | `sin`: 7.500% ×2 (MVU) |
| 37 | mul_1 | 784 | 1 | 0.000784 | unclassified | no classified period; C < D (320/784 cycles) | `mul_1`: 7.500% ×2 (MVU) |
| 38 | cat | 488 | 1 | 0.000488 | unclassified | copy service; no compute event | no compute event |
| 39 | pad_default | 458 | 1 | 0.000458 | unclassified | copy service; no compute event | no compute event |
| 40 | slice_tensor | 392 | 1 | 0.000392 | unclassified | copy service; no compute event | no compute event |
| 41 | transpose | 392 | 1 | 0.000392 | unclassified | copy service; no compute event | no compute event |
| 42 | to_5 | 392 | 1 | 0.000392 | unclassified | copy service; no compute event | no compute event |
| 43 | to_6 | 392 | 1 | 0.000392 | unclassified | copy service; no compute event | no compute event |
| 44 | to_2 | 204 | 1 | 0.000204 | unclassified | copy service; no compute event | no compute event |
| 45 | copy_ | 202 | 1 | 0.000202 | unclassified | copy service; no compute event | no compute event |

Total: **142.663239 ms** (`analysis.json:total_ms`); all kernel spans partition the probe exactly.

## target_nf4_n60

Source: [operations.json](/Users/rli7/Desktop/specDecoding/research/specmquant_20260929/runs/target_nf4_n60/operations.json).

| Rank | Kernel | Probe span cycles | Factor | Full target ms | Saved bound | Why / evidence | Per-op utilization × invocation count |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | mlp_up_proj_fused | 958,356 | 32 | 30.667392 | compute | repeated compute service ≥ DRAM; MU ingestion/banks for matrix ops | `mlp_up_proj_fused`: 90.868% ×56 (MU+MVU) |
| 2 | mlp_gate_proj_fused | 958,032 | 32 | 30.657024 | compute | repeated compute service ≥ DRAM; MU ingestion/banks for matrix ops | `mlp_gate_proj_fused`: 90.868% ×56 (MU+MVU) |
| 3 | mlp_down_proj_fused | 957,776 | 32 | 30.648832 | compute | repeated compute service ≥ DRAM; MU ingestion/banks for matrix ops | `mlp_down_proj`: 90.654% ×4 (MU); `mlp_down_proj_fused_1`: 90.654% ×104 (MU+MVU); `mlp_down_proj_fused`: 90.654% ×4 (MU+MVU) |
| 4 | softmax_fused | 380,394 | 32 | 12.172608 | compute | repeated compute service ≥ DRAM; MU ingestion/banks for matrix ops | `softmax_softmax_fused`: 8.197% ×32 (MVU) |
| 5 | self_attn_o_proj_fused | 277,940 | 32 | 8.894080 | compute | repeated compute service ≥ DRAM; MU ingestion/banks for matrix ops | `self_attn_o_proj_fused`: 90.806% ×32 (MU+MVU) |
| 6 | self_attn_q_proj_fused | 277,600 | 32 | 8.883200 | compute | repeated compute service ≥ DRAM; MU ingestion/banks for matrix ops | `self_attn_q_proj_fused`: 90.806% ×32 (MU+MVU) |
| 7 | lm_head | 8,482,396 | 1 | 8.482396 | compute | repeated compute service ≥ DRAM; MU ingestion/banks for matrix ops | `lm_head`: 90.902% ×334 (MU) |
| 8 | matmul_mx_default_fused | 177,734 | 32 | 5.687488 | unclassified | no classified period; C < D (144,960/166,052 cycles) | `matmul_mx_default_fused`: 84.768% ×32 (MU+MVU) |
| 9 | matmul_mx_default_1_fused | 155,394 | 32 | 4.972608 | unclassified | no classified period; C ≥ D (144,960/88,512 cycles) | `matmul_mx_default_1_fused`: 84.768% ×32 (MU+MVU) |
| 10 | quantize_mx_default_9 | 97,816 | 32 | 3.130112 | dma | repeated DRAM service > compute | `quantize_mx_default_9`: 24.615% ×16 (MVU) |
| 11 | self_attn_k_proj_fused | 71,442 | 32 | 2.286144 | compute | repeated compute service ≥ DRAM; MU ingestion/banks for matrix ops | `self_attn_k_proj`: 90.499% ×1 (MU); `self_attn_k_proj_fused_1`: 90.499% ×30 (MU+MVU); `self_attn_k_proj_fused`: 90.499% ×1 (MU+MVU) |
| 12 | self_attn_v_proj_fused | 71,442 | 32 | 2.286144 | compute | repeated compute service ≥ DRAM; MU ingestion/banks for matrix ops | `self_attn_v_proj`: 90.499% ×1 (MU); `self_attn_v_proj_fused_1`: 90.499% ×30 (MU+MVU); `self_attn_v_proj_fused`: 90.499% ×1 (MU+MVU) |
| 13 | input_layernorm_fused | 34,394 | 32 | 1.100608 | unclassified | no classified period; C ≥ D (32,256/11,688 cycles) | `input_layernorm_layer_norm_fused`: 5.952% ×6 (MVU) |
| 14 | post_attention_layernorm_fused | 34,394 | 32 | 1.100608 | unclassified | no classified period; C ≥ D (32,256/11,688 cycles) | `post_attention_layernorm_layer_norm_fused`: 5.952% ×6 (MVU) |
| 15 | mul_4_fused | 21,289 | 32 | 0.681248 | unclassified | no classified period; C < D (7,936/20,240 cycles) | `mul_4_fused`: 24.194% ×4 (MVU) |
| 16 | mul_5 | 16,100 | 32 | 0.515200 | unclassified | no classified period; C < D (7,808/16,100 cycles) | `mul_5`: 24.590% ×2 (MVU) |
| 17 | cat_1 | 15,660 | 32 | 0.501120 | unclassified | copy service; no compute event | no compute event |
| 18 | neg | 8,080 | 32 | 0.258560 | unclassified | no classified period; C < D (3,968/8,080 cycles) | `neg`: 24.194% ×2 (MVU) |
| 19 | slice_1 | 7,880 | 32 | 0.252160 | unclassified | copy service; no compute event | no compute event |
| 20 | slice_2 | 7,880 | 32 | 0.252160 | unclassified | copy service; no compute event | no compute event |
| 21 | mul_6_fused | 6,172 | 32 | 0.197504 | unclassified | no classified period; C < D (2,048/5,716 cycles) | `mul_6_fused`: 23.438% ×2 (MVU) |
| 22 | mul_7 | 4,580 | 32 | 0.146560 | unclassified | no classified period; C < D (2,048/4,580 cycles) | `mul_7`: 23.438% ×2 (MVU) |
| 23 | index_copy__1 | 4,148 | 32 | 0.132736 | unclassified | copy service; no compute event | no compute event |
| 24 | cat_2 | 4,140 | 32 | 0.132480 | unclassified | copy service; no compute event | no compute event |
| 25 | neg_1 | 2,320 | 32 | 0.074240 | unclassified | no classified period; C < D (1,088/2,320 cycles) | `neg_1`: 22.059% ×2 (MVU) |
| 26 | slice_3 | 2,120 | 32 | 0.067840 | unclassified | copy service; no compute event | no compute event |
| 27 | slice_4 | 2,120 | 32 | 0.067840 | unclassified | copy service; no compute event | no compute event |
| 28 | index_copy__default | 1,748 | 32 | 0.055936 | unclassified | copy service; no compute event | no compute event |
| 29 | norm_fused | 34,554 | 1 | 0.034554 | unclassified | no classified period; C ≥ D (32,256/12,648 cycles) | `norm_layer_norm_fused`: 5.952% ×6 (MVU) |
| 30 | embedding | 15,668 | 1 | 0.015668 | unclassified | copy service; no compute event | no compute event |
| 31 | index_copy__default_1 | 338 | 32 | 0.010816 | unclassified | copy service; no compute event | no compute event |
| 32 | add_3 | 296 | 32 | 0.009472 | unclassified | no classified period; C < D (80/216 cycles) | `add_43`: 1.250% ×1 (MVU) |
| 33 | matmul | 1,362 | 1 | 0.001362 | unclassified | no classified period; C < D (550/1,268 cycles) | `matmul`: 11.636% ×2 (MU) |
| 34 | cos | 1,360 | 1 | 0.001360 | unclassified | no classified period; C < D (608/1,360 cycles) | `cos`: 9.868% ×2 (MVU) |
| 35 | mul | 1,360 | 1 | 0.001360 | unclassified | no classified period; C < D (608/1,360 cycles) | `mul`: 9.868% ×2 (MVU) |
| 36 | sin | 1,360 | 1 | 0.001360 | unclassified | no classified period; C < D (608/1,360 cycles) | `sin`: 9.868% ×2 (MVU) |
| 37 | mul_1 | 1,360 | 1 | 0.001360 | unclassified | no classified period; C < D (608/1,360 cycles) | `mul_1`: 9.868% ×2 (MVU) |
| 38 | cat | 920 | 1 | 0.000920 | unclassified | copy service; no compute event | no compute event |
| 39 | slice_tensor | 680 | 1 | 0.000680 | unclassified | copy service; no compute event | no compute event |
| 40 | transpose | 680 | 1 | 0.000680 | unclassified | copy service; no compute event | no compute event |
| 41 | to_5 | 680 | 1 | 0.000680 | unclassified | copy service; no compute event | no compute event |
| 42 | to_6 | 680 | 1 | 0.000680 | unclassified | copy service; no compute event | no compute event |
| 43 | pad_default | 460 | 1 | 0.000460 | unclassified | copy service; no compute event | no compute event |
| 44 | to_2 | 208 | 1 | 0.000208 | unclassified | copy service; no compute event | no compute event |
| 45 | copy_ | 202 | 1 | 0.000202 | unclassified | copy service; no compute event | no compute event |

Total: **154.386650 ms** (`analysis.json:total_ms`); all kernel spans partition the probe exactly.

## target_bf16_n1

Source: [operations.json](/Users/rli7/Desktop/specDecoding/research/specmquant_20260929/runs/target_bf16_n1/operations.json).

| Rank | Kernel | Probe span cycles | Factor | Full target ms | Saved bound | Why / evidence | Per-op utilization × invocation count |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | mlp_gate_proj | 1,894,244 | 32 | 60.615808 | dma | repeated DRAM service > compute | `mlp_gate_proj`: 24.779% ×1 (MVU); `mlp_gate_proj_fused`: 24.779% ×255 (MVU) |
| 2 | mlp_up_proj | 1,894,244 | 32 | 60.615808 | dma | repeated DRAM service > compute | `mlp_up_proj`: 24.779% ×1 (MVU); `mlp_up_proj_fused`: 24.779% ×255 (MVU) |
| 3 | mlp_down_proj | 1,888,740 | 32 | 60.439680 | dma | repeated DRAM service > compute | `mlp_down_proj`: 24.806% ×1 (MVU); `mlp_down_proj_fused`: 24.806% ×223 (MVU) |
| 4 | self_attn_q_proj_fused | 545,892 | 32 | 17.468544 | dma | repeated DRAM service > compute | `self_attn_q_proj`: 24.806% ×1 (MVU); `self_attn_q_proj_fused_1`: 24.806% ×62 (MVU); `self_attn_q_proj_fused`: 24.806% ×1 (MVU); `transpose_1`: 16.667% ×1 (MVU) |
| 5 | self_attn_o_proj | 545,700 | 32 | 17.462400 | dma | repeated DRAM service > compute | `self_attn_o_proj`: 24.806% ×1 (MVU); `self_attn_o_proj_fused`: 24.806% ×63 (MVU) |
| 6 | lm_head | 16,840,604 | 1 | 16.840604 | dma | repeated DRAM service > compute | `lm_head`: 24.802% ×1 (MVU); `lm_head_fused`: 24.802% ×2047 (MVU) |
| 7 | matmul_1_fused | 274,880 | 32 | 8.796160 | unclassified | no classified period; C ≥ D (264,192/74,912 cycles) | `matmul_1`: 24.806% ×32 (MVU) |
| 8 | matmul_2_fused | 274,880 | 32 | 8.796160 | unclassified | no classified period; C ≥ D (264,192/74,912 cycles) | `matmul_2`: 24.806% ×32 (MVU) |
| 9 | self_attn_k_proj_fused | 141,988 | 32 | 4.543616 | dma | repeated DRAM service > compute | `self_attn_k_proj`: 24.615% ×1 (MVU); `self_attn_k_proj_fused_1`: 24.615% ×30 (MVU); `self_attn_k_proj_fused`: 24.615% ×1 (MVU); `transpose_2`: 8.333% ×1 (MVU) |
| 10 | self_attn_v_proj_fused | 141,988 | 32 | 4.543616 | dma | repeated DRAM service > compute | `self_attn_v_proj`: 24.615% ×1 (MVU); `self_attn_v_proj_fused_1`: 24.615% ×30 (MVU); `self_attn_v_proj_fused`: 24.615% ×1 (MVU); `transpose_3`: 8.333% ×1 (MVU) |
| 11 | softmax | 8,136 | 32 | 0.260352 | unclassified | no classified period; C ≥ D (6,912/4,896 cycles) | `softmax_softmax`: 7.407% ×4 (MVU) |
| 12 | mul_8_fused | 4,660 | 32 | 0.149120 | unclassified | no classified period; C < D (2,176/4,660 cycles) | `mul_8_fused`: 23.529% ×2 (MVU) |
| 13 | mul_11 | 2,156 | 32 | 0.068992 | unclassified | no classified period; C < D (512/1,644 cycles) | `mul_11`: 21.875% ×1 (MVU) |
| 14 | silu | 1,608 | 32 | 0.051456 | unclassified | no classified period; C < D (512/1,096 cycles) | `silu`: 21.875% ×1 (MVU) |
| 15 | input_layernorm | 1,452 | 32 | 0.046464 | unclassified | no classified period; C ≥ D (768/684 cycles) | `input_layernorm_layer_norm`: 4.167% ×1 (MVU) |
| 16 | post_attention_layernorm | 1,452 | 32 | 0.046464 | unclassified | no classified period; C ≥ D (768/684 cycles) | `post_attention_layernorm_layer_norm`: 4.167% ×1 (MVU) |
| 17 | mul_4_fused | 980 | 32 | 0.031360 | unclassified | no classified period; C < D (192/788 cycles) | `mul_4_fused`: 16.667% ×1 (MVU) |
| 18 | add_5 | 876 | 32 | 0.028032 | unclassified | no classified period; C < D (192/684 cycles) | `add_76`: 16.667% ×1 (MVU) |
| 19 | mul_5 | 752 | 32 | 0.024064 | unclassified | no classified period; C < D (192/560 cycles) | `mul_5`: 16.667% ×1 (MVU) |
| 20 | mul_6_fused | 596 | 32 | 0.019072 | unclassified | no classified period; C < D (96/500 cycles) | `mul_6_fused`: 8.333% ×1 (MVU) |
| 21 | cat_1 | 556 | 32 | 0.017792 | unclassified | copy service; no compute event | no compute event |
| 22 | mul_7 | 464 | 32 | 0.014848 | unclassified | no classified period; C < D (96/368 cycles) | `mul_7`: 8.333% ×1 (MVU) |
| 23 | neg | 456 | 32 | 0.014592 | unclassified | no classified period; C < D (128/328 cycles) | `neg`: 12.500% ×1 (MVU) |
| 24 | index_copy_ | 365 | 32 | 0.011680 | unclassified | copy service; no compute event | no compute event |
| 25 | index_copy__1 | 365 | 32 | 0.011680 | unclassified | copy service; no compute event | no compute event |
| 26 | cat_2 | 364 | 32 | 0.011648 | unclassified | copy service; no compute event | no compute event |
| 27 | slice_1 | 328 | 32 | 0.010496 | unclassified | copy service; no compute event | no compute event |
| 28 | slice_2 | 328 | 32 | 0.010496 | unclassified | copy service; no compute event | no compute event |
| 29 | neg_1 | 312 | 32 | 0.009984 | unclassified | no classified period; C < D (80/232 cycles) | `neg_1`: 5.000% ×1 (MVU) |
| 30 | slice_3 | 232 | 32 | 0.007424 | unclassified | copy service; no compute event | no compute event |
| 31 | slice_4 | 232 | 32 | 0.007424 | unclassified | copy service; no compute event | no compute event |
| 32 | full_default | 101 | 32 | 0.003232 | unclassified | copy service; no compute event | no compute event |
| 33 | norm | 1,452 | 1 | 0.001452 | unclassified | no classified period; C ≥ D (768/684 cycles) | `norm_layer_norm`: 4.167% ×1 (MVU) |
| 34 | matmul | 1,362 | 1 | 0.001362 | unclassified | no classified period; C < D (550/1,268 cycles) | `matmul`: 11.636% ×2 (MU) |
| 35 | add_7 | 876 | 1 | 0.000876 | unclassified | no classified period; C < D (192/684 cycles) | `add_101`: 16.667% ×1 (MVU) |
| 36 | embedding | 557 | 1 | 0.000557 | unclassified | copy service; no compute event | no compute event |
| 37 | pad_default | 457 | 1 | 0.000457 | unclassified | copy service; no compute event | no compute event |
| 38 | cos | 288 | 1 | 0.000288 | unclassified | no classified period; C < D (72/216 cycles) | `cos`: 1.389% ×1 (MVU) |
| 39 | mul | 288 | 1 | 0.000288 | unclassified | no classified period; C < D (72/216 cycles) | `mul`: 1.389% ×1 (MVU) |
| 40 | sin | 288 | 1 | 0.000288 | unclassified | no classified period; C < D (72/216 cycles) | `sin`: 1.389% ×1 (MVU) |
| 41 | mul_1 | 288 | 1 | 0.000288 | unclassified | no classified period; C < D (72/216 cycles) | `mul_1`: 1.389% ×1 (MVU) |
| 42 | slice_tensor | 208 | 1 | 0.000208 | unclassified | copy service; no compute event | no compute event |
| 43 | transpose | 208 | 1 | 0.000208 | unclassified | copy service; no compute event | no compute event |
| 44 | to_5 | 208 | 1 | 0.000208 | unclassified | copy service; no compute event | no compute event |
| 45 | to_6 | 208 | 1 | 0.000208 | unclassified | copy service; no compute event | no compute event |
| 46 | copy_ | 202 | 1 | 0.000202 | unclassified | copy service; no compute event | no compute event |
| 47 | to_2 | 202 | 1 | 0.000202 | unclassified | copy service; no compute event | no compute event |

Total: **260.986160 ms** (`analysis.json:total_ms`); all kernel spans partition the probe exactly.

## target_bf16_n7

Source: [operations.json](/Users/rli7/Desktop/specDecoding/research/specmquant_20260929/runs/target_bf16_n7/operations.json).

| Rank | Kernel | Probe span cycles | Factor | Full target ms | Saved bound | Why / evidence | Per-op utilization × invocation count |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | mlp_up_proj_fused | 1,898,014 | 32 | 60.736448 | dma | repeated DRAM service > compute | `mlp_up_proj`: 10.512% ×7 (MU); `mlp_up_proj_fused_1`: 10.512% ×210 (MU+MVU); `mlp_up_proj_fused`: 10.512% ×7 (MU+MVU) |
| 2 | mlp_gate_proj_fused | 1,894,690 | 32 | 60.630080 | dma | repeated DRAM service > compute | `mlp_gate_proj`: 10.512% ×7 (MU); `mlp_gate_proj_fused_1`: 10.512% ×210 (MU+MVU); `mlp_gate_proj_fused`: 10.512% ×7 (MU+MVU); `mlp_gate_proj_silu`: 21.875% ×7 (MVU) |
| 3 | mlp_down_proj_fused | 1,892,507 | 32 | 60.560224 | dma | repeated DRAM service > compute | `mlp_down_proj`: 10.579% ×2 (MU); `mlp_down_proj_fused_1`: 10.579% ×220 (MU+MVU); `mlp_down_proj_fused`: 10.579% ×2 (MU+MVU) |
| 4 | self_attn_o_proj_fused | 545,334 | 32 | 17.450688 | dma | repeated DRAM service > compute | `self_attn_o_proj`: 10.512% ×2 (MU); `self_attn_o_proj_fused_1`: 10.512% ×60 (MU+MVU); `self_attn_o_proj_fused`: 10.512% ×2 (MU+MVU) |
| 5 | self_attn_q_proj_fused | 544,238 | 32 | 17.415616 | dma | repeated DRAM service > compute | `self_attn_q_proj`: 10.512% ×2 (MU); `self_attn_q_proj_fused_1`: 10.512% ×60 (MU+MVU); `self_attn_q_proj_fused`: 10.512% ×2 (MU+MVU) |
| 6 | lm_head | 16,850,731 | 1 | 16.850731 | dma | repeated DRAM service > compute | `lm_head`: 10.606% ×2004 (MU) |
| 7 | matmul_1_fused | 191,142 | 32 | 6.116544 | unclassified | no classified period; C ≥ D (152,128/88,516 cycles) | `matmul_1_fused`: 9.424% ×32 (MU+MVU) |
| 8 | matmul_2_fused | 184,044 | 32 | 5.889408 | unclassified | no classified period; C ≥ D (143,744/87,968 cycles) | `matmul_2_fused`: 9.973% ×32 (MU+MVU) |
| 9 | self_attn_k_proj_fused | 139,790 | 32 | 4.473280 | dma | repeated DRAM service > compute | `self_attn_k_proj`: 10.424% ×1 (MU); `self_attn_k_proj_fused_1`: 10.424% ×14 (MU+MVU); `self_attn_k_proj_fused`: 10.424% ×1 (MU+MVU) |
| 10 | self_attn_v_proj_fused | 139,790 | 32 | 4.473280 | dma | repeated DRAM service > compute | `self_attn_v_proj`: 10.424% ×1 (MU); `self_attn_v_proj_fused_1`: 10.424% ×14 (MU+MVU); `self_attn_v_proj_fused`: 10.424% ×1 (MU+MVU) |
| 11 | softmax | 48,072 | 32 | 1.538304 | compute | repeated compute service ≥ DRAM; MU ingestion/banks for matrix ops | `softmax_softmax`: 7.778% ×16 (MVU) |
| 12 | input_layernorm | 6,060 | 32 | 0.193920 | unclassified | no classified period; C ≥ D (3,840/2,220 cycles) | `input_layernorm_layer_norm`: 5.833% ×1 (MVU) |
| 13 | post_attention_layernorm | 6,060 | 32 | 0.193920 | unclassified | no classified period; C ≥ D (3,840/2,220 cycles) | `post_attention_layernorm_layer_norm`: 5.833% ×1 (MVU) |
| 14 | mul_4_fused | 3,416 | 32 | 0.109312 | unclassified | no classified period; C < D (1,024/3,416 cycles) | `mul_4_fused`: 21.875% ×2 (MVU) |
| 15 | mul_5 | 2,320 | 32 | 0.074240 | unclassified | no classified period; C < D (1,024/2,320 cycles) | `mul_5`: 21.875% ×2 (MVU) |
| 16 | cat_1 | 2,092 | 32 | 0.066944 | unclassified | copy service; no compute event | no compute event |
| 17 | mul_6_fused | 1,388 | 32 | 0.044416 | unclassified | no classified period; C < D (288/1,100 cycles) | `mul_6_fused`: 19.444% ×1 (MVU) |
| 18 | neg | 1,296 | 32 | 0.041472 | unclassified | no classified period; C < D (576/1,296 cycles) | `neg`: 19.444% ×2 (MVU) |
| 19 | slice_1 | 1,096 | 32 | 0.035072 | unclassified | copy service; no compute event | no compute event |
| 20 | slice_2 | 1,096 | 32 | 0.035072 | unclassified | copy service; no compute event | no compute event |
| 21 | mul_7 | 976 | 32 | 0.031232 | unclassified | no classified period; C < D (352/976 cycles) | `mul_7`: 15.909% ×2 (MVU) |
| 22 | index_copy_ | 749 | 32 | 0.023968 | unclassified | copy service; no compute event | no compute event |
| 23 | index_copy__1 | 749 | 32 | 0.023968 | unclassified | copy service; no compute event | no compute event |
| 24 | cat_2 | 748 | 32 | 0.023936 | unclassified | copy service; no compute event | no compute event |
| 25 | neg_1 | 600 | 32 | 0.019200 | unclassified | no classified period; C < D (176/424 cycles) | `neg_1`: 15.909% ×1 (MVU) |
| 26 | slice_3 | 424 | 32 | 0.013568 | unclassified | copy service; no compute event | no compute event |
| 27 | slice_4 | 424 | 32 | 0.013568 | unclassified | copy service; no compute event | no compute event |
| 28 | add_3 | 282 | 32 | 0.009024 | unclassified | no classified period; C < D (80/202 cycles) | `add_53`: 1.250% ×1 (MVU) |
| 29 | norm | 6,060 | 1 | 0.006060 | unclassified | no classified period; C ≥ D (3,840/2,220 cycles) | `norm_layer_norm`: 5.833% ×1 (MVU) |
| 30 | embedding | 2,093 | 1 | 0.002093 | unclassified | copy service; no compute event | no compute event |
| 31 | matmul | 1,362 | 1 | 0.001362 | unclassified | no classified period; C < D (550/1,268 cycles) | `matmul`: 11.636% ×2 (MU) |
| 32 | pad_default | 457 | 1 | 0.000457 | unclassified | copy service; no compute event | no compute event |
| 33 | cos | 432 | 1 | 0.000432 | unclassified | no classified period; C < D (120/312 cycles) | `cos`: 5.833% ×1 (MVU) |
| 34 | mul | 432 | 1 | 0.000432 | unclassified | no classified period; C < D (120/312 cycles) | `mul`: 5.833% ×1 (MVU) |
| 35 | sin | 432 | 1 | 0.000432 | unclassified | no classified period; C < D (120/312 cycles) | `sin`: 5.833% ×1 (MVU) |
| 36 | mul_1 | 432 | 1 | 0.000432 | unclassified | no classified period; C < D (120/312 cycles) | `mul_1`: 5.833% ×1 (MVU) |
| 37 | cat | 284 | 1 | 0.000284 | unclassified | copy service; no compute event | no compute event |
| 38 | slice_tensor | 256 | 1 | 0.000256 | unclassified | copy service; no compute event | no compute event |
| 39 | transpose | 256 | 1 | 0.000256 | unclassified | copy service; no compute event | no compute event |
| 40 | to_5 | 256 | 1 | 0.000256 | unclassified | copy service; no compute event | no compute event |
| 41 | to_6 | 256 | 1 | 0.000256 | unclassified | copy service; no compute event | no compute event |
| 42 | copy_ | 202 | 1 | 0.000202 | unclassified | copy service; no compute event | no compute event |
| 43 | to_2 | 202 | 1 | 0.000202 | unclassified | copy service; no compute event | no compute event |

Total: **257.100847 ms** (`analysis.json:total_ms`); all kernel spans partition the probe exactly.

## target_bf16_n60

Source: [operations.json](/Users/rli7/Desktop/specDecoding/research/specmquant_20260929/runs/target_bf16_n60/operations.json).

| Rank | Kernel | Probe span cycles | Factor | Full target ms | Saved bound | Why / evidence | Per-op utilization × invocation count |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | mlp_down_proj_fused | 2,007,737 | 32 | 64.247584 | dma | repeated DRAM service > compute | `mlp_down_proj`: 90.378% ×4 (MU); `mlp_down_proj_fused_1`: 90.378% ×216 (MU+MVU); `mlp_down_proj_fused`: 90.378% ×4 (MU+MVU) |
| 2 | mlp_up_proj_fused | 1,967,756 | 32 | 62.968192 | dma | repeated DRAM service > compute | `mlp_up_proj_fused`: 90.842% ×224 (MU+MVU) |
| 3 | mlp_gate_proj_fused | 1,918,476 | 32 | 61.391232 | dma | repeated DRAM service > compute | `mlp_gate_proj_fused`: 90.842% ×224 (MU+MVU) |
| 4 | self_attn_o_proj_fused | 570,643 | 32 | 18.260576 | dma | repeated DRAM service > compute | `self_attn_o_proj_fused`: 90.675% ×64 (MU+MVU) |
| 5 | self_attn_q_proj_fused | 564,603 | 32 | 18.067296 | dma | repeated DRAM service > compute | `self_attn_q_proj`: 89.826% ×2 (MU); `self_attn_q_proj_fused_1`: 89.826% ×60 (MU+MVU); `self_attn_q_proj_fused`: 89.826% ×2 (MU+MVU) |
| 6 | lm_head | 17,069,833 | 1 | 17.069833 | dma | repeated DRAM service > compute | `lm_head`: 90.902% ×2004 (MU) |
| 7 | softmax | 382,664 | 32 | 12.245248 | compute | repeated compute service ≥ DRAM; MU ingestion/banks for matrix ops | `softmax_softmax`: 8.197% ×32 (MVU) |
| 8 | matmul_1_fused | 228,666 | 32 | 7.317312 | unclassified | no classified period; C < D (158,912/207,236 cycles) | `matmul_1_fused`: 77.326% ×32 (MU+MVU) |
| 9 | matmul_2_fused | 215,526 | 32 | 6.896832 | unclassified | no classified period; C < D (147,136/203,296 cycles) | `matmul_2_fused`: 83.515% ×32 (MU+MVU) |
| 10 | self_attn_k_proj_fused | 148,283 | 32 | 4.745056 | dma | repeated DRAM service > compute | `self_attn_k_proj`: 89.077% ×1 (MU); `self_attn_k_proj_fused_1`: 89.077% ×14 (MU+MVU); `self_attn_k_proj_fused`: 89.077% ×1 (MU+MVU) |
| 11 | self_attn_v_proj_fused | 148,283 | 32 | 4.745056 | dma | repeated DRAM service > compute | `self_attn_v_proj`: 89.077% ×1 (MU); `self_attn_v_proj_fused_1`: 89.077% ×14 (MU+MVU); `self_attn_v_proj_fused`: 89.077% ×1 (MU+MVU) |
| 12 | input_layernorm | 35,244 | 32 | 1.127808 | unclassified | no classified period; C ≥ D (32,256/16,788 cycles) | `input_layernorm_layer_norm`: 5.952% ×6 (MVU) |
| 13 | post_attention_layernorm | 35,244 | 32 | 1.127808 | unclassified | no classified period; C ≥ D (32,256/16,788 cycles) | `post_attention_layernorm_layer_norm`: 5.952% ×6 (MVU) |
| 14 | mul_4_fused | 23,980 | 32 | 0.767360 | unclassified | no classified period; C < D (7,808/23,980 cycles) | `mul_4_fused`: 24.590% ×2 (MVU) |
| 15 | mul_5 | 16,100 | 32 | 0.515200 | unclassified | no classified period; C < D (7,808/16,100 cycles) | `mul_5`: 24.590% ×2 (MVU) |
| 16 | cat_1 | 15,660 | 32 | 0.501120 | unclassified | copy service; no compute event | no compute event |
| 17 | neg | 8,080 | 32 | 0.258560 | unclassified | no classified period; C < D (3,968/8,080 cycles) | `neg`: 24.194% ×2 (MVU) |
| 18 | slice_1 | 7,880 | 32 | 0.252160 | unclassified | copy service; no compute event | no compute event |
| 19 | slice_2 | 7,880 | 32 | 0.252160 | unclassified | copy service; no compute event | no compute event |
| 20 | mul_6_fused | 6,700 | 32 | 0.214400 | unclassified | no classified period; C < D (2,048/6,700 cycles) | `mul_6_fused`: 23.438% ×2 (MVU) |
| 21 | mul_7 | 4,580 | 32 | 0.146560 | unclassified | no classified period; C < D (2,048/4,580 cycles) | `mul_7`: 23.438% ×2 (MVU) |
| 22 | index_copy_ | 4,148 | 32 | 0.132736 | unclassified | copy service; no compute event | no compute event |
| 23 | index_copy__1 | 4,148 | 32 | 0.132736 | unclassified | copy service; no compute event | no compute event |
| 24 | cat_2 | 4,140 | 32 | 0.132480 | unclassified | copy service; no compute event | no compute event |
| 25 | neg_1 | 2,320 | 32 | 0.074240 | unclassified | no classified period; C < D (1,088/2,320 cycles) | `neg_1`: 22.059% ×2 (MVU) |
| 26 | slice_3 | 2,120 | 32 | 0.067840 | unclassified | copy service; no compute event | no compute event |
| 27 | slice_4 | 2,120 | 32 | 0.067840 | unclassified | copy service; no compute event | no compute event |
| 28 | norm | 35,244 | 1 | 0.035244 | unclassified | no classified period; C ≥ D (32,256/16,788 cycles) | `norm_layer_norm`: 5.952% ×6 (MVU) |
| 29 | embedding | 15,668 | 1 | 0.015668 | unclassified | copy service; no compute event | no compute event |
| 30 | add_3 | 296 | 32 | 0.009472 | unclassified | no classified period; C < D (80/216 cycles) | `add_45`: 1.250% ×1 (MVU) |
| 31 | matmul | 1,362 | 1 | 0.001362 | unclassified | no classified period; C < D (550/1,268 cycles) | `matmul`: 11.636% ×2 (MU) |
| 32 | cos | 1,360 | 1 | 0.001360 | unclassified | no classified period; C < D (608/1,360 cycles) | `cos`: 9.868% ×2 (MVU) |
| 33 | mul | 1,360 | 1 | 0.001360 | unclassified | no classified period; C < D (608/1,360 cycles) | `mul`: 9.868% ×2 (MVU) |
| 34 | sin | 1,360 | 1 | 0.001360 | unclassified | no classified period; C < D (608/1,360 cycles) | `sin`: 9.868% ×2 (MVU) |
| 35 | mul_1 | 1,360 | 1 | 0.001360 | unclassified | no classified period; C < D (608/1,360 cycles) | `mul_1`: 9.868% ×2 (MVU) |
| 36 | cat | 920 | 1 | 0.000920 | unclassified | copy service; no compute event | no compute event |
| 37 | slice_tensor | 680 | 1 | 0.000680 | unclassified | copy service; no compute event | no compute event |
| 38 | transpose | 680 | 1 | 0.000680 | unclassified | copy service; no compute event | no compute event |
| 39 | to_5 | 680 | 1 | 0.000680 | unclassified | copy service; no compute event | no compute event |
| 40 | to_6 | 680 | 1 | 0.000680 | unclassified | copy service; no compute event | no compute event |
| 41 | pad_default | 460 | 1 | 0.000460 | unclassified | copy service; no compute event | no compute event |
| 42 | to_2 | 208 | 1 | 0.000208 | unclassified | copy service; no compute event | no compute event |
| 43 | copy_ | 202 | 1 | 0.000202 | unclassified | copy service; no compute event | no compute event |

Total: **283.796921 ms** (`analysis.json:total_ms`); all kernel spans partition the probe exactly.
