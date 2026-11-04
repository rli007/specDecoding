# Figure 2 / Figure 1 on Sphinx, calibrated Voyager
All latencies are Voyager cost-model estimates (ms). Seeded random weights, one layer extrapolated x32 unless noted, 1024-token prefix, 2048-slot cache, no KIVI.
Compiler commit(s): db08440dba23e82e7c692e43519a01bf71794a9d

## Headline: the N=1 -> N=2 step
- BF16: N=1 261.70 ms, N=2 253.74 ms, ratio 0.970
- NF4/INT6 (Sphinx): N=1 77.61 ms, N=2 132.12 ms, ratio 1.702
- INT8 (W8A8 analog): N=1 140.40 ms, N=2 140.26 ms, ratio 0.999
- W4A16 analog: N=1 83.39 ms, N=2 130.74 ms, ratio 1.568
- NVFP4: N=1 191.66 ms, N=2 243.12 ms, ratio 1.269

GEMM dispatch (units the cost model priced each GEMM on):
- target_bf16_n1: {'mma': 1, 'vector': 18}
- target_bf16_n1_bw128: {'mma': 1, 'vector': 19}
- target_bf16_n1_bw256: {'mma': 1, 'vector': 19}
- target_bf16_n1_bw32: {'mma': 1, 'vector': 18}
- target_bf16_n2: {'mma': 10, 'mma+vector': 22}
- target_bf16_n2_bw128: {'mma': 10, 'mma+vector': 22}
- target_bf16_n2_bw256: {'mma': 7, 'mma+vector': 16}
- target_bf16_n2_bw32: {'mma': 10, 'mma+vector': 22}
- target_int8_n1: {'mma': 1, 'vector': 22}
- target_int8_n2: {'mma': 7, 'mma+vector': 19}
- target_nf4_n1: {'mma': 1, 'vector': 15}
- target_nf4_n1_bw128: {'mma': 1, 'vector': 14}
- target_nf4_n1_bw256: {'mma': 1, 'vector': 15}
- target_nf4_n1_bw32: {'mma': 1, 'vector': 16}
- target_nf4_n2: {'mma': 7, 'mma+vector': 19}
- target_nf4_n2_bw128: {'mma': 5, 'mma+vector': 15}
- target_nf4_n2_bw256: {'mma': 5, 'mma+vector': 15}
- target_nf4_n2_bw32: {'mma': 5, 'mma+vector': 15}
- target_nvfp4_n1: {'mma': 1, 'vector': 21}
- target_nvfp4_n2: {'mma': 8, 'mma+vector': 18}
- target_w4a16_n1: {'mma': 1, 'vector': 11}
- target_w4a16_n2: {'mma': 8, 'mma+vector': 18}

## Panel (b): verification / decoding ratio, 64 GB/s
| precision | N | target_ms | ratio |
|---|---|---|---|
| bf16 | 1 | 261.695 | 1.0 |
| bf16 | 2 | 253.74 | 0.9696 |
| bf16 | 4 | 254.817 | 0.9737 |
| bf16 | 8 | 256.941 | 0.9818 |
| bf16 | 16 | 261.107 | 0.9978 |
| bf16 | 24 | 265.247 | 1.0136 |
| bf16 | 30 | 268.341 | 1.0254 |
| bf16 | 32 | 269.388 | 1.0294 |
| bf16 | 40 | 273.498 | 1.0451 |
| bf16 | 50 | 279.165 | 1.0668 |
| bf16 | 60 | 283.287 | 1.0825 |
| nf4 | 1 | 77.614 | 1.0 |
| nf4 | 2 | 132.117 | 1.7022 |
| nf4 | 4 | 132.795 | 1.711 |
| nf4 | 8 | 134.112 | 1.7279 |
| nf4 | 16 | 136.984 | 1.7649 |
| nf4 | 24 | 139.973 | 1.8034 |
| nf4 | 30 | 141.983 | 1.8293 |
| nf4 | 32 | 142.632 | 1.8377 |
| nf4 | 40 | 145.273 | 1.8717 |
| nf4 | 50 | 148.596 | 1.9145 |
| nf4 | 60 | 151.887 | 1.9569 |
| int8 | 1 | 140.404 | 1.0 |
| int8 | 2 | 140.261 | 0.999 |
| int8 | 4 | 141.136 | 1.0052 |
| int8 | 8 | 142.834 | 1.0173 |
| int8 | 16 | 146.054 | 1.0402 |
| int8 | 24 | 149.293 | 1.0633 |
| int8 | 30 | 151.769 | 1.0809 |
| int8 | 40 | 155.886 | 1.1103 |
| int8 | 50 | 160.632 | 1.1441 |
| int8 | 60 | 165.295 | 1.1773 |
| w4a16 | 1 | 83.392 | 1.0 |
| w4a16 | 2 | 130.738 | 1.5678 |
| w4a16 | 4 | 131.503 | 1.5769 |
| w4a16 | 8 | 133.004 | 1.5949 |
| w4a16 | 16 | 135.923 | 1.6299 |
| w4a16 | 24 | 138.738 | 1.6637 |
| w4a16 | 30 | 140.847 | 1.689 |
| w4a16 | 40 | 144.357 | 1.7311 |
| w4a16 | 50 | 147.868 | 1.7732 |
| w4a16 | 60 | 151.863 | 1.8211 |
| nvfp4 | 1 | 191.656 | 1.0 |
| nvfp4 | 2 | 243.125 | 1.2686 |
| nvfp4 | 4 | 244.722 | 1.2769 |
| nvfp4 | 8 | 247.92 | 1.2936 |
| nvfp4 | 16 | 254.043 | 1.3255 |
| nvfp4 | 24 | 261.06 | 1.3621 |
| nvfp4 | 30 | 266.227 | 1.3891 |
| nvfp4 | 40 | 274.411 | 1.4318 |
| nvfp4 | 50 | 282.463 | 1.4738 |
| nvfp4 | 60 | 291.808 | 1.5226 |

## Panel (a)+(c): acceptance joined to cost
Round composition: EAGLE-3 = target(N) + depth * frontier(width) + carry(carry_width) + controller_ms (carry width 4, controller 0.0 ms); chain SD = target(k + 1) + k * draft1b(1).

| precision | method | N | depth | width | tokens_per_round | acceptance_precision | target_ms | draft_ms | carry_ms | round_ms | verify_ratio | tok_s | seq_tok_s | speedup | speedup_vs_bf16_seq | break_even_tokens | flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bf16 | eagle3 | 60 | 5 | 10 | 4.772 | bf16 | 283.287 | 63.012 | 14.114 | 360.413 | 1.0825 | 13.24 | 3.821 | 3.4649 | 3.4649 | 1.377 |  |
| bf16 | eagle3 | 24 | 5 | 6 | 4.325 | bf16 | 265.247 | 62.523 | 14.114 | 341.884 | 1.0136 | 12.65 | 3.821 | 3.3106 | 3.3106 | 1.306 |  |
| bf16 | chain_sd | 8 | 7 | 1 | 5.33 | bf16 | 256.941 | 318.225 | 0.0 | 575.166 | 0.9818 | 9.267 | 3.821 | 2.4251 | 2.4251 | 2.198 |  |
| bf16 | eagle3 | 30 | 5 | 10 | 4.465 | bf16 | 268.341 | 63.012 | 14.114 | 345.467 | 1.0254 | 12.925 | 3.821 | 3.3823 | 3.3823 | 1.32 |  |
| bf16 | eagle3 | 40 | 5 | 10 | 4.553 | bf16 | 273.498 | 63.012 | 14.114 | 350.624 | 1.0451 | 12.985 | 3.821 | 3.3982 | 3.3982 | 1.34 |  |
| bf16 | eagle3 | 50 | 5 | 10 | 4.707 | bf16 | 279.165 | 63.012 | 14.114 | 356.291 | 1.0668 | 13.211 | 3.821 | 3.4573 | 3.4573 | 1.361 |  |
| nf4 | eagle3 | 60 | 5 | 10 | 4.703 | nf4_oracle | 151.887 | 32.371 | 6.224 | 190.482 | 1.9569 | 24.69 | 12.884 | 1.9163 | 6.4613 | 2.454 | oracle |
| nf4 | eagle3 | 24 | 5 | 6 | 4.292 | nf4_oracle | 139.973 | 32.063 | 6.224 | 178.259 | 1.8034 | 24.077 | 12.884 | 1.8687 | 6.3009 | 2.297 | oracle |
| nf4 | eagle3 | 28 | 5 | 6 | 4.375 | nf4_oracle | 141.313 | 32.063 | 6.224 | 179.6 | 1.8207 | 24.36 | 12.884 | 1.8907 | 6.3748 | 2.314 | interp(24,30);oracle |
| nf4 | chain_sd | 8 | 7 | 1 | 5.33 | bf16 | 134.112 | 110.247 | 0.0 | 244.359 | 1.7279 | 21.812 | 12.884 | 1.6929 | 5.7081 | 3.148 | borrowed_bf16_acceptance |
| nf4 | eagle3 | 30 | 5 | 10 | 4.396 | nf4_oracle | 141.983 | 32.371 | 6.224 | 180.578 | 1.8293 | 24.344 | 12.884 | 1.8894 | 6.3707 | 2.327 | oracle |
| nf4 | eagle3 | 40 | 5 | 10 | 4.55 | nf4_oracle | 145.273 | 32.371 | 6.224 | 183.868 | 1.8717 | 24.746 | 12.884 | 1.9206 | 6.4759 | 2.369 | oracle |
| nf4 | eagle3 | 50 | 5 | 10 | 4.631 | nf4_oracle | 148.596 | 32.371 | 6.224 | 187.191 | 1.9145 | 24.739 | 12.884 | 1.9201 | 6.4742 | 2.412 | oracle |
| int8 | eagle3 | 60 | 5 | 10 | 4.703 | nf4_oracle | 165.295 | 32.371 | 6.224 | 203.89 | 1.1773 | 23.066 | 7.122 | 3.2386 | 6.0364 | 1.452 | borrowed_nf4_drafter;borrowed_nf4_drafter;borrowed_nf4_acceptance;oracle |
| int8 | eagle3 | 24 | 5 | 6 | 4.292 | nf4_oracle | 149.293 | 32.063 | 6.224 | 187.58 | 1.0633 | 22.881 | 7.122 | 3.2126 | 5.9878 | 1.336 | borrowed_nf4_drafter;borrowed_nf4_drafter;borrowed_nf4_acceptance;oracle |
| int8 | eagle3 | 28 | 5 | 6 | 4.375 | nf4_oracle | 150.944 | 32.063 | 6.224 | 189.231 | 1.0751 | 23.12 | 7.122 | 3.2461 | 6.0504 | 1.348 | interp(24,30);borrowed_nf4_drafter;borrowed_nf4_drafter;borrowed_nf4_acceptance;oracle |
| int8 | chain_sd | 8 | 7 | 1 | 5.33 | bf16 | 142.834 | 110.247 | 0.0 | 253.081 | 1.0173 | 21.06 | 7.122 | 2.957 | 5.5114 | 1.803 | borrowed_nf4_drafter;borrowed_bf16_acceptance |
| int8 | eagle3 | 30 | 5 | 10 | 4.396 | nf4_oracle | 151.769 | 32.371 | 6.224 | 190.364 | 1.0809 | 23.093 | 7.122 | 3.2423 | 6.0432 | 1.356 | borrowed_nf4_drafter;borrowed_nf4_drafter;borrowed_nf4_acceptance;oracle |
| int8 | eagle3 | 40 | 5 | 10 | 4.55 | nf4_oracle | 155.886 | 32.371 | 6.224 | 194.481 | 1.1103 | 23.396 | 7.122 | 3.2848 | 6.1225 | 1.385 | borrowed_nf4_drafter;borrowed_nf4_drafter;borrowed_nf4_acceptance;oracle |
| int8 | eagle3 | 50 | 5 | 10 | 4.631 | nf4_oracle | 160.632 | 32.371 | 6.224 | 199.226 | 1.1441 | 23.245 | 7.122 | 3.2637 | 6.0831 | 1.419 | borrowed_nf4_drafter;borrowed_nf4_drafter;borrowed_nf4_acceptance;oracle |
| w4a16 | eagle3 | 60 | 5 | 10 | 4.703 | nf4_oracle | 151.863 | 32.371 | 6.224 | 190.458 | 1.8211 | 24.693 | 11.992 | 2.0592 | 6.4621 | 2.284 | borrowed_nf4_drafter;borrowed_nf4_drafter;borrowed_nf4_acceptance;oracle |
| w4a16 | eagle3 | 24 | 5 | 6 | 4.292 | nf4_oracle | 138.738 | 32.063 | 6.224 | 177.025 | 1.6637 | 24.245 | 11.992 | 2.0219 | 6.3449 | 2.123 | borrowed_nf4_drafter;borrowed_nf4_drafter;borrowed_nf4_acceptance;oracle |
| w4a16 | eagle3 | 28 | 5 | 6 | 4.375 | nf4_oracle | 140.144 | 32.063 | 6.224 | 178.431 | 1.6805 | 24.519 | 11.992 | 2.0447 | 6.4166 | 2.14 | interp(24,30);borrowed_nf4_drafter;borrowed_nf4_drafter;borrowed_nf4_acceptance;oracle |
| w4a16 | chain_sd | 8 | 7 | 1 | 5.33 | bf16 | 133.004 | 110.247 | 0.0 | 243.251 | 1.5949 | 21.912 | 11.992 | 1.8272 | 5.7341 | 2.917 | borrowed_nf4_drafter;borrowed_bf16_acceptance |
| w4a16 | eagle3 | 30 | 5 | 10 | 4.396 | nf4_oracle | 140.847 | 32.371 | 6.224 | 179.441 | 1.689 | 24.498 | 11.992 | 2.043 | 6.4111 | 2.152 | borrowed_nf4_drafter;borrowed_nf4_drafter;borrowed_nf4_acceptance;oracle |
| w4a16 | eagle3 | 40 | 5 | 10 | 4.55 | nf4_oracle | 144.357 | 32.371 | 6.224 | 182.952 | 1.7311 | 24.87 | 11.992 | 2.074 | 6.5083 | 2.194 | borrowed_nf4_drafter;borrowed_nf4_drafter;borrowed_nf4_acceptance;oracle |
| w4a16 | eagle3 | 50 | 5 | 10 | 4.631 | nf4_oracle | 147.868 | 32.371 | 6.224 | 186.463 | 1.7732 | 24.836 | 11.992 | 2.0711 | 6.4995 | 2.236 | borrowed_nf4_drafter;borrowed_nf4_drafter;borrowed_nf4_acceptance;oracle |
| nvfp4 | eagle3 | 60 | 5 | 10 | 4.703 | nf4_oracle | 291.808 | 32.371 | 6.224 | 330.403 | 1.5226 | 14.234 | 5.218 | 2.7281 | 3.725 | 1.724 | borrowed_nf4_drafter;borrowed_nf4_drafter;borrowed_nf4_acceptance;oracle |
| nvfp4 | eagle3 | 24 | 5 | 6 | 4.292 | nf4_oracle | 261.06 | 32.063 | 6.224 | 299.346 | 1.3621 | 14.338 | 5.218 | 2.7479 | 3.7522 | 1.562 | borrowed_nf4_drafter;borrowed_nf4_drafter;borrowed_nf4_acceptance;oracle |
| nvfp4 | eagle3 | 28 | 5 | 6 | 4.375 | nf4_oracle | 264.504 | 32.063 | 6.224 | 302.791 | 1.3801 | 14.449 | 5.218 | 2.7692 | 3.7812 | 1.58 | interp(24,30);borrowed_nf4_drafter;borrowed_nf4_drafter;borrowed_nf4_acceptance;oracle |
| nvfp4 | chain_sd | 8 | 7 | 1 | 5.33 | bf16 | 247.92 | 110.247 | 0.0 | 358.168 | 1.2936 | 14.881 | 5.218 | 2.8521 | 3.8944 | 1.869 | borrowed_nf4_drafter;borrowed_bf16_acceptance |
| nvfp4 | eagle3 | 30 | 5 | 10 | 4.396 | nf4_oracle | 266.227 | 32.371 | 6.224 | 304.821 | 1.3891 | 14.422 | 5.218 | 2.764 | 3.7741 | 1.59 | borrowed_nf4_drafter;borrowed_nf4_drafter;borrowed_nf4_acceptance;oracle |
| nvfp4 | eagle3 | 40 | 5 | 10 | 4.55 | nf4_oracle | 274.411 | 32.371 | 6.224 | 313.006 | 1.4318 | 14.536 | 5.218 | 2.786 | 3.8041 | 1.633 | borrowed_nf4_drafter;borrowed_nf4_drafter;borrowed_nf4_acceptance;oracle |
| nvfp4 | eagle3 | 50 | 5 | 10 | 4.631 | nf4_oracle | 282.463 | 32.371 | 6.224 | 321.058 | 1.4738 | 14.424 | 5.218 | 2.7645 | 3.7747 | 1.675 | borrowed_nf4_drafter;borrowed_nf4_drafter;borrowed_nf4_acceptance;oracle |

## Figure 1: quantization alone vs quantization + SD (vs BF16 sequential)
| precision | method | N | quant_only_speedup | sd_relative_speedup | total_speedup_vs_bf16_seq | naive_product_if_multiplicative | flags |
|---|---|---|---|---|---|---|---|
| bf16 | eagle3 | 24 | 1.0 | 3.3106 | 3.3106 | 3.3106 |  |
| bf16 | eagle3 | 60 | 1.0 | 3.4649 | 3.4649 | 3.4649 |  |
| nf4 | eagle3 | 24 | 3.3717 | 1.8687 | 6.3008 | 11.1625 | oracle |
| nf4 | eagle3 | 60 | 3.3717 | 1.9163 | 6.4613 | 11.6827 | oracle |
| int8 | eagle3 | 24 | 1.8639 | 3.2126 | 5.9879 | 6.1705 | borrowed_nf4_drafter;borrowed_nf4_drafter;borrowed_nf4_acceptance;oracle |
| int8 | eagle3 | 60 | 1.8639 | 3.2386 | 6.0363 | 6.4581 | borrowed_nf4_drafter;borrowed_nf4_drafter;borrowed_nf4_acceptance;oracle |
| w4a16 | eagle3 | 24 | 3.1381 | 2.0219 | 6.345 | 10.3891 | borrowed_nf4_drafter;borrowed_nf4_drafter;borrowed_nf4_acceptance;oracle |
| w4a16 | eagle3 | 60 | 3.1381 | 2.0592 | 6.462 | 10.8733 | borrowed_nf4_drafter;borrowed_nf4_drafter;borrowed_nf4_acceptance;oracle |
| nvfp4 | eagle3 | 24 | 1.3654 | 2.7479 | 3.7521 | 4.5204 | borrowed_nf4_drafter;borrowed_nf4_drafter;borrowed_nf4_acceptance;oracle |
| nvfp4 | eagle3 | 60 | 1.3654 | 2.7281 | 3.7251 | 4.7311 | borrowed_nf4_drafter;borrowed_nf4_drafter;borrowed_nf4_acceptance;oracle |

## Bandwidth sweep: ratio vs N per DRAM GB/s
| precision | bandwidth | N | target_ms | ratio |
|---|---|---|---|---|
| bf16 | 32.0 | 1 | 519.512 | 1.0 |
| bf16 | 32.0 | 2 | 493.542 | 0.95 |
| bf16 | 32.0 | 8 | 499.831 | 0.9621 |
| bf16 | 32.0 | 24 | 516.32 | 0.9939 |
| bf16 | 32.0 | 60 | 557.31 | 1.0728 |
| bf16 | 64.0 | 1 | 261.695 | 1.0 |
| bf16 | 64.0 | 2 | 253.74 | 0.9696 |
| bf16 | 64.0 | 4 | 254.817 | 0.9737 |
| bf16 | 64.0 | 8 | 256.941 | 0.9818 |
| bf16 | 64.0 | 16 | 261.107 | 0.9978 |
| bf16 | 64.0 | 24 | 265.247 | 1.0136 |
| bf16 | 64.0 | 30 | 268.341 | 1.0254 |
| bf16 | 64.0 | 32 | 269.388 | 1.0294 |
| bf16 | 64.0 | 40 | 273.498 | 1.0451 |
| bf16 | 64.0 | 50 | 279.165 | 1.0668 |
| bf16 | 64.0 | 60 | 283.287 | 1.0825 |
| bf16 | 128.0 | 1 | 134.447 | 1.0 |
| bf16 | 128.0 | 2 | 133.839 | 0.9955 |
| bf16 | 128.0 | 8 | 135.511 | 1.0079 |
| bf16 | 128.0 | 24 | 139.81 | 1.0399 |
| bf16 | 128.0 | 60 | 151.902 | 1.1298 |
| bf16 | 256.0 | 1 | 70.877 | 1.0 |
| bf16 | 256.0 | 2 | 127.819 | 1.8034 |
| bf16 | 256.0 | 8 | 128.209 | 1.8089 |
| bf16 | 256.0 | 24 | 130.707 | 1.8441 |
| bf16 | 256.0 | 60 | 134.247 | 1.8941 |
| int8 | 64.0 | 1 | 140.404 | 1.0 |
| int8 | 64.0 | 2 | 140.261 | 0.999 |
| int8 | 64.0 | 4 | 141.136 | 1.0052 |
| int8 | 64.0 | 8 | 142.834 | 1.0173 |
| int8 | 64.0 | 16 | 146.054 | 1.0402 |
| int8 | 64.0 | 24 | 149.293 | 1.0633 |
| int8 | 64.0 | 30 | 151.769 | 1.0809 |
| int8 | 64.0 | 40 | 155.886 | 1.1103 |
| int8 | 64.0 | 50 | 160.632 | 1.1441 |
| int8 | 64.0 | 60 | 165.295 | 1.1773 |
| nf4 | 32.0 | 1 | 148.015 | 1.0 |
| nf4 | 32.0 | 2 | 146.091 | 0.987 |
| nf4 | 32.0 | 8 | 150.8 | 1.0188 |
| nf4 | 32.0 | 24 | 163.316 | 1.1034 |
| nf4 | 32.0 | 60 | 194.48 | 1.3139 |
| nf4 | 64.0 | 1 | 77.614 | 1.0 |
| nf4 | 64.0 | 2 | 132.117 | 1.7022 |
| nf4 | 64.0 | 4 | 132.795 | 1.711 |
| nf4 | 64.0 | 8 | 134.112 | 1.7279 |
| nf4 | 64.0 | 16 | 136.984 | 1.7649 |
| nf4 | 64.0 | 24 | 139.973 | 1.8034 |
| nf4 | 64.0 | 30 | 141.983 | 1.8293 |
| nf4 | 64.0 | 32 | 142.632 | 1.8377 |
| nf4 | 64.0 | 40 | 145.273 | 1.8717 |
| nf4 | 64.0 | 50 | 148.596 | 1.9145 |
| nf4 | 64.0 | 60 | 151.887 | 1.9569 |
| nf4 | 128.0 | 1 | 67.403 | 1.0 |
| nf4 | 128.0 | 2 | 129.719 | 1.9245 |
| nf4 | 128.0 | 8 | 130.81 | 1.9407 |
| nf4 | 128.0 | 24 | 133.682 | 1.9833 |
| nf4 | 128.0 | 60 | 140.039 | 2.0776 |
| nf4 | 256.0 | 1 | 66.728 | 1.0 |
| nf4 | 256.0 | 2 | 129.139 | 1.9353 |
| nf4 | 256.0 | 8 | 129.874 | 1.9463 |
| nf4 | 256.0 | 24 | 131.749 | 1.9744 |
| nf4 | 256.0 | 60 | 136.128 | 2.0401 |
| nvfp4 | 64.0 | 1 | 191.656 | 1.0 |
| nvfp4 | 64.0 | 2 | 243.125 | 1.2686 |
| nvfp4 | 64.0 | 4 | 244.722 | 1.2769 |
| nvfp4 | 64.0 | 8 | 247.92 | 1.2936 |
| nvfp4 | 64.0 | 16 | 254.043 | 1.3255 |
| nvfp4 | 64.0 | 24 | 261.06 | 1.3621 |
| nvfp4 | 64.0 | 30 | 266.227 | 1.3891 |
| nvfp4 | 64.0 | 40 | 274.411 | 1.4318 |
| nvfp4 | 64.0 | 50 | 282.463 | 1.4738 |
| nvfp4 | 64.0 | 60 | 291.808 | 1.5226 |
| w4a16 | 64.0 | 1 | 83.392 | 1.0 |
| w4a16 | 64.0 | 2 | 130.738 | 1.5678 |
| w4a16 | 64.0 | 4 | 131.503 | 1.5769 |
| w4a16 | 64.0 | 8 | 133.004 | 1.5949 |
| w4a16 | 64.0 | 16 | 135.923 | 1.6299 |
| w4a16 | 64.0 | 24 | 138.738 | 1.6637 |
| w4a16 | 64.0 | 30 | 140.847 | 1.689 |
| w4a16 | 64.0 | 40 | 144.357 | 1.7311 |
| w4a16 | 64.0 | 50 | 147.868 | 1.7732 |
| w4a16 | 64.0 | 60 | 151.863 | 1.8211 |

## September 29 (snapshot 67a0e907) vs now
| precision | bandwidth | N | sept29_ms | now_ms | now_over_sept |
|---|---|---|---|---|---|
| bf16 | 64.0 | 1 | 260.986 | 261.695 | 1.0027 |
| bf16 | 64.0 | 60 | 283.797 | 283.287 | 0.9982 |
| nf4 | 64.0 | 1 | 77.429 | 77.614 | 1.0024 |
| nf4 | 64.0 | 24 | 142.663 | 139.973 | 0.9811 |
| nf4 | 64.0 | 60 | 154.387 | 151.887 | 0.9838 |
| nf4 | 256.0 | 60 | 136.579 | 136.128 | 0.9967 |

## Flags
- `oracle`: quantized-target acceptance is oracle replay against a sequential NF4 target (live packed-tree verification diverged 6/6).
- `borrowed_*`: the input at that precision was not compiled/measured; the named substitute was used.
- `interp(a,b)`: target latency linearly interpolated between compiled sizes a and b.
