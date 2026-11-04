# Figure 2 / Figure 1 on Sphinx, calibrated Voyager
All latencies are Voyager cost-model estimates (ms). Seeded random weights, one layer extrapolated x32 unless noted, 1024-token prefix, 2048-slot cache, no KIVI.
Compiler commit(s): db08440dba23e82e7c692e43519a01bf71794a9d

## Headline: the N=1 -> N=2 step
- BF16: N=1 261.70 ms, N=2 261.66 ms, ratio 1.000
- NF4/INT6 (Sphinx): N=1 77.61 ms, N=2 81.57 ms, ratio 1.051
- INT8 (W8A8 analog): N=1 140.40 ms, N=2 140.78 ms, ratio 1.003
- W4A16 analog: N=1 83.39 ms, N=2 86.89 ms, ratio 1.042
- NVFP4: N=1 191.66 ms, N=2 195.81 ms, ratio 1.022

GEMM dispatch (units the cost model priced each GEMM on):
- target_bf16_n1_r256: {'mma': 1, 'vector': 18}
- target_int8_n1_r256: {'mma': 1, 'vector': 22}
- target_nf4_n1_r256: {'mma': 1, 'vector': 15}
- target_nvfp4_n1_r256: {'mma': 1, 'vector': 21}
- target_w4a16_n1_r256: {'mma': 1, 'vector': 11}

## Panel (b): verification / decoding ratio, 64 GB/s
| precision | N | target_ms | ratio |
|---|---|---|---|
| bf16 | 1 | 261.695 | 1.0 |
| bf16 | 16 | 261.107 | 0.9978 |
| bf16 | 32 | 269.388 | 1.0294 |
| bf16 | 64 | 285.662 | 1.0916 |
| bf16 | 96 | 323.262 | 1.2353 |
| bf16 | 128 | 360.063 | 1.3759 |
| bf16 | 160 | 409.895 | 1.5663 |
| nf4 | 1 | 77.614 | 1.0 |
| nf4 | 16 | 136.984 | 1.7649 |
| nf4 | 32 | 142.632 | 1.8377 |
| nf4 | 64 | 153.48 | 1.9775 |
| nf4 | 96 | 225.03 | 2.8993 |
| nf4 | 128 | 297.552 | 3.8337 |
| nf4 | 160 | 380.294 | 4.8998 |
| int8 | 1 | 140.404 | 1.0 |
| int8 | 16 | 146.054 | 1.0402 |
| int8 | 32 | 152.588 | 1.0868 |
| int8 | 64 | 167.15 | 1.1905 |
| int8 | 96 | 227.162 | 1.6179 |
| int8 | 128 | 308.292 | 2.1957 |
| int8 | 160 | 383.286 | 2.7299 |
| w4a16 | 1 | 83.392 | 1.0 |
| w4a16 | 16 | 135.923 | 1.6299 |
| w4a16 | 32 | 141.571 | 1.6977 |
| w4a16 | 64 | 153.836 | 1.8447 |
| w4a16 | 96 | 232.691 | 2.7903 |
| w4a16 | 128 | 308.878 | 3.7039 |
| w4a16 | 160 | 383.674 | 4.6008 |
| nvfp4 | 1 | 191.656 | 1.0 |
| nvfp4 | 16 | 254.043 | 1.3255 |
| nvfp4 | 32 | 267.935 | 1.398 |
| nvfp4 | 64 | 295.904 | 1.5439 |
| nvfp4 | 96 | 384.878 | 2.0082 |
| nvfp4 | 128 | 472.865 | 2.4673 |
| nvfp4 | 160 | 571.207 | 2.9804 |

## Panel (a)+(c): acceptance joined to cost
Round composition: EAGLE-3 = target(N) + depth * frontier(width) + carry(carry_width) + controller_ms (carry width 4, controller 0.0 ms); chain SD = target(k + 1) + k * draft1b(1).

| precision | method | N | depth | width | tokens_per_round | acceptance_precision | target_ms | draft_ms | carry_ms | round_ms | verify_ratio | tok_s | seq_tok_s | speedup | speedup_vs_bf16_seq | break_even_tokens | flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bf16 | eagle3 | 128 | 5 | 10 | 5.335 | bf16 | 360.063 | 63.012 | 14.114 | 437.189 | 1.3759 | 12.203 | 3.821 | 3.1935 | 3.1935 | 1.671 |  |
| bf16 | eagle3 | 160 | 5 | 10 | 5.362 | bf16 | 409.895 | 63.012 | 14.114 | 487.021 | 1.5663 | 11.01 | 3.821 | 2.8812 | 2.8812 | 1.861 |  |
| bf16 | eagle3 | 16 | 5 | 10 | 4.369 | bf16 | 261.107 | 63.012 | 14.114 | 338.232 | 0.9978 | 12.917 | 3.821 | 3.3804 | 3.3804 | 1.292 |  |
| bf16 | eagle3 | 32 | 5 | 10 | 4.8258 | bf16 | 269.388 | 63.012 | 14.114 | 346.514 | 1.0294 | 13.927 | 3.821 | 3.6446 | 3.6446 | 1.324 |  |
| bf16 | eagle3 | 64 | 5 | 10 | 5.1454 | bf16 | 285.662 | 63.012 | 14.114 | 362.788 | 1.0916 | 14.183 | 3.821 | 3.7116 | 3.7116 | 1.386 |  |
| bf16 | eagle3 | 96 | 5 | 10 | 5.2819 | bf16 | 323.262 | 63.012 | 14.114 | 400.387 | 1.2353 | 13.192 | 3.821 | 3.4523 | 3.4523 | 1.53 |  |
| nf4 | eagle3 | 128 | 5 | 10 | 5.0737 | nf4_oracle | 297.552 | 32.371 | 6.224 | 336.147 | 3.8337 | 15.094 | 12.884 | 1.1715 | 3.9499 | 4.331 | oracle |
| nf4 | eagle3 | 160 | 5 | 10 | 5.0915 | nf4_oracle | 380.294 | 32.371 | 6.224 | 418.888 | 4.8998 | 12.155 | 12.884 | 0.9434 | 3.1808 | 5.397 | oracle |
| nf4 | eagle3 | 16 | 5 | 10 | 4.1138 | nf4_oracle | 136.984 | 32.371 | 6.224 | 175.579 | 1.7649 | 23.43 | 12.884 | 1.8185 | 6.1315 | 2.262 | oracle |
| nf4 | eagle3 | 32 | 5 | 10 | 4.4907 | nf4_oracle | 142.632 | 32.371 | 6.224 | 181.226 | 1.8377 | 24.779 | 12.884 | 1.9232 | 6.4847 | 2.335 | oracle |
| nf4 | eagle3 | 64 | 5 | 10 | 4.804 | nf4_oracle | 153.48 | 32.371 | 6.224 | 192.075 | 1.9775 | 25.011 | 12.884 | 1.9412 | 6.5453 | 2.475 | oracle |
| nf4 | eagle3 | 96 | 5 | 10 | 4.9948 | nf4_oracle | 225.03 | 32.371 | 6.224 | 263.624 | 2.8993 | 18.947 | 12.884 | 1.4705 | 4.9583 | 3.397 | oracle |
| int8 | eagle3 | 128 | 5 | 10 | 5.3153 | int8_oracle | 308.292 | 32.371 | 6.224 | 346.887 | 2.1957 | 15.323 | 7.122 | 2.1514 | 4.0099 | 2.471 | borrowed_nf4_drafter;borrowed_nf4_drafter;oracle |
| int8 | eagle3 | 160 | 5 | 10 | 5.3607 | int8_oracle | 383.286 | 32.371 | 6.224 | 421.881 | 2.7299 | 12.707 | 7.122 | 1.7841 | 3.3253 | 3.005 | borrowed_nf4_drafter;borrowed_nf4_drafter;oracle |
| int8 | eagle3 | 16 | 5 | 10 | 4.386 | int8_oracle | 146.054 | 32.371 | 6.224 | 184.648 | 1.0402 | 23.753 | 7.122 | 3.3351 | 6.2161 | 1.315 | borrowed_nf4_drafter;borrowed_nf4_drafter;oracle |
| int8 | eagle3 | 32 | 5 | 10 | 4.8771 | int8_oracle | 152.588 | 32.371 | 6.224 | 191.182 | 1.0868 | 25.51 | 7.122 | 3.5817 | 6.6759 | 1.362 | borrowed_nf4_drafter;borrowed_nf4_drafter;oracle |
| int8 | eagle3 | 64 | 5 | 10 | 5.1664 | int8_oracle | 167.15 | 32.371 | 6.224 | 205.744 | 1.1905 | 25.111 | 7.122 | 3.5257 | 6.5714 | 1.465 | borrowed_nf4_drafter;borrowed_nf4_drafter;oracle |
| int8 | eagle3 | 96 | 5 | 10 | 5.2706 | int8_oracle | 227.162 | 32.371 | 6.224 | 265.757 | 1.6179 | 19.832 | 7.122 | 2.7846 | 5.1901 | 1.893 | borrowed_nf4_drafter;borrowed_nf4_drafter;oracle |
| w4a16 | eagle3 | 128 | 5 | 10 | 5.0737 | nf4_oracle | 308.878 | 32.371 | 6.224 | 347.473 | 3.7039 | 14.602 | 11.992 | 1.2177 | 3.8212 | 4.167 | borrowed_nf4_drafter;borrowed_nf4_drafter;borrowed_nf4_acceptance;oracle |
| w4a16 | eagle3 | 160 | 5 | 10 | 5.0915 | nf4_oracle | 383.674 | 32.371 | 6.224 | 422.269 | 4.6008 | 12.057 | 11.992 | 1.0055 | 3.1554 | 5.064 | borrowed_nf4_drafter;borrowed_nf4_drafter;borrowed_nf4_acceptance;oracle |
| w4a16 | eagle3 | 16 | 5 | 10 | 4.1138 | nf4_oracle | 135.923 | 32.371 | 6.224 | 174.517 | 1.6299 | 23.572 | 11.992 | 1.9658 | 6.1688 | 2.093 | borrowed_nf4_drafter;borrowed_nf4_drafter;borrowed_nf4_acceptance;oracle |
| w4a16 | eagle3 | 32 | 5 | 10 | 4.4907 | nf4_oracle | 141.571 | 32.371 | 6.224 | 180.166 | 1.6977 | 24.925 | 11.992 | 2.0786 | 6.5228 | 2.16 | borrowed_nf4_drafter;borrowed_nf4_drafter;borrowed_nf4_acceptance;oracle |
| w4a16 | eagle3 | 64 | 5 | 10 | 4.804 | nf4_oracle | 153.836 | 32.371 | 6.224 | 192.43 | 1.8447 | 24.965 | 11.992 | 2.0819 | 6.5332 | 2.308 | borrowed_nf4_drafter;borrowed_nf4_drafter;borrowed_nf4_acceptance;oracle |
| w4a16 | eagle3 | 96 | 5 | 10 | 4.9948 | nf4_oracle | 232.691 | 32.371 | 6.224 | 271.285 | 2.7903 | 18.412 | 11.992 | 1.5354 | 4.8182 | 3.253 | borrowed_nf4_drafter;borrowed_nf4_drafter;borrowed_nf4_acceptance;oracle |
| nvfp4 | eagle3 | 128 | 5 | 10 | 4.9251 | nvfp4_oracle | 472.865 | 32.371 | 6.224 | 511.459 | 2.4673 | 9.63 | 5.218 | 1.8455 | 2.52 | 2.669 | borrowed_nf4_drafter;borrowed_nf4_drafter;oracle |
| nvfp4 | eagle3 | 160 | 5 | 10 | 4.9737 | nvfp4_oracle | 571.207 | 32.371 | 6.224 | 609.801 | 2.9804 | 8.156 | 5.218 | 1.5632 | 2.1345 | 3.182 | borrowed_nf4_drafter;borrowed_nf4_drafter;oracle |
| nvfp4 | eagle3 | 16 | 5 | 10 | 3.9633 | nvfp4_oracle | 254.043 | 32.371 | 6.224 | 292.637 | 1.3255 | 13.543 | 5.218 | 2.5957 | 3.5442 | 1.527 | borrowed_nf4_drafter;borrowed_nf4_drafter;oracle |
| nvfp4 | eagle3 | 32 | 5 | 10 | 4.3636 | nvfp4_oracle | 267.935 | 32.371 | 6.224 | 306.529 | 1.398 | 14.236 | 5.218 | 2.7283 | 3.7254 | 1.599 | borrowed_nf4_drafter;borrowed_nf4_drafter;oracle |
| nvfp4 | eagle3 | 64 | 5 | 10 | 4.6957 | nvfp4_oracle | 295.904 | 32.371 | 6.224 | 334.499 | 1.5439 | 14.038 | 5.218 | 2.6905 | 3.6737 | 1.745 | borrowed_nf4_drafter;borrowed_nf4_drafter;oracle |
| nvfp4 | eagle3 | 96 | 5 | 10 | 4.8696 | nvfp4_oracle | 384.878 | 32.371 | 6.224 | 423.472 | 2.0082 | 11.499 | 5.218 | 2.2039 | 3.0093 | 2.21 | borrowed_nf4_drafter;borrowed_nf4_drafter;oracle |

## Figure 1: quantization alone vs quantization + SD (vs BF16 sequential)
| precision | method | N | quant_only_speedup | sd_relative_speedup | total_speedup_vs_bf16_seq | naive_product_if_multiplicative | flags |
|---|---|---|---|---|---|---|---|
| bf16 | eagle3 | 64 | 1.0 | 3.7116 | 3.7116 | 3.7116 |  |
| bf16 | eagle3 | 160 | 1.0 | 2.8812 | 2.8812 | 2.8812 |  |
| nf4 | eagle3 | 64 | 3.3717 | 1.9412 | 6.5452 | 12.5145 | oracle |
| nf4 | eagle3 | 160 | 3.3717 | 0.9434 | 3.1809 | 9.7146 | oracle |
| int8 | eagle3 | 64 | 1.8639 | 3.5257 | 6.5714 | 6.9179 | borrowed_nf4_drafter;borrowed_nf4_drafter;oracle |
| int8 | eagle3 | 160 | 1.8639 | 1.7841 | 3.3253 | 5.3702 | borrowed_nf4_drafter;borrowed_nf4_drafter;oracle |
| w4a16 | eagle3 | 64 | 3.1381 | 2.0819 | 6.5333 | 11.6475 | borrowed_nf4_drafter;borrowed_nf4_drafter;borrowed_nf4_acceptance;oracle |
| w4a16 | eagle3 | 160 | 3.1381 | 1.0055 | 3.1554 | 9.0416 | borrowed_nf4_drafter;borrowed_nf4_drafter;borrowed_nf4_acceptance;oracle |
| nvfp4 | eagle3 | 64 | 1.3654 | 2.6905 | 3.6737 | 5.068 | borrowed_nf4_drafter;borrowed_nf4_drafter;oracle |
| nvfp4 | eagle3 | 160 | 1.3654 | 1.5632 | 2.1345 | 3.9341 | borrowed_nf4_drafter;borrowed_nf4_drafter;oracle |

## Bandwidth sweep: ratio vs N per DRAM GB/s
| precision | bandwidth | N | target_ms | ratio |
|---|---|---|---|---|
| bf16 | 64.0 | 1 | 261.695 | 1.0 |
| bf16 | 64.0 | 16 | 261.107 | 0.9978 |
| bf16 | 64.0 | 32 | 269.388 | 1.0294 |
| bf16 | 64.0 | 64 | 285.662 | 1.0916 |
| bf16 | 64.0 | 96 | 323.262 | 1.2353 |
| bf16 | 64.0 | 128 | 360.063 | 1.3759 |
| bf16 | 64.0 | 160 | 409.895 | 1.5663 |
| int8 | 64.0 | 1 | 140.404 | 1.0 |
| int8 | 64.0 | 16 | 146.054 | 1.0402 |
| int8 | 64.0 | 32 | 152.588 | 1.0868 |
| int8 | 64.0 | 64 | 167.15 | 1.1905 |
| int8 | 64.0 | 96 | 227.162 | 1.6179 |
| int8 | 64.0 | 128 | 308.292 | 2.1957 |
| int8 | 64.0 | 160 | 383.286 | 2.7299 |
| nf4 | 64.0 | 1 | 77.614 | 1.0 |
| nf4 | 64.0 | 16 | 136.984 | 1.7649 |
| nf4 | 64.0 | 32 | 142.632 | 1.8377 |
| nf4 | 64.0 | 64 | 153.48 | 1.9775 |
| nf4 | 64.0 | 96 | 225.03 | 2.8993 |
| nf4 | 64.0 | 128 | 297.552 | 3.8337 |
| nf4 | 64.0 | 160 | 380.294 | 4.8998 |
| nvfp4 | 64.0 | 1 | 191.656 | 1.0 |
| nvfp4 | 64.0 | 16 | 254.043 | 1.3255 |
| nvfp4 | 64.0 | 32 | 267.935 | 1.398 |
| nvfp4 | 64.0 | 64 | 295.904 | 1.5439 |
| nvfp4 | 64.0 | 96 | 384.878 | 2.0082 |
| nvfp4 | 64.0 | 128 | 472.865 | 2.4673 |
| nvfp4 | 64.0 | 160 | 571.207 | 2.9804 |
| w4a16 | 64.0 | 1 | 83.392 | 1.0 |
| w4a16 | 64.0 | 16 | 135.923 | 1.6299 |
| w4a16 | 64.0 | 32 | 141.571 | 1.6977 |
| w4a16 | 64.0 | 64 | 153.836 | 1.8447 |
| w4a16 | 64.0 | 96 | 232.691 | 2.7903 |
| w4a16 | 64.0 | 128 | 308.878 | 3.7039 |
| w4a16 | 64.0 | 160 | 383.674 | 4.6008 |

## September 29 (snapshot 67a0e907) vs now
| precision | bandwidth | N | sept29_ms | now_ms | now_over_sept |
|---|---|---|---|---|---|
| bf16 | 64.0 | 1 | 260.986 | 261.695 | 1.0027 |
| nf4 | 64.0 | 1 | 77.429 | 77.614 | 1.0024 |

## Flags
- `oracle`: quantized-target acceptance is oracle replay against a sequential NF4 target (live packed-tree verification diverged 6/6).
- `borrowed_*`: the input at that precision was not compiled/measured; the named substitute was used.
- `interp(a,b)`: target latency linearly interpolated between compiled sizes a and b.
