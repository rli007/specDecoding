# Figure 2 / Figure 1 on Sphinx, calibrated Voyager
All latencies are Voyager cost-model estimates (ms). Seeded random weights, one layer extrapolated x32 unless noted, 1024-token prefix, 2048-slot cache, no KIVI.
Compiler commit(s): db08440dba23e82e7c692e43519a01bf71794a9d

## Headline: the N=1 -> N=2 step
- BF16: N=1 519.51 ms, N=2 518.75 ms, ratio 0.999
- NF4/INT6 (Sphinx): N=1 148.02 ms, N=2 148.61 ms, ratio 1.004
- INT8 (W8A8 analog): N=1 273.64 ms, N=2 273.88 ms, ratio 1.001
- NVFP4: N=1 374.72 ms, N=2 376.48 ms, ratio 1.005

GEMM dispatch (units the cost model priced each GEMM on):
- target_bf16_n1_r256: {'mma': 1, 'vector': 18}
- target_int8_n1_r256: {'mma': 1, 'vector': 22}
- target_nf4_n1_r256: {'mma': 1, 'vector': 16}
- target_nvfp4_n1_r256: {'mma': 1, 'vector': 21}

## Panel (b): verification / decoding ratio, 32 GB/s
| precision | N | target_ms | ratio |
|---|---|---|---|
| bf16 | 1 | 519.512 | 1.0 |
| bf16 | 16 | 508.113 | 0.9781 |
| bf16 | 32 | 525.063 | 1.0107 |
| bf16 | 64 | 567.857 | 1.0931 |
| bf16 | 96 | 615.631 | 1.185 |
| nf4 | 1 | 148.015 | 1.0 |
| nf4 | 16 | 156.968 | 1.0605 |
| nf4 | 32 | 169.721 | 1.1466 |
| nf4 | 64 | 197.948 | 1.3373 |
| nf4 | 96 | 267.173 | 1.805 |
| int8 | 1 | 273.644 | 1.0 |
| int8 | 16 | 277.206 | 1.013 |
| int8 | 32 | 290.308 | 1.0609 |
| int8 | 64 | 321.867 | 1.1762 |
| int8 | 96 | 355.809 | 1.3003 |
| nvfp4 | 1 | 374.717 | 1.0 |
| nvfp4 | 16 | 401.239 | 1.0708 |
| nvfp4 | 32 | 429.657 | 1.1466 |
| nvfp4 | 64 | 487.703 | 1.3015 |
| nvfp4 | 96 | 575.835 | 1.5367 |

## Panel (a)+(c): acceptance joined to cost
Round composition: EAGLE-3 = target(N) + depth * frontier(width) + carry(carry_width) + controller_ms (carry width 4, controller 0.0 ms); chain SD = target(k + 1) + k * draft1b(1).

| precision | method | N | depth | width | tokens_per_round | acceptance_precision | target_ms | draft_ms | carry_ms | round_ms | verify_ratio | tok_s | seq_tok_s | speedup | speedup_vs_bf16_seq | break_even_tokens | flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bf16 | eagle3 | 16 | 5 | 10 | 4.369 | bf16 | 508.113 | 123.378 | 27.678 | 659.168 | 0.9781 | 6.628 | 1.925 | 3.4434 | 3.4434 | 1.269 |  |
| bf16 | eagle3 | 32 | 5 | 10 | 4.8258 | bf16 | 525.063 | 123.378 | 27.678 | 676.119 | 1.0107 | 7.138 | 1.925 | 3.708 | 3.708 | 1.301 |  |
| bf16 | eagle3 | 64 | 5 | 10 | 5.1454 | bf16 | 567.857 | 123.378 | 27.678 | 718.912 | 1.0931 | 7.157 | 1.925 | 3.7183 | 3.7183 | 1.384 |  |
| bf16 | eagle3 | 96 | 5 | 10 | 5.2819 | bf16 | 615.631 | 123.378 | 27.678 | 766.686 | 1.185 | 6.889 | 1.925 | 3.5791 | 3.5791 | 1.476 |  |
| nf4 | eagle3 | 16 | 5 | 10 | 4.1138 | nf4_oracle | 156.968 | 36.045 | 7.828 | 200.842 | 1.0605 | 20.483 | 6.756 | 3.0318 | 10.6411 | 1.357 | oracle |
| nf4 | eagle3 | 32 | 5 | 10 | 4.4907 | nf4_oracle | 169.721 | 36.045 | 7.828 | 213.595 | 1.1466 | 21.024 | 6.756 | 3.1119 | 10.9224 | 1.443 | oracle |
| nf4 | eagle3 | 64 | 5 | 10 | 4.804 | nf4_oracle | 197.948 | 36.045 | 7.828 | 241.822 | 1.3373 | 19.866 | 6.756 | 2.9405 | 10.3206 | 1.634 | oracle |
| nf4 | eagle3 | 96 | 5 | 10 | 4.9948 | nf4_oracle | 267.173 | 36.045 | 7.828 | 311.046 | 1.805 | 16.058 | 6.756 | 2.3768 | 8.3424 | 2.101 | oracle |
| int8 | eagle3 | 16 | 5 | 10 | 4.386 | int8_oracle | 277.206 | 65.891 | 14.627 | 357.724 | 1.013 | 12.261 | 3.654 | 3.3551 | 6.3697 | 1.307 | oracle |
| int8 | eagle3 | 32 | 5 | 10 | 4.8771 | int8_oracle | 290.308 | 65.891 | 14.627 | 370.826 | 1.0609 | 13.152 | 3.654 | 3.599 | 6.8326 | 1.355 | oracle |
| int8 | eagle3 | 64 | 5 | 10 | 5.1664 | int8_oracle | 321.867 | 65.891 | 14.627 | 402.385 | 1.1762 | 12.839 | 3.654 | 3.5134 | 6.6703 | 1.47 | oracle |
| int8 | eagle3 | 96 | 5 | 10 | 5.2706 | int8_oracle | 355.809 | 65.891 | 14.627 | 436.327 | 1.3003 | 12.079 | 3.654 | 3.3055 | 6.2754 | 1.595 | oracle |
| nvfp4 | eagle3 | 16 | 5 | 10 | 3.9633 | nvfp4_oracle | 401.239 | 36.045 | 7.828 | 445.112 | 1.0708 | 8.904 | 2.669 | 3.3365 | 4.6258 | 1.188 | borrowed_nf4_drafter;borrowed_nf4_drafter;oracle |
| nvfp4 | eagle3 | 32 | 5 | 10 | 4.3636 | nvfp4_oracle | 429.657 | 36.045 | 7.828 | 473.53 | 1.1466 | 9.215 | 2.669 | 3.453 | 4.7873 | 1.264 | borrowed_nf4_drafter;borrowed_nf4_drafter;oracle |
| nvfp4 | eagle3 | 64 | 5 | 10 | 4.6957 | nvfp4_oracle | 487.703 | 36.045 | 7.828 | 531.576 | 1.3015 | 8.834 | 2.669 | 3.3101 | 4.5891 | 1.419 | borrowed_nf4_drafter;borrowed_nf4_drafter;oracle |
| nvfp4 | eagle3 | 96 | 5 | 10 | 4.8696 | nvfp4_oracle | 575.835 | 36.045 | 7.828 | 619.709 | 1.5367 | 7.858 | 2.669 | 2.9445 | 4.0823 | 1.654 | borrowed_nf4_drafter;borrowed_nf4_drafter;oracle |

## Figure 1: quantization alone vs quantization + SD (vs BF16 sequential)
| precision | method | N | quant_only_speedup | sd_relative_speedup | total_speedup_vs_bf16_seq | naive_product_if_multiplicative | flags |
|---|---|---|---|---|---|---|---|
| bf16 | eagle3 | 64 | 1.0 | 3.7183 | 3.7183 | 3.7183 |  |
| nf4 | eagle3 | 64 | 3.5098 | 2.9405 | 10.3207 | 13.0507 | oracle |
| int8 | eagle3 | 64 | 1.8985 | 3.5134 | 6.6702 | 7.0592 | oracle |
| nvfp4 | eagle3 | 64 | 1.3864 | 3.3101 | 4.5892 | 5.1551 | borrowed_nf4_drafter;borrowed_nf4_drafter;oracle |

## Bandwidth sweep: ratio vs N per DRAM GB/s
| precision | bandwidth | N | target_ms | ratio |
|---|---|---|---|---|
| bf16 | 32.0 | 1 | 519.512 | 1.0 |
| bf16 | 32.0 | 16 | 508.113 | 0.9781 |
| bf16 | 32.0 | 32 | 525.063 | 1.0107 |
| bf16 | 32.0 | 64 | 567.857 | 1.0931 |
| bf16 | 32.0 | 96 | 615.631 | 1.185 |
| int8 | 32.0 | 1 | 273.644 | 1.0 |
| int8 | 32.0 | 16 | 277.206 | 1.013 |
| int8 | 32.0 | 32 | 290.308 | 1.0609 |
| int8 | 32.0 | 64 | 321.867 | 1.1762 |
| int8 | 32.0 | 96 | 355.809 | 1.3003 |
| nf4 | 32.0 | 1 | 148.015 | 1.0 |
| nf4 | 32.0 | 16 | 156.968 | 1.0605 |
| nf4 | 32.0 | 32 | 169.721 | 1.1466 |
| nf4 | 32.0 | 64 | 197.948 | 1.3373 |
| nf4 | 32.0 | 96 | 267.173 | 1.805 |
| nvfp4 | 32.0 | 1 | 374.717 | 1.0 |
| nvfp4 | 32.0 | 16 | 401.239 | 1.0708 |
| nvfp4 | 32.0 | 32 | 429.657 | 1.1466 |
| nvfp4 | 32.0 | 64 | 487.703 | 1.3015 |
| nvfp4 | 32.0 | 96 | 575.835 | 1.5367 |

## Flags
- `oracle`: quantized-target acceptance is oracle replay against a sequential NF4 target (live packed-tree verification diverged 6/6).
- `borrowed_*`: the input at that precision was not compiled/measured; the named substitute was used.
- `interp(a,b)`: target latency linearly interpolated between compiled sizes a and b.
