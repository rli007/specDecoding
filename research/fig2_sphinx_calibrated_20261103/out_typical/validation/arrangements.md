# Tree arrangements under typical acceptance (5 typical shapes, 4 greedy controls, 32 questions)

Rule: {"temperature": 0.7, "threshold": 0.09, "alpha": 0.3}

## Tokens per round (typical), top shapes

| shape | tokens/round | 95% CI | vs N64_D5_K10 (paired) | non-argmax tokens | from branch switches | rounds at cap | tree reaches full depth |
|---|---:|---|---|---:|---:|---:|---:|
| N96_D9_K10 | 7.468 | 7.14-7.81 | 1.247 [1.20, 1.29] | 8.1% | 68% | 24% | 58% |
| N64_D9_K10_spine | 7.127 | 6.79-7.47 | 1.190 [1.15, 1.24] | 7.7% | 67% | 14% | 100% |
| N64_D7_K10 | 6.791 | 6.55-7.06 | 1.134 [1.11, 1.16] | 7.6% | 66% | 44% | 82% |
| N32_D7_K4 | 6.311 | 6.00-6.64 | 1.054 [1.01, 1.10] | 7.4% | 55% | 37% | 70% |
| N64_D5_K10 | 5.989 | 5.84-6.14 | reference | 6.1% | 61% | 66% | 98% |

## Throughput on BF16 64x64 (drafter cost: own array; same-line sequential decode 261.7 ms = 3.82 tok/s)

| shape | rule | tokens/round | round ms | tok/s | x BF16 sequential | x same-line sequential | vs best typical (paired 95%) | tied with best |
|---|---|---:|---:|---:|---:|---:|---|---|
| N64_D7_K10 | typical | 6.791 | 388.0 | 17.50 | 4.58x | 4.58x | best | yes |
| N64_D9_K10_spine | typical | 7.127 | 413.2 | 17.25 | 4.51x | 4.51x | 0.986 [0.95, 1.02] | yes |
| N32_D7_K4 | typical | 6.311 | 370.7 | 17.02 | 4.46x | 4.46x | 0.973 [0.94, 1.00] | yes |
| N96_D9_K10 | typical | 7.468 | 450.8 | 16.57 | 4.34x | 4.34x | 0.947 [0.92, 0.98] | no |
| N64_D5_K10 | typical | 5.989 | 362.8 | 16.51 | 4.32x | 4.32x | 0.943 [0.92, 0.97] | no |
| N64_D7_K10 | greedy | 5.632 | 388.0 | 14.51 | 3.80x | 3.80x | - | - |
| N64_D5_K10 | greedy | 5.190 | 362.8 | 14.31 | 3.74x | 3.74x | - | - |
| N32_D5_K10 | greedy | 4.941 | 346.5 | 14.26 | 3.73x | 3.73x | - | - |
| N32_D7_K4 | greedy | 5.194 | 370.7 | 14.01 | 3.67x | 3.67x | - | - |

Best typical N64_D7_K10 17.50 tok/s vs best greedy control N64_D7_K10 14.51 tok/s: 1.206x.  Plateau (typical shapes not separable from the best): 3 of 5: N64_D7_K10, N64_D9_K10_spine, N32_D7_K4

## Throughput on INT8 64x64 (drafter cost: own array; same-line sequential decode 140.4 ms = 7.12 tok/s)

| shape | rule | tokens/round | round ms | tok/s | x BF16 sequential | x same-line sequential | vs best typical (paired 95%) | tied with best |
|---|---|---:|---:|---:|---:|---:|---|---|
| N64_D7_K10 | typical | 6.791 | 222.9 | 30.46 | 7.97x | 4.28x | best | yes |
| N32_D7_K4 | typical | 6.311 | 208.3 | 30.29 | 7.93x | 4.25x | 0.994 [0.97, 1.02] | yes |
| N64_D9_K10_spine | typical | 7.127 | 236.7 | 30.12 | 7.88x | 4.23x | 0.989 [0.96, 1.03] | yes |
| N64_D5_K10 | typical | 5.989 | 209.2 | 28.63 | 7.49x | 4.02x | 0.940 [0.92, 0.96] | no |
| N32_D5_K10 | greedy | 4.941 | 194.6 | 25.39 | 6.64x | 3.56x | - | - |
| N64_D7_K10 | greedy | 5.632 | 222.9 | 25.26 | 6.61x | 3.55x | - | - |
| N96_D9_K10 | typical | 7.468 | 296.7 | 25.17 | 6.59x | 3.53x | 0.826 [0.80, 0.85] | no |
| N32_D7_K4 | greedy | 5.194 | 208.3 | 24.93 | 6.52x | 3.50x | - | - |
| N64_D5_K10 | greedy | 5.190 | 209.2 | 24.81 | 6.49x | 3.48x | - | - |

Best typical N64_D7_K10 30.46 tok/s vs best greedy control N32_D5_K10 25.39 tok/s: 1.200x.  Plateau (typical shapes not separable from the best): 3 of 5: N64_D7_K10, N32_D7_K4, N64_D9_K10_spine

## Throughput on NF4 64x64 (drafter cost: own array; same-line sequential decode 77.6 ms = 12.88 tok/s)

| shape | rule | tokens/round | round ms | tok/s | x BF16 sequential | x same-line sequential | vs best typical (paired 95%) | tied with best |
|---|---|---:|---:|---:|---:|---:|---|---|
| N64_D7_K10 | typical | 6.791 | 205.0 | 33.12 | 8.67x | 2.57x | best | yes |
| N64_D9_K10_spine | typical | 7.127 | 218.0 | 32.70 | 8.56x | 2.54x | 0.987 [0.95, 1.02] | yes |
| N32_D7_K4 | typical | 6.311 | 193.5 | 32.61 | 8.53x | 2.53x | 0.985 [0.96, 1.01] | yes |
| N64_D5_K10 | typical | 5.989 | 192.1 | 31.18 | 8.16x | 2.42x | 0.941 [0.92, 0.96] | no |
| N64_D7_K10 | greedy | 5.632 | 205.0 | 27.47 | 7.19x | 2.13x | - | - |
| N32_D5_K10 | greedy | 4.941 | 181.2 | 27.26 | 7.13x | 2.12x | - | - |
| N64_D5_K10 | greedy | 5.190 | 192.1 | 27.02 | 7.07x | 2.10x | - | - |
| N32_D7_K4 | greedy | 5.194 | 193.5 | 26.84 | 7.02x | 2.08x | - | - |
| N96_D9_K10 | typical | 7.468 | 289.5 | 25.80 | 6.75x | 2.00x | 0.779 [0.75, 0.80] | no |

Best typical N64_D7_K10 33.12 tok/s vs best greedy control N64_D7_K10 27.47 tok/s: 1.206x.  Plateau (typical shapes not separable from the best): 3 of 5: N64_D7_K10, N64_D9_K10_spine, N32_D7_K4

## Throughput on INT8 64x128 (drafter cost: borrowed from 64x64; same-line sequential decode 140.6 ms = 7.11 tok/s)

| shape | rule | tokens/round | round ms | tok/s | x BF16 sequential | x same-line sequential | vs best typical (paired 95%) | tied with best |
|---|---|---:|---:|---:|---:|---:|---|---|
| N32_D7_K4 | typical | 6.311 | 204.4 | 30.88 | 8.08x | 4.34x | best | yes |
| N64_D7_K10 | typical | 6.791 | 220.3 | 30.82 | 8.07x | 4.33x | 0.998 [0.97, 1.03] | yes |
| N64_D9_K10_spine | typical | 7.127 | 234.1 | 30.45 | 7.97x | 4.28x | 0.986 [0.95, 1.03] | yes |
| N96_D9_K10 | typical | 7.468 | 250.7 | 29.79 | 7.80x | 4.19x | 0.965 [0.93, 1.00] | no |
| N64_D5_K10 | typical | 5.989 | 206.6 | 28.99 | 7.59x | 4.08x | 0.939 [0.90, 0.98] | no |
| N32_D5_K10 | greedy | 4.941 | 190.6 | 25.92 | 6.78x | 3.64x | - | - |
| N64_D7_K10 | greedy | 5.632 | 220.3 | 25.56 | 6.69x | 3.59x | - | - |
| N32_D7_K4 | greedy | 5.194 | 204.4 | 25.41 | 6.65x | 3.57x | - | - |
| N64_D5_K10 | greedy | 5.190 | 206.6 | 25.13 | 6.58x | 3.53x | - | - |

Best typical N32_D7_K4 30.88 tok/s vs best greedy control N32_D5_K10 25.92 tok/s: 1.191x.  Plateau (typical shapes not separable from the best): 3 of 5: N32_D7_K4, N64_D7_K10, N64_D9_K10_spine

## Throughput on NF4 64x128 (drafter cost: own array; same-line sequential decode 76.5 ms = 13.07 tok/s)

| shape | rule | tokens/round | round ms | tok/s | x BF16 sequential | x same-line sequential | vs best typical (paired 95%) | tied with best |
|---|---|---:|---:|---:|---:|---:|---|---|
| N32_D7_K4 | typical | 6.311 | 116.0 | 54.41 | 14.24x | 4.16x | best | yes |
| N64_D7_K10 | typical | 6.791 | 131.3 | 51.70 | 13.53x | 3.96x | 0.950 [0.92, 0.98] | no |
| N64_D9_K10_spine | typical | 7.127 | 138.7 | 51.37 | 13.44x | 3.93x | 0.944 [0.91, 0.98] | no |
| N64_D5_K10 | typical | 5.989 | 124.0 | 48.31 | 12.64x | 3.70x | 0.888 [0.85, 0.93] | no |
| N32_D5_K10 | greedy | 4.941 | 109.4 | 45.18 | 11.82x | 3.46x | - | - |
| N32_D7_K4 | greedy | 5.194 | 116.0 | 44.78 | 11.72x | 3.43x | - | - |
| N96_D9_K10 | typical | 7.468 | 172.1 | 43.40 | 11.36x | 3.32x | 0.798 [0.77, 0.83] | no |
| N64_D7_K10 | greedy | 5.632 | 131.3 | 42.88 | 11.22x | 3.28x | - | - |
| N64_D5_K10 | greedy | 5.190 | 124.0 | 41.87 | 10.96x | 3.20x | - | - |

Best typical N32_D7_K4 54.41 tok/s vs best greedy control N32_D5_K10 45.18 tok/s: 1.204x.  Plateau (typical shapes not separable from the best): 1 of 5: N32_D7_K4

## Throughput on NF4 64x256 (drafter cost: own array; same-line sequential decode 83.0 ms = 12.05 tok/s)

| shape | rule | tokens/round | round ms | tok/s | x BF16 sequential | x same-line sequential | vs best typical (paired 95%) | tied with best |
|---|---|---:|---:|---:|---:|---:|---|---|
| N32_D7_K4 | typical | 6.311 | 122.5 | 51.53 | 13.49x | 4.27x | best | yes |
| N64_D7_K10 | typical | 6.791 | 138.7 | 48.95 | 12.81x | 4.06x | 0.950 [0.92, 0.98] | no |
| N64_D9_K10_spine | typical | 7.127 | 146.4 | 48.68 | 12.74x | 4.04x | 0.945 [0.91, 0.98] | no |
| N96_D9_K10 | typical | 7.468 | 161.7 | 46.19 | 12.09x | 3.83x | 0.896 [0.86, 0.93] | no |
| N64_D5_K10 | typical | 5.989 | 131.0 | 45.70 | 11.96x | 3.79x | 0.887 [0.85, 0.92] | no |
| N32_D5_K10 | greedy | 4.941 | 115.6 | 42.75 | 11.19x | 3.55x | - | - |
| N32_D7_K4 | greedy | 5.194 | 122.5 | 42.41 | 11.10x | 3.52x | - | - |
| N64_D7_K10 | greedy | 5.632 | 138.7 | 40.60 | 10.62x | 3.37x | - | - |
| N64_D5_K10 | greedy | 5.190 | 131.0 | 39.61 | 10.36x | 3.29x | - | - |

Best typical N32_D7_K4 51.53 tok/s vs best greedy control N32_D5_K10 42.75 tok/s: 1.205x.  Plateau (typical shapes not separable from the best): 1 of 5: N32_D7_K4

## Typical vs greedy at the same shape (paired)

| shape | greedy | typical | ratio | 95% CI |
|---|---:|---:|---:|---|
| N32_D7_K4 | 5.194 | 6.311 | 1.215 | [1.17, 1.26] |
| N64_D5_K10 | 5.190 | 5.989 | 1.154 | [1.12, 1.19] |
| N64_D7_K10 | 5.632 | 6.791 | 1.206 | [1.16, 1.25] |
