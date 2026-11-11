# Tree arrangements under typical acceptance (47 typical shapes, 6 greedy controls, 48 questions)

Rule: {"temperature": 0.7, "threshold": 0.09, "alpha": 0.3}

## Tokens per round (typical), top shapes

| shape | tokens/round | 95% CI | vs N64_D5_K10 (paired) | non-argmax tokens | from branch switches | rounds at cap | tree reaches full depth |
|---|---:|---|---|---:|---:|---:|---:|
| N96_D9_K10 | 7.685 | 7.31-8.04 | 1.276 [1.23, 1.32] | 8.4% | 70% | 26% | 58% |
| N128_D9_K10 | 7.633 | 7.20-8.06 | 1.267 [1.22, 1.31] | 8.4% | 74% | 26% | 65% |
| N64_D9_K10_spine | 7.271 | 6.94-7.63 | 1.207 [1.17, 1.24] | 8.5% | 65% | 17% | 100% |
| N64_D11_K10 | 7.262 | 6.89-7.64 | 1.206 [1.16, 1.25] | 8.1% | 68% | 17% | 14% |
| N64_D11_K6 | 7.257 | 6.92-7.60 | 1.205 [1.17, 1.24] | 8.6% | 63% | 16% | 15% |
| N64_D11_K4_spine | 7.241 | 6.89-7.61 | 1.202 [1.17, 1.24] | 9.0% | 60% | 5% | 100% |
| N64_D11_K4 | 7.233 | 6.87-7.59 | 1.201 [1.16, 1.24] | 8.8% | 57% | 11% | 21% |
| N64_D9_K4 | 7.203 | 6.87-7.54 | 1.196 [1.16, 1.23] | 9.0% | 58% | 22% | 61% |
| N64_D9_K10 | 7.178 | 6.81-7.54 | 1.192 [1.15, 1.23] | 8.2% | 70% | 24% | 43% |
| N64_D9_K6 | 7.162 | 6.84-7.50 | 1.189 [1.15, 1.22] | 8.5% | 63% | 23% | 48% |
| N96_D7_K10 | 7.104 | 6.78-7.38 | 1.179 [1.15, 1.21] | 7.6% | 66% | 50% | 89% |
| N64_D11_K3 | 7.011 | 6.65-7.40 | 1.164 [1.13, 1.21] | 9.1% | 56% | 7% | 32% |

## Throughput on BF16 64x64 (drafter cost: own array; same-line sequential decode 261.7 ms = 3.82 tok/s)

| shape | rule | tokens/round | round ms | tok/s | x BF16 sequential | x same-line sequential | vs best typical (paired 95%) | tied with best |
|---|---|---:|---:|---:|---:|---:|---|---|
| N64_D7_K10 | typical | 6.888 | 388.0 | 17.75 | 4.65x | 4.65x | best | yes |
| N64_D7_K6 | typical | 6.872 | 387.3 | 17.74 | 4.64x | 4.64x | 0.999 [0.98, 1.02] | yes |
| N64_D7_K4 | typical | 6.830 | 387.0 | 17.65 | 4.62x | 4.62x | 0.994 [0.97, 1.03] | yes |
| N64_D9_K10_spine | typical | 7.271 | 413.2 | 17.60 | 4.60x | 4.60x | 0.991 [0.96, 1.02] | yes |
| N64_D9_K4 | typical | 7.203 | 411.9 | 17.49 | 4.58x | 4.58x | 0.985 [0.96, 1.02] | yes |
| N64_D9_K10 | typical | 7.178 | 413.2 | 17.37 | 4.55x | 4.55x | 0.979 [0.95, 1.01] | yes |
| N64_D9_K6 | typical | 7.162 | 412.3 | 17.37 | 4.55x | 4.55x | 0.978 [0.95, 1.01] | yes |
| N32_D7_K4 | typical | 6.367 | 370.7 | 17.18 | 4.50x | 4.50x | 0.968 [0.94, 0.99] | no |
| N32_D7_K10 | typical | 6.341 | 371.7 | 17.06 | 4.46x | 4.46x | 0.961 [0.94, 0.98] | no |
| N96_D9_K10 | typical | 7.685 | 450.8 | 17.05 | 4.46x | 4.46x | 0.960 [0.93, 0.99] | no |
| N32_D9_K6 | typical | 6.690 | 396.0 | 16.89 | 4.42x | 4.42x | 0.951 [0.93, 0.98] | no |
| N32_D7_K6 | typical | 6.265 | 371.0 | 16.89 | 4.42x | 4.42x | 0.951 [0.92, 0.98] | no |

Best typical N64_D7_K10 17.75 tok/s vs best greedy control N64_D7_K10 14.97 tok/s: 1.186x.  Plateau (typical shapes not separable from the best): 7 of 47: N64_D7_K10, N64_D7_K6, N64_D7_K4, N64_D9_K10_spine, N64_D9_K4, N64_D9_K10, N64_D9_K6

## Throughput on INT8 64x64 (drafter cost: own array; same-line sequential decode 140.4 ms = 7.12 tok/s)

| shape | rule | tokens/round | round ms | tok/s | x BF16 sequential | x same-line sequential | vs best typical (paired 95%) | tied with best |
|---|---|---:|---:|---:|---:|---:|---|---|
| N64_D7_K10 | typical | 6.888 | 222.9 | 30.90 | 8.09x | 4.34x | best | yes |
| N64_D7_K6 | typical | 6.872 | 222.9 | 30.83 | 8.07x | 4.33x | 0.998 [0.98, 1.02] | yes |
| N64_D9_K10_spine | typical | 7.271 | 236.7 | 30.72 | 8.04x | 4.31x | 0.994 [0.97, 1.03] | yes |
| N64_D7_K4 | typical | 6.830 | 222.9 | 30.64 | 8.02x | 4.30x | 0.992 [0.96, 1.02] | yes |
| N32_D7_K4 | typical | 6.367 | 208.3 | 30.56 | 8.00x | 4.29x | 0.989 [0.96, 1.02] | yes |
| N64_D9_K4 | typical | 7.203 | 236.7 | 30.44 | 7.97x | 4.27x | 0.985 [0.96, 1.01] | yes |
| N32_D7_K10 | typical | 6.341 | 208.3 | 30.43 | 7.96x | 4.27x | 0.985 [0.96, 1.01] | yes |
| N64_D9_K10 | typical | 7.178 | 236.7 | 30.33 | 7.94x | 4.26x | 0.982 [0.95, 1.01] | yes |
| N64_D9_K6 | typical | 7.162 | 236.7 | 30.26 | 7.92x | 4.25x | 0.979 [0.95, 1.01] | yes |
| N32_D9_K6 | typical | 6.690 | 222.1 | 30.12 | 7.88x | 4.23x | 0.975 [0.95, 1.00] | yes |
| N32_D7_K6 | typical | 6.265 | 208.3 | 30.07 | 7.87x | 4.22x | 0.973 [0.94, 1.00] | yes |
| N32_D9_K6_spine | typical | 6.653 | 222.1 | 29.95 | 7.84x | 4.21x | 0.969 [0.95, 0.99] | no |

Best typical N64_D7_K10 30.90 tok/s vs best greedy control N64_D7_K10 26.05 tok/s: 1.186x.  Plateau (typical shapes not separable from the best): 11 of 47: N64_D7_K10, N64_D7_K6, N64_D9_K10_spine, N64_D7_K4, N32_D7_K4, N64_D9_K4, N32_D7_K10, N64_D9_K10, N64_D9_K6, N32_D9_K6, N32_D7_K6

## Throughput on NF4 64x64 (drafter cost: own array; same-line sequential decode 77.6 ms = 12.88 tok/s)

| shape | rule | tokens/round | round ms | tok/s | x BF16 sequential | x same-line sequential | vs best typical (paired 95%) | tied with best |
|---|---|---:|---:|---:|---:|---:|---|---|
| N64_D7_K10 | typical | 6.888 | 205.0 | 33.60 | 8.79x | 2.61x | best | yes |
| N64_D7_K6 | typical | 6.872 | 204.6 | 33.59 | 8.79x | 2.61x | 1.000 [0.98, 1.02] | yes |
| N64_D7_K4 | typical | 6.830 | 204.4 | 33.42 | 8.75x | 2.59x | 0.995 [0.97, 1.03] | yes |
| N64_D9_K10_spine | typical | 7.271 | 218.0 | 33.36 | 8.73x | 2.59x | 0.993 [0.96, 1.02] | yes |
| N64_D9_K4 | typical | 7.203 | 217.2 | 33.17 | 8.68x | 2.57x | 0.987 [0.96, 1.02] | yes |
| N64_D9_K6 | typical | 7.162 | 217.4 | 32.94 | 8.62x | 2.56x | 0.981 [0.95, 1.01] | yes |
| N64_D9_K10 | typical | 7.178 | 218.0 | 32.93 | 8.62x | 2.56x | 0.980 [0.95, 1.01] | yes |
| N32_D7_K4 | typical | 6.367 | 193.5 | 32.90 | 8.61x | 2.55x | 0.979 [0.95, 1.00] | yes |
| N32_D7_K10 | typical | 6.341 | 194.2 | 32.65 | 8.55x | 2.53x | 0.972 [0.95, 1.00] | no |
| N32_D9_K6 | typical | 6.690 | 206.6 | 32.38 | 8.47x | 2.51x | 0.964 [0.94, 0.99] | no |
| N32_D7_K6 | typical | 6.265 | 193.7 | 32.34 | 8.46x | 2.51x | 0.963 [0.93, 0.99] | no |
| N32_D9_K6_spine | typical | 6.653 | 206.6 | 32.21 | 8.43x | 2.50x | 0.959 [0.94, 0.98] | no |

Best typical N64_D7_K10 33.60 tok/s vs best greedy control N64_D7_K10 28.33 tok/s: 1.186x.  Plateau (typical shapes not separable from the best): 8 of 47: N64_D7_K10, N64_D7_K6, N64_D7_K4, N64_D9_K10_spine, N64_D9_K4, N64_D9_K6, N64_D9_K10, N32_D7_K4

## Throughput on INT8 64x128 (drafter cost: borrowed from 64x64; same-line sequential decode 140.6 ms = 7.11 tok/s)

| shape | rule | tokens/round | round ms | tok/s | x BF16 sequential | x same-line sequential | vs best typical (paired 95%) | tied with best |
|---|---|---:|---:|---:|---:|---:|---|---|
| N64_D7_K10 | typical | 6.888 | 220.3 | 31.26 | 8.18x | 4.40x | best | yes |
| N64_D7_K6 | typical | 6.872 | 220.3 | 31.19 | 8.16x | 4.39x | 0.998 [0.98, 1.02] | yes |
| N32_D7_K4 | typical | 6.367 | 204.4 | 31.16 | 8.15x | 4.38x | 0.997 [0.97, 1.02] | yes |
| N64_D9_K10_spine | typical | 7.271 | 234.1 | 31.06 | 8.13x | 4.37x | 0.994 [0.97, 1.02] | yes |
| N32_D7_K10 | typical | 6.341 | 204.4 | 31.03 | 8.12x | 4.36x | 0.992 [0.97, 1.02] | yes |
| N64_D7_K4 | typical | 6.830 | 220.3 | 31.00 | 8.11x | 4.36x | 0.992 [0.97, 1.02] | yes |
| N64_D9_K4 | typical | 7.203 | 234.1 | 30.78 | 8.05x | 4.33x | 0.984 [0.96, 1.01] | yes |
| N32_D9_K6 | typical | 6.690 | 218.1 | 30.67 | 8.03x | 4.31x | 0.981 [0.96, 1.01] | yes |
| N64_D9_K10 | typical | 7.178 | 234.1 | 30.67 | 8.03x | 4.31x | 0.981 [0.95, 1.01] | yes |
| N32_D7_K6 | typical | 6.265 | 204.4 | 30.65 | 8.02x | 4.31x | 0.981 [0.95, 1.01] | yes |
| N96_D9_K10 | typical | 7.685 | 250.7 | 30.65 | 8.02x | 4.31x | 0.981 [0.95, 1.01] | yes |
| N64_D9_K6 | typical | 7.162 | 234.1 | 30.60 | 8.01x | 4.30x | 0.979 [0.95, 1.01] | yes |

Best typical N64_D7_K10 31.26 tok/s vs best greedy control N64_D7_K10 26.36 tok/s: 1.186x.  Plateau (typical shapes not separable from the best): 13 of 47: N64_D7_K10, N64_D7_K6, N32_D7_K4, N64_D9_K10_spine, N32_D7_K10, N64_D7_K4, N64_D9_K4, N32_D9_K6, N64_D9_K10, N32_D7_K6, N96_D9_K10, N64_D9_K6, N32_D7_K3

## Throughput on NF4 64x128 (drafter cost: own array; same-line sequential decode 76.5 ms = 13.07 tok/s)

| shape | rule | tokens/round | round ms | tok/s | x BF16 sequential | x same-line sequential | vs best typical (paired 95%) | tied with best |
|---|---|---:|---:|---:|---:|---:|---|---|
| N32_D7_K4 | typical | 6.367 | 116.0 | 54.89 | 14.37x | 4.20x | best | yes |
| N32_D7_K10 | typical | 6.341 | 116.8 | 54.31 | 14.21x | 4.16x | 0.989 [0.97, 1.01] | yes |
| N32_D9_K6 | typical | 6.690 | 124.1 | 53.88 | 14.10x | 4.12x | 0.982 [0.96, 1.01] | yes |
| N32_D7_K3 | typical | 6.233 | 116.0 | 53.73 | 14.06x | 4.11x | 0.979 [0.95, 1.01] | yes |
| N32_D7_K6 | typical | 6.265 | 116.8 | 53.66 | 14.04x | 4.11x | 0.978 [0.96, 1.00] | yes |
| N32_D9_K6_spine | typical | 6.653 | 124.1 | 53.59 | 14.02x | 4.10x | 0.976 [0.95, 1.00] | yes |
| N32_D9_K10 | typical | 6.588 | 124.1 | 53.07 | 13.89x | 4.06x | 0.967 [0.95, 0.99] | no |
| N32_D5_K10 | typical | 5.779 | 109.4 | 52.84 | 13.83x | 4.04x | 0.963 [0.94, 0.99] | no |
| N16_D7_K4 | typical | 5.786 | 109.5 | 52.84 | 13.83x | 4.04x | 0.963 [0.93, 1.00] | no |
| N32_D9_K4 | typical | 6.488 | 123.2 | 52.68 | 13.79x | 4.03x | 0.960 [0.94, 0.98] | no |
| N32_D9_K3 | typical | 6.463 | 123.2 | 52.47 | 13.73x | 4.01x | 0.956 [0.93, 0.99] | no |
| N64_D7_K10 | typical | 6.888 | 131.3 | 52.44 | 13.72x | 4.01x | 0.955 [0.93, 0.98] | no |

Best typical N32_D7_K4 54.89 tok/s vs best greedy control N32_D5_K10 45.79 tok/s: 1.199x.  Plateau (typical shapes not separable from the best): 6 of 47: N32_D7_K4, N32_D7_K10, N32_D9_K6, N32_D7_K3, N32_D7_K6, N32_D9_K6_spine

## Throughput on NF4 64x256 (drafter cost: own array; same-line sequential decode 83.0 ms = 12.05 tok/s)

| shape | rule | tokens/round | round ms | tok/s | x BF16 sequential | x same-line sequential | vs best typical (paired 95%) | tied with best |
|---|---|---:|---:|---:|---:|---:|---|---|
| N32_D7_K4 | typical | 6.367 | 122.5 | 51.99 | 13.61x | 4.31x | best | yes |
| N32_D7_K10 | typical | 6.341 | 123.3 | 51.44 | 13.46x | 4.27x | 0.989 [0.97, 1.01] | yes |
| N32_D9_K6 | typical | 6.690 | 130.9 | 51.09 | 13.37x | 4.24x | 0.983 [0.96, 1.01] | yes |
| N32_D7_K3 | typical | 6.233 | 122.5 | 50.89 | 13.32x | 4.22x | 0.979 [0.95, 1.01] | yes |
| N32_D7_K6 | typical | 6.265 | 123.3 | 50.83 | 13.30x | 4.22x | 0.978 [0.95, 1.00] | yes |
| N32_D9_K6_spine | typical | 6.653 | 130.9 | 50.81 | 13.30x | 4.21x | 0.977 [0.95, 1.00] | yes |
| N32_D9_K10 | typical | 6.588 | 130.9 | 50.31 | 13.17x | 4.17x | 0.968 [0.95, 0.99] | no |
| N16_D7_K4 | typical | 5.786 | 115.6 | 50.06 | 13.10x | 4.15x | 0.963 [0.93, 1.00] | no |
| N32_D5_K10 | typical | 5.779 | 115.6 | 50.00 | 13.08x | 4.15x | 0.962 [0.93, 0.99] | no |
| N32_D9_K4 | typical | 6.488 | 129.9 | 49.94 | 13.07x | 4.14x | 0.961 [0.94, 0.98] | no |
| N32_D9_K3 | typical | 6.463 | 129.9 | 49.75 | 13.02x | 4.13x | 0.957 [0.93, 0.99] | no |
| N64_D9_K10_spine | typical | 7.271 | 146.4 | 49.66 | 13.00x | 4.12x | 0.955 [0.93, 0.98] | no |

Best typical N32_D7_K4 51.99 tok/s vs best greedy control N32_D5_K10 43.33 tok/s: 1.200x.  Plateau (typical shapes not separable from the best): 6 of 47: N32_D7_K4, N32_D7_K10, N32_D9_K6, N32_D7_K3, N32_D7_K6, N32_D9_K6_spine

## Typical vs greedy at the same shape (paired)

| shape | greedy | typical | ratio | 95% CI |
|---|---:|---:|---:|---|
| N16_D5_K4 | 4.527 | 5.361 | 1.184 | [1.14, 1.23] |
| N32_D5_K10 | 5.008 | 5.779 | 1.154 | [1.12, 1.19] |
| N32_D7_K6 | 5.275 | 6.265 | 1.188 | [1.16, 1.22] |
| N64_D5_K10 | 5.268 | 6.024 | 1.143 | [1.11, 1.18] |
| N64_D7_K10 | 5.807 | 6.888 | 1.186 | [1.15, 1.22] |
| N64_D9_K10 | 5.929 | 7.178 | 1.211 | [1.17, 1.25] |
