# Tree arrangements under typical acceptance (2 typical shapes, 2 greedy controls, 16 questions)

Rule: {"temperature": 0.7, "threshold": 0.09, "alpha": 0.3}

## Tokens per round (typical), top shapes

| shape | tokens/round | 95% CI | vs N64_D5_K10 (paired) | non-argmax tokens | from branch switches | rounds at cap | tree reaches full depth |
|---|---:|---|---|---:|---:|---:|---:|
| N64_D7_K10 | 6.295 | 5.88-6.75 | reference | 9.7% | 64% | 35% | 65% |
| N32_D7_K4 | 5.655 | 5.28-6.05 | 0.898 [0.85, 0.95] | 9.1% | 44% | 27% | 51% |

## Throughput on BF16 64x64 (drafter cost: own array; same-line sequential decode 261.7 ms = 3.82 tok/s)

| shape | rule | tokens/round | round ms | tok/s | x BF16 sequential | x same-line sequential | vs best typical (paired 95%) | tied with best |
|---|---|---:|---:|---:|---:|---:|---|---|
| N64_D7_K10 | typical | 6.295 | 388.0 | 16.22 | 4.25x | 4.25x | best | yes |
| N32_D7_K4 | typical | 5.655 | 370.7 | 15.26 | 3.99x | 3.99x | 0.940 [0.89, 1.00] | no |
| N64_D7_K10 | greedy | 4.828 | 388.0 | 12.44 | 3.26x | 3.26x | - | - |
| N32_D7_K4 | greedy | 4.460 | 370.7 | 12.03 | 3.15x | 3.15x | - | - |

Best typical N64_D7_K10 16.22 tok/s vs best greedy control N64_D7_K10 12.44 tok/s: 1.304x.  Plateau (typical shapes not separable from the best): 1 of 2: N64_D7_K10

## Throughput on INT8 64x64 (drafter cost: own array; same-line sequential decode 140.4 ms = 7.12 tok/s)

| shape | rule | tokens/round | round ms | tok/s | x BF16 sequential | x same-line sequential | vs best typical (paired 95%) | tied with best |
|---|---|---:|---:|---:|---:|---:|---|---|
| N64_D7_K10 | typical | 6.295 | 222.9 | 28.24 | 7.39x | 3.97x | best | yes |
| N32_D7_K4 | typical | 5.655 | 208.3 | 27.14 | 7.10x | 3.81x | 0.961 [0.91, 1.02] | yes |
| N64_D7_K10 | greedy | 4.828 | 222.9 | 21.66 | 5.67x | 3.04x | - | - |
| N32_D7_K4 | greedy | 4.460 | 208.3 | 21.41 | 5.60x | 3.01x | - | - |

Best typical N64_D7_K10 28.24 tok/s vs best greedy control N64_D7_K10 21.66 tok/s: 1.304x.  Plateau (typical shapes not separable from the best): 2 of 2: N64_D7_K10, N32_D7_K4

## Throughput on NF4 64x64 (drafter cost: own array; same-line sequential decode 77.6 ms = 12.88 tok/s)

| shape | rule | tokens/round | round ms | tok/s | x BF16 sequential | x same-line sequential | vs best typical (paired 95%) | tied with best |
|---|---|---:|---:|---:|---:|---:|---|---|
| N64_D7_K10 | typical | 6.295 | 205.0 | 30.70 | 8.04x | 2.38x | best | yes |
| N32_D7_K4 | typical | 5.655 | 193.5 | 29.22 | 7.65x | 2.27x | 0.952 [0.90, 1.01] | yes |
| N64_D7_K10 | greedy | 4.828 | 205.0 | 23.55 | 6.16x | 1.83x | - | - |
| N32_D7_K4 | greedy | 4.460 | 193.5 | 23.04 | 6.03x | 1.79x | - | - |

Best typical N64_D7_K10 30.70 tok/s vs best greedy control N64_D7_K10 23.55 tok/s: 1.304x.  Plateau (typical shapes not separable from the best): 2 of 2: N64_D7_K10, N32_D7_K4

## Throughput on INT8 64x128 (drafter cost: borrowed from 64x64; same-line sequential decode 140.6 ms = 7.11 tok/s)

| shape | rule | tokens/round | round ms | tok/s | x BF16 sequential | x same-line sequential | vs best typical (paired 95%) | tied with best |
|---|---|---:|---:|---:|---:|---:|---|---|
| N64_D7_K10 | typical | 6.295 | 220.3 | 28.57 | 7.48x | 4.02x | best | yes |
| N32_D7_K4 | typical | 5.655 | 204.4 | 27.67 | 7.24x | 3.89x | 0.968 [0.92, 1.03] | yes |
| N64_D7_K10 | greedy | 4.828 | 220.3 | 21.91 | 5.73x | 3.08x | - | - |
| N32_D7_K4 | greedy | 4.460 | 204.4 | 21.82 | 5.71x | 3.07x | - | - |

Best typical N64_D7_K10 28.57 tok/s vs best greedy control N64_D7_K10 21.91 tok/s: 1.304x.  Plateau (typical shapes not separable from the best): 2 of 2: N64_D7_K10, N32_D7_K4

## Throughput on NF4 64x128 (drafter cost: own array; same-line sequential decode 76.5 ms = 13.07 tok/s)

| shape | rule | tokens/round | round ms | tok/s | x BF16 sequential | x same-line sequential | vs best typical (paired 95%) | tied with best |
|---|---|---:|---:|---:|---:|---:|---|---|
| N32_D7_K4 | typical | 5.655 | 116.0 | 48.75 | 12.76x | 3.73x | best | yes |
| N64_D7_K10 | typical | 6.295 | 131.3 | 47.93 | 12.54x | 3.67x | 0.983 [0.93, 1.04] | yes |
| N32_D7_K4 | greedy | 4.460 | 116.0 | 38.45 | 10.06x | 2.94x | - | - |
| N64_D7_K10 | greedy | 4.828 | 131.3 | 36.75 | 9.62x | 2.81x | - | - |

Best typical N32_D7_K4 48.75 tok/s vs best greedy control N32_D7_K4 38.45 tok/s: 1.268x.  Plateau (typical shapes not separable from the best): 2 of 2: N32_D7_K4, N64_D7_K10

## Throughput on NF4 64x256 (drafter cost: own array; same-line sequential decode 83.0 ms = 12.05 tok/s)

| shape | rule | tokens/round | round ms | tok/s | x BF16 sequential | x same-line sequential | vs best typical (paired 95%) | tied with best |
|---|---|---:|---:|---:|---:|---:|---|---|
| N32_D7_K4 | typical | 5.655 | 122.5 | 46.18 | 12.08x | 3.83x | best | yes |
| N64_D7_K10 | typical | 6.295 | 138.7 | 45.38 | 11.88x | 3.76x | 0.983 [0.92, 1.04] | yes |
| N32_D7_K4 | greedy | 4.460 | 122.5 | 36.42 | 9.53x | 3.02x | - | - |
| N64_D7_K10 | greedy | 4.828 | 138.7 | 34.80 | 9.11x | 2.89x | - | - |

Best typical N32_D7_K4 46.18 tok/s vs best greedy control N32_D7_K4 36.42 tok/s: 1.268x.  Plateau (typical shapes not separable from the best): 2 of 2: N32_D7_K4, N64_D7_K10

## Typical vs greedy at the same shape (paired)

| shape | greedy | typical | ratio | 95% CI |
|---|---:|---:|---:|---|
| N32_D7_K4 | 4.460 | 5.655 | 1.268 | [1.16, 1.38] |
| N64_D7_K10 | 4.828 | 6.295 | 1.304 | [1.21, 1.40] |
