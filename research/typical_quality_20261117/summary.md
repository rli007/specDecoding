# Typical-acceptance text quality, MT-Bench turn 1, judge gpt-4o-2024-08-06

288 scored answers, 0 judge parse failures (excluded).

## Mean score per configuration

| configuration | questions | mean score | 95% CI |
|---|---:|---:|---|
| BF16 plain greedy | 64 | 6.62 | 6.00 to 7.22 |
| BF16 EAGLE-3 greedy, 64 rows d7 (control) | 48 | 6.50 | 5.75 to 7.25 |
| BF16 EAGLE-3 typical, 64 rows d7 | 64 | 6.45 | 5.81 to 7.08 |
| BF16 EAGLE-3 typical, 32 rows d7 | 64 | 6.73 | 6.09 to 7.34 |
| NF4/INT6 plain greedy | 16 | 6.81 | 5.62 to 7.94 |
| NF4/INT6 EAGLE-3 typical, 64 rows d7 | 16 | 6.56 | 5.38 to 7.62 |
| NF4/INT6 EAGLE-3 typical, 32 rows d7 | 16 | 6.50 | 5.38 to 7.56 |

## Paired difference on the same questions

| configuration | compared with | questions | identical text | mean difference | 95% CI | wins / ties / losses |
|---|---|---:|---:|---:|---|---|
| BF16 EAGLE-3 greedy, 64 rows d7 (control) | BF16 plain greedy | 48 | 14 | +0.04 | -0.46 to +0.54 | 9 / 32 / 7 |
| BF16 EAGLE-3 typical, 64 rows d7 | BF16 plain greedy | 64 | 1 | -0.17 | -0.69 to +0.36 | 13 / 34 / 17 |
| BF16 EAGLE-3 typical, 32 rows d7 | BF16 plain greedy | 64 | 2 | +0.11 | -0.36 to +0.58 | 17 / 34 / 13 |
| NF4/INT6 plain greedy | BF16 plain greedy | 16 | 0 | -0.31 | -0.94 to +0.19 | 2 / 11 / 3 |
| NF4/INT6 EAGLE-3 typical, 64 rows d7 | NF4/INT6 plain greedy | 16 | 1 | -0.25 | -0.75 to +0.19 | 3 / 8 / 5 |
| NF4/INT6 EAGLE-3 typical, 32 rows d7 | NF4/INT6 plain greedy | 16 | 0 | -0.31 | -1.44 to +0.56 | 3 / 9 / 4 |

## Mean score by category

| configuration | writing | roleplay | reasoning | math | coding | extraction | stem | humanities |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 plain greedy | 8.2 (8) | 7.0 (8) | 4.9 (8) | 6.8 (8) | 4.9 (8) | 9.1 (8) | 6.2 (8) | 5.9 (8) |
| BF16 EAGLE-3 greedy, 64 rows d7 (control) | 8.3 (6) | 7.5 (6) | 4.5 (6) | 6.0 (6) | 5.0 (6) | 9.3 (6) | 6.0 (6) | 5.3 (6) |
| BF16 EAGLE-3 typical, 64 rows d7 | 8.0 (8) | 7.0 (8) | 5.9 (8) | 6.8 (8) | 3.0 (8) | 9.5 (8) | 5.9 (8) | 5.6 (8) |
| BF16 EAGLE-3 typical, 32 rows d7 | 8.2 (8) | 7.4 (8) | 6.4 (8) | 6.2 (8) | 3.8 (8) | 9.4 (8) | 6.1 (8) | 6.4 (8) |
| NF4/INT6 plain greedy | 8.0 (2) | 7.5 (2) | 6.0 (2) | 8.0 (2) | 3.5 (2) | 7.5 (2) | 7.0 (2) | 7.0 (2) |
| NF4/INT6 EAGLE-3 typical, 64 rows d7 | 7.5 (2) | 7.5 (2) | 4.5 (2) | 8.5 (2) | 3.0 (2) | 8.0 (2) | 6.0 (2) | 7.5 (2) |
| NF4/INT6 EAGLE-3 typical, 32 rows d7 | 8.0 (2) | 7.0 (2) | 6.0 (2) | 6.0 (2) | 4.0 (2) | 6.5 (2) | 6.5 (2) | 8.0 (2) |
