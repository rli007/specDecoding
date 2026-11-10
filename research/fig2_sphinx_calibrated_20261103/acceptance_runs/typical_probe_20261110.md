# Typical acceptance on EAGLE-3, live BF16 (2026-11-10)

Llama-3.1-8B-Instruct + official EAGLE-3 drafter, BF16, live packed-tree
verification on a Modal A100-80GB (workspace `ryan10035869`), the 16
checkpoint questions, 256-token cap, 64 nodes, top-K 10, depth 5 / 7 / 8
(`configs_typical.json`).  Two stages, same code path:

* `typ16_greedy_live`: greedy matching (164 s, $0.13)
* `typ16_typical_t07`: `--typical 0.7,0.09,0.3`, Medusa's typical acceptance
  with its default temperature, threshold and alpha (264 s, $0.22)

The rule (`tools/eagle3_search.py`, `evaluate_typical`): accept a drafted
token when the target at temperature 0.7 gives it more than
`min(0.09, 0.3 * exp(-entropy))`; keep the longest accepted prefix, most
likely row on ties; the token after the path stays the target's argmax.
Every round also records what greedy would have accepted on the same tree
logits and whether that greedy stop was contested, so the run measures the
share of contested misses the rule waives.  `typical_probe.py` prints the
tables; raw outputs in `run_logs/eagle3_search_20261103/typ16_*` (gitignored;
also on the `specdecoding-results` volume under `eagle3_search_20260907/`).

## Result

| depth | greedy tok/round | typical tok/round | gain | contested misses | waived (x) | extra tokens per waive | non-argmax tokens | rounds at cap, greedy -> typical |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 5.187 | 6.057 | +16.8% | 175 of 529 rounds | 84.6% | 2.35 | 6.6% | 44% -> 67% |
| 7 | 5.569 | 6.891 | +23.7% | 221 of 488 | 77.4% | 2.78 | 7.3% | 23% -> 46% |
| 8 | 5.616 | 7.054 | +25.6% | 233 of 459 | 72.5% | 2.63 | 7.0% | 13% -> 33% |

Throughput versus greedy depth 5 (round = target(64) + depth x frontier(10)
+ carry(4), compiled Sphinx costs; NF4 costs shown, BF16 within 0.3 points):

| depth | greedy | typical |
|---:|---:|---:|
| 5 | - | +16.8% |
| 7 | +0.6% | **+24.5%** |
| 8 | -1.7% | +23.5% |

By category at depth 5 (greedy -> typical tokens/round): coding 6.17 -> 6.32
(+2%), math +7%, writing +12%, stem +14%, humanities +16%, extraction +20%,
reasoning +28%, roleplay 3.91 -> 5.28 (+35%).

The waive rate is far above the 0.25-0.5 assumed in `depth_probe_20261110.md`
and each waive is worth 2.4-2.8 tokens, so the gain is 17-26% in tokens per
round, and typical acceptance is what makes depth pay: greedy depth 7 is
+0.6% throughput, typical depth 7 is +24.5%.

## Caveats

* **Lossy and unjudged.** 6.6-7.3% of emitted tokens are not the target's
  top choice and the text leaves the greedy answer after about 13 tokens on
  average.  No quality score exists for these outputs.  The only judged
  typical-acceptance evidence in the project is Medusa on Vicuna-7B
  (gpt-4 MT-Bench, August): baseline 6.96, typical t=0.7 7.25-7.81,
  overlapping intervals.
* **BF16 only.** The quantized targets were not run; applying this gain to
  the NF4 lines is an extrapolation, and quantized live tree verification is
  not lossless to begin with.
* **Greedy live BF16 is not bit-identical to sequential decoding.** Only
  5/16 (depth 5), 7/16 (depth 7) and 9/16 (depth 8) answers match the
  sequential baseline token for token; six questions leave it at the same
  position at every depth (BF16 near-ties resolved differently by the packed
  tree forward).  Tokens per round agree with the oracle replay within 1%
  (5.187 vs 5.145 at depth 5), which is why the campaign's BF16 row is still
  a fair acceptance number, but "live" BF16 is lossless only up to those
  near-ties.
* Answers differ in length between the two runs (3,169 vs 3,204 tokens at
  depth 5), so the two tokens-per-round figures are over different text.
