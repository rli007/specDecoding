# Depth and round-ending probe at N=64 (2026-11-10)

BF16 basis, the 16 checkpoint questions (256-token cap, 3,185 tokens), top-K 10,
64 nodes, CPU tree replay (`tools/eagle3_tree_replay.py --free-run`) of the
saved A100 features; `probe_round_endings.py` reads the dumps.  The depth-5
replay reproduces the recorded A100 run exactly (619 rounds, 5.145
tokens/round).  Raw dumps: `run_logs/eagle3_tree_replay/ckpt16_bf16_N64_D*_K10/`
(gitignored).

## Depth sweep (64 nodes, top-K 10)

| depth | rounds | tokens/round | vs depth 5 | rounds ending at the cap | tok/s vs depth 5, BF16 costs | NF4 costs |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 619 | 5.145 | - | 41.8% | - | - |
| 6 | 596 | 5.344 | +3.9% | 31.2% | +0.4% | +0.5% |
| 7 | 572 | 5.568 | +8.2% | 23.8% | +1.2% | +1.4% |
| 8 | 563 | 5.657 | +10.0% | 14.0% | -0.4% | -0.1% |
| 10 | 558 | 5.708 | +10.9% | 5.7% | -5.5% | -5.1% |

Throughput columns price a round as target(64) + depth x frontier(10) +
carry(4) with the compiled costs (BF16 285.66 / 12.602 / 14.114 ms; NF4
153.48 / 6.474 / 6.224 ms) and apply the BF16 token gain to both; one
frontier pass is 3.4-3.5% of the depth-5 round.  Depth adds tokens here
(the September screens, which thinned top-K to 4-6 as they deepened, did
not see that) but each level costs about what it earns: the best case is
depth 7 at +1.2% to +1.4%.

## Why a round ends (depth 5, 619 rounds)

| share | ending |
|---:|---|
| 41.8% | cap: accepted the deepest level the tree has |
| 19.2% | wrong: target's next token not in the drafter's top-10 at that node |
| 18.7% | wrong: next token was in the drafter's top-10 but not among the 64 nodes |
| 8.7% | ran out: accepted node was never expanded (not in the beam's top-10) |
| 7.3% | ran out: next token was drafted but not among the 64 nodes |
| 1.8% | ran out: children not among the 64 nodes, next token not in top-10 either |
| 2.4% | end of answer |

Hit rate per level, given the tree had a child there: 96.9, 90.7, 91.7, 88.8,
87.4, 91.5%.  At depth 8 the added levels hit 90.6% (L7), 82.1% (L8), 69.6%
(L9) and are attempted in only 34%, 27% and 18% of rounds, with 5.8, 4.6 and
3.4 of the 64 nodes.

A relaxed (typical) acceptance test can only act on the "wrong" endings,
37.9% of rounds (235): the tree offered a child and the target chose another
token.  In those the drafter gave its best wrong child a median probability
of 0.39 (39% above 0.5, 9% above 0.9).  Whether the target gives that child
enough probability to pass is not recoverable from the saved features.
