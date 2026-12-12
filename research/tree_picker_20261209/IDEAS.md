# What to try next

Best first. "Could reach" is a guess unless it cites a number.

## Ready

| # | Idea | Why | Could reach | Cost |
|---|---|---|---|---|
| 1 | **A reader cheaper than the 1B** (card H35, moved up) | The gap to +20% is about 2.4 points on fresh prompts and 3.2 on the old 80. Each ms of helper time costs 0.52 points and the 1B's pass costs 34.2 ms | the bar, if the reader keeps the 1B's picks and its pass costs about 29 ms or less | about $5 (owner's yes) |
| 1b | **Ask the 1B only where it can help** (was 1c). Skip it when the prompt is long and the answer copies from it | Under the corrected scoring the 1B gains +2.22% on fresh locked summaries where the tiny judge alone gains +12.07%, and the open half agrees. On code the locked half has it below the judge and the open half level. Develop on the open half, which has to be fetched first (owner's yes) | a few points on prompts like these, about +1 pooled (a guess) | free after the fetch |
| 2 | **Ten times more text behind the word pairs.** `research/path_prior_20261208/generate.py` with ten times the prompts | The only clue that is still climbing with more data (FINDINGS section 6) | `judge_look` to about +14% | $6 |
| 3 | **Drop the word-pair table from the 1B path.** Make the 63 guesses from today's tree instead of the judge, and rescore on Modal | If it holds, the table needs no home on the chip | same speed, simpler | $0.10 |
| 4 | **Fewer, better guesses for the 1B to read.** Its time falls with the rows it reads; vary 63 by round, as tree size now varies | Free time. Also the new limit: the 1B's list is right 87% of the time where the drafter's is not, and it scores only what it read | about +1 point | free |
| 5 | **Train the judge on the 1B's answers as well as the target's** (a softer lesson) | The judge has only 80 prompts of right and wrong | under +1 point | free |

## Needs a bigger step

| # | Idea | Why | Could reach | Cost |
|---|---|---|---|---|
| 6 | **A small trained checker instead of the 1B** (card H35) | Weaver shows 57 million numbers can pick well. About 2 to 4 ms where the 1B takes 28, so it could read twice and score below its own suggestions, which the 1B cannot | the 2.4 points to +20%, if its pass costs under about 29.6 ms all told | about $5 |
| 7 | **Retrain the drafter on the 4-bit target** (card H19) | Fixes the list itself, the next limit | +5 points on top | $5 to $40 |
| 8 | **Shrink the drafter to two layers** once something else picks (card H36) | Saves about 13 ms a round | +5 to +8 points on top | $5 to $10 |

## Done

**The 1B adds its own guesses** (card H39, 2026-12-09): kept. Its top 4 after each guess join the drafter's top 16, and branches it
has not read grow by the tiny judge: +18.21% tokens/s, the champion. The guess of +25% to +30% was too high: a suggested token
is one the 1B has not read below.

**The fresh prompts scored again** (2026-12-11, card H39's second look, validation tier): locked half +17.54% (+14.72 to +20.21) for the champion,
+12.91% for `judge_look`, -0.65% for today's tree with the size rule (`fresh_look_H39_look2.json`).

**Scoring fixed and the old 80 scored again** (2026-12-11, card H39): the compiled 1B price is in `lab/price.py`, the last round is charged
evenly, and today's tree with the size rule is 0.58% slower than at 24 rows, so the baseline was fair. `suggest_1b_grow` +16.79%,
`judge_look` +10.98%, `squeezed_1b` +10.14% (`rescore.json`).

**The 1B compiled** (2026-12-10, card H39): 33.2 ms for 64 rows at a 256-slot cache, 53.7 ms at 2,048 slots, against 28.1 charged by the
formula. The locked fresh half reads +17.65% at the compiled price with the log-softmax. The 1B pays only with a short cache.

**One look at fresh prompts** (2026-12-10, cards H02 and H39), as charged by the formula: +20.78% tokens/s on the 80 locked prompts (+17.89 to +23.51), +23.45% on
chat questions and +5.19% on summaries. Card H39 has used its look.

**Tree size set again** (2026-12-09): kept. `--stop 0.02`, chosen for each fifth of the prompts on the other four: +19.99%, with 33
rows a round where the 1% rule checked 49.

## Dead: do not retry without a new fact

Word meanings in place of counts. More options for the judge. Wider networks. Longer look ahead. Asking the 1B only sometimes.
The 1B at 2 bits, or with 12 or fewer of its 16 layers. (3 bits is worse than 4, not dead: +7.2% against +11.7% at a 64-token
memory.) Linking slots by optimal transport. A second drafter pass.
