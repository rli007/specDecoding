# What to try next

Best first. "Could reach" is a guess unless it cites a number.

## Ready

| # | Idea | Why | Could reach | Cost |
|---|---|---|---|---|
| 1 | **Score the champion once on the locked fresh prompts** (cards H02, H39). Do this before anything else | The champion is at the bar (+19.99%) on 80 prompts that nine experiments have used. The fresh set was collected on 2026-12-10 (`../fresh_prompts_20261209`). The job is written and checked on the old prompts (`locked_modal.py`, `fresh.py --check`); it needs the owner's yes | none; it is the test | about $0.30 |
| 2 | **Ten times more text behind the word pairs.** `research/path_prior_20261208/generate.py` with ten times the prompts | The only clue that is still climbing with more data (FINDINGS section 6) | `judge_look` to about +14% | $6 |
| 3 | **Drop the word-pair table from the 1B path.** Make the 63 guesses from today's tree instead of the judge, and rescore on Modal | If it holds, the table needs no home on the chip | same speed, simpler | $0.10 |
| 4 | **Fewer, better guesses for the 1B to read.** Its time falls with the rows it reads; vary 63 by round, as tree size now varies | Free time. Also the new limit: the 1B's list is right 87% of the time where the drafter's is not, and it scores only what it read | about +1 point | free |
| 5 | **Train the judge on the 1B's answers as well as the target's** (a softer lesson) | The judge has only 80 prompts of right and wrong | under +1 point | free |

## Needs a bigger step

| # | Idea | Why | Could reach | Cost |
|---|---|---|---|---|
| 6 | **A small trained checker instead of the 1B** (card H35) | Weaver shows 57 million numbers can pick well. About 2 to 4 ms where the 1B takes 28, so it could read twice and score below its own suggestions, which the 1B cannot | +20% | about $5 |
| 7 | **Retrain the drafter on the 4-bit target** (card H19) | Fixes the list itself, the next limit | +5 points on top | $5 to $40 |
| 8 | **Shrink the drafter to two layers** once something else picks (card H36) | Saves about 13 ms a round | +5 to +8 points on top | $5 to $10 |

## Done

**The 1B adds its own guesses** (card H39, 2026-12-09): kept. Its top 4 after each guess join the drafter's top 16, and branches it
has not read grow by the tiny judge: +18.21% tokens/s, the champion. The guess of +25% to +30% was too high: a suggested token
is one the 1B has not read below.

**Tree size set again** (2026-12-09): kept. `--stop 0.02`, chosen for each fifth of the prompts on the other four: +19.99%, with 33
rows a round where the 1% rule checked 49.

## Dead: do not retry without a new fact

Word meanings in place of counts. More options for the judge. Wider networks. Longer look ahead. Asking the 1B only sometimes.
The 1B at 3 or 2 bits, or with layers cut. Linking slots by optimal transport. A second drafter pass.
