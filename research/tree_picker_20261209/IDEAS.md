# What to try next

Best first. "Could reach" is a guess unless it cites a number.

## Ready

| # | Idea | Why | Could reach | Cost |
|---|---|---|---|---|
| 1 | **Let the 1B add its own guesses, as well as rank the drafter's.** Run `helper_modal.py`, then let a picker's candidates be the drafter's top 16 plus the 1B's top 4 after each guess | The best path to 88%. The 1B already works out its own favourites and we throw them away. About 9 of every 100 tokens it tries are outside the drafter's top 16; recovering half would mean about 88% acceptance | about +25% to +30% | $0.10 |
| 2 | **Ten times more text behind the word pairs.** `research/path_prior_20261208/generate.py` with ten times the prompts | The only clue that is still climbing with more data (FINDINGS section 6) | `judge_look` to about +14% | $6 |
| 3 | **Drop the word-pair table from the 1B path.** Make the 63 guesses from today's tree instead of the judge, and rescore on Modal | If it holds, the table needs no home on the chip | same speed, simpler | $0.10 |
| 4 | **Fewer, better guesses for the 1B to read.** Its time falls with the rows it reads; vary 63 by round, as tree size now varies | Free time | about +1 point | free |
| 5 | **Train the judge on the 1B's answers as well as the target's** (a softer lesson) | The judge has only 80 prompts of right and wrong | under +1 point | free |

## Needs a bigger step

| # | Idea | Why | Could reach | Cost |
|---|---|---|---|---|
| 6 | **A small trained checker instead of the 1B** (card H35) | Weaver shows 57 million numbers can pick well. About 2 to 4 ms where the 1B takes 28 | +20% | about $5 |
| 7 | **Retrain the drafter on the 4-bit target** (card H19) | Fixes the list itself, the next limit | +5 points on top | $5 to $40 |
| 8 | **Shrink the drafter to two layers** once something else picks (card H36) | Saves about 13 ms a round | +5 to +8 points on top | $5 to $10 |
| 9 | **Fresh prompts** (card H02) | Every number here rests on 80 worn-out prompts. Do this before any claim | none; it is the test | a few dollars |

## Dead: do not retry without a new fact

Word meanings in place of counts. More options for the judge. Wider networks. Longer look ahead. Asking the 1B only sometimes.
The 1B at 3 or 2 bits, or with layers cut. Linking slots by optimal transport. A second drafter pass.
