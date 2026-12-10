# What we know about the tree picker

## 1. How decoding works, and where the picker sits

1. **The drafter (DFlash)** guesses the next 12 tokens in one go. For each of the 12 slots it gives a ranked list. It fills all slots
   at once, so a slot does not know what the slots before it became. 31.48 ms.
2. **The picker** turns the lists into a tree of 23 guesses (24 rows, with the token the round starts from). ← *this folder*
3. **The target (Llama 3.1 8B, 4 bits)** checks all the guesses in one pass, 163.32 ms. It keeps tokens up to the first wrong
   one and adds its own correct token there.
4. Repeat.

`speed = tokens per round / time per round`. Today 4.3428 / 194.8 ms = 22.29 tokens/s. **The output is always the target's**, so a
bad pick costs time and never changes the answer. Extra rows cost about 0.8 ms each; reading a model's numbers from memory
costs 1 ms per 64 million numbers at 4 bits, and that is what makes a helper model slow.

## 2. Glossary

| Term | Meaning |
|---|---|
| Tokens per round | Tokens added per target pass, the target's own free token included |
| Acceptance per token | Of the tokens a round tries in order, the share that were in the tree. The round ends at the first that was not |
| Draft acceptance rate | Accepted guesses over all guesses drafted. 14.5% for today's 23-guess tree, 19.1% for a single branch of 12. Low because a tree hedges |
| Rows | Guesses checked in a pass, plus one |
| Oracle replay | Decoding a saved answer again: exact for tokens, and the time comes from the price model |
| Gain | Tokens per second over today's decoder on the same prompts, as a percentage |
| Point | One percentage point of gain |

**Two quantities are easy to mix up.** "+9.8%" for the tiny judge is tokens per round (4.34 to 4.77). "+9.5%" is the same run in
tokens per second, after charging 0.5 ms a round. Same prompts, same outputs.

## 3. Where the tokens are lost

Of every 100 tokens a round tries:

| | In the tree | In the drafter's top 16, not in the tree | Ranked 17 to 32 | Not in the top 32 | Tokens per round |
|---|---:|---:|---:|---:|---:|
| The drafter's first choice only | 70.2 | 26.2 | 1.7 | 1.9 | 3.30 |
| Today's tree | 77.6 | 17.1 | 2.4 | 2.9 | 4.34 |
| Tiny judge (`judge_chat`) | 79.9 | 13.5 | 2.8 | 3.8 | 4.77 |
| Squeezed 1B (`squeezed_1b`) | 83.3 | 7.8 | 3.5 | 5.3 | 5.61 |
| The 1B also adds its top 4, and branches grow (`suggest_1b_grow --stop 0.02`, up to 64 rows) | 85.4 | 7.3 | 2.5 | 4.9 | 6.17 |
| Perfect picking, top 16 | 87.7 | 0 | 5.0 | 7.3 | 6.95 |
| Perfect picking, top 32 | 90.5 | 0 | 0 | 9.5 | 8.04 |

- A perfect picker still loses the tokens that are **not listed**. That is why its row is not 100.
- The unlisted share **grows** down the table because better picking carries a round to later slots, where the drafter is
  weaker. Its top 16 holds the right token 98.6% of the time at slot 1, 85.8% at slot 4 and 53.5% at slot 12.
- **88% acceptance needs perfect picking, or a better list.** Today the loss is in picking; as picking improves it moves to the list.
- **The 1B's own list fills most of the gap.** Where the drafter's top 16 lacks the right token, the 1B's top 4 holds it 86.8% of
  the time (78.4% at slots 1 to 4, 89.2% at slots 9 to 12), counted after the true words (`h39_lists.json`). With the 1B the
  limit is no longer the list. It is that the 1B scores only the 63 guesses it read, and cannot read below a token it suggested.

Right token in the drafter's list, by slot: first choice 81, 68, 56, 47, 39, 33, 28, 24, 19, 15, 11, 9%; top 16: 99, 95, 91, 86,
81, 77, 73, 69, 65, 61, 58, 54%; top 32: 99, 97, 94, 90, 87, 84, 81, 78, 75, 73, 70, 67%.

**Why 100% accuracy is not infinite tokens.** The drafter guesses 12 ahead, so 13 a round is the most. Without that limit,
tokens per round would be 1 / (1 - acceptance): 5 at 80%, 10 at 90%, 100 at 99%.

## 4. What has been tried

Gains are tokens/s at 24 rows unless noted. Names are pickers in `pickers.py`; "old" means a script in `../branch_judge_20261209`.

| Tried | Tokens per round | Gain | Kept? | What it taught |
|---|---:|---:|---|---|
| Today's tree, `today` | 4.34 | – | | |
| Word-pair counts at fixed strength, `counts` | 4.62 | +6.2% | yes | Which tokens go together is the missing clue |
| A judge without word pairs (old) | 4.34 | -0.3% | no | The drafter's own scores hold nothing more |
| Tiny judge with word pairs, `judge` | 4.70 | +7.9% | yes | Learned weighting beats fixed strength |
| + question and answer so far, `judge_chat` | 4.77 | +9.5% | yes | The question matters as much as the answer |
| + a model of word meaning (old) | 4.77 | +9.6% | no | It knows what the counts know: both see a few tokens |
| + neighbouring slots, `judge_look` | 4.82 | +10.7% | yes | The drafter's slots hint at each other |
| + tree size set by chance, `--stop 0.02` | 4.95 | +11.2% | **champion** | Easy rounds need fewer guesses |
| More options to choose from, `judge_32`, `judge_more` | 4.78 | +9.6 to 9.9% | no | The judge seldom dares to pick a low-ranked token |
| Wider network, longer look ahead | 4.82 | +10.8% | no | The clues are used up, not the network |
| Full 1B model's scores, `full_1b` | 5.71 | +4.2% | no | Knowing the topic is worth far more, and costs about 50 ms |
| 1B at 4 bits, 128 tokens back, `squeezed_1b` | 5.61 | +12.6% | yes | Short memory is what makes it fast |
| + tree size set by chance, `--stop 0.01` | 5.74 | +13.5% | yes | |
| + the 1B's own top 4 as candidates, `suggest_1b` | 6.01 | +16.2% | yes | The 1B's list holds most of what the drafter's lacks |
| Branches the 1B has not read grow by the judge, `squeezed_1b_grow` | 6.04 | +14.9% | yes | A branch should not stop because the 1B did not read it |
| Both, `suggest_1b_grow` | 6.45 | +18.2% | yes | They add up: a suggested token is worth more when it can grow. 49 rows a round |
| + tree size set again, `--stop 0.02`, chosen out of fold | 6.17 | +19.99% | **champion** | A guess is worth a row only above about a 2% chance: 33 rows a round, not 49 |
| 1B at 3 or 2 bits, or with layers cut (old) | – | +0.8% or less | no | It breaks |
| Ask the 1B only when unsure (old) | 5.29 | -0.6 points | no | The judge does not know when it is wrong. Knowing would give +21% |

Also settled, elsewhere in the repo: optimal-transport links between slots, no help; a second drafter pass, about +1%;
accepting near misses and checking later, under +10% at best; a bigger tree alone does not pay past about 30 rows.

Tree size for `suggest_1b_grow` (three seeds, `h39_stop.json`): stop at 0.5%, 60 rows a round and +16.1%; at 1%, 49 rows and
+18.2%; at 2%, 33 rows and +19.99%; at 3%, 25 rows and +19.2%. More rows keep adding tokens (6.59 a round at 0.5%), but each
row costs about 0.8 ms, so past about 33 rows the time grows faster than the tokens.

## 5. Ceilings (32 GB/s)

| If | Tokens per round | Tokens/s | Gain |
|---|---:|---:|---:|
| the 1B's picking cost nothing | 5.71 | 29.2 | +31% |
| the 1B suggested every right token outside the top 16, and it could not grow | 6.24 | 27.4 | +23% |
| the same, and branches the 1B has not read grow by the judge | 6.84 | 28.6 | +28% |
| perfect picking from the top 16 | 6.95 | 35.7 | +60% |
| perfect picking from the top 32 | 8.04 | 41.3 | +85% |
| the right token were always listed | 12.3 | 63.0 | +183% |

**For +20%:** with no extra time, 5.21 tokens per round. With a helper that takes 10 ms, 5.48. With 28 ms, 5.96.

## 6. How far to trust the numbers

- **Chance in the choice of 80 prompts:** about ±1.2 points for the judge, ±1.5 for the 1B. 320 prompts would halve it.
- **Training luck:** about 0.3%. Use `--seeds 3` before believing anything under a point.
- **Contamination:** the judge is never scored on a prompt it was fitted on. The word-pair text overlaps the test a little (mostly
  web-page boilerplate); removing it costs 0.2 points. Whether Meta trained the 1B on MT-Bench cannot be checked.
- **Worn-out prompts:** choosing the best of 40 settings on half the prompts flattered it by 0.2 points.
- **More training prompts for the judge:** little to gain (9.3% more tokens from 16 prompts, 9.8% from 64).
- **More text behind the word pairs:** still climbing. 6.6% more tokens from 1,000 answers, 8.0% from 3,000, 9.8% from 10,000.
- **What none of this covers:** every prompt is MT-Bench and every answer stops at 160 tokens.

## 7. How time is charged

| Item | ms a round | How sure |
|---|---:|---|
| Target, 24 rows | 163.32 | compiled |
| Each further row | about 0.8 | compiled |
| Drafter | 31.48 | compiled |
| Judge and word-pair lookups | 0.5 | **assumed**. The table has 1.6 million entries and no home on the chip yet |
| Squeezed 1B, 64 rows | 28.08 | **estimated** from one one-row compile: `helper_ms` in `pickers.py` |
| Finding the 1B's top 4 tokens on each of its 64 rows | 0 | **not priced**: controller work. Its output head is already charged in full |

## 8. Papers that did something close

| Paper | What it did | What it leaves |
|---|---|---|
| DForkTree (2611.12356) | Our `counts`, the same formula | |
| GRAFT (2608.20375) | Our tiny judge: a trained word-pair scorer for DFlash trees; also sets the tree size | Conversation clues; neighbouring slots; our kind of chip |
| Weaver (2607.06763) | One small layer that reads the target's and drafter's states and picks among DFlash's tokens: 13 to 21% more tokens per round, GPU, 27B | How small it can be; 4 bits on a memory-bound chip |
| TreeFlash (2606.03819), DSpark (2607.05147) | A small add-on that sees the previous token | Too heavy for our chip as built (TreeFlash) |
| TriSpec (2601.23180) | A small model in the middle that may approve tokens unchecked | Lossless use |
| SpecMQuant (2505.22179) | A small model between the drafter and a 4-bit target, on a GPU | A chip where reading is the cost |
| C2T, D3Tree, TreeSpark | Tiny classifiers that keep or drop guesses | |

**So the judge is not new.** What we have not found published: a helper's *memory of past tokens* as its main cost and cutting it;
how much each kind of picker is worth on a memory-bound chip; conversation and neighbouring-slot clues. Records: `lab/papers/`.

## 9. Where the rest lives

Card H39's three-seed numbers: `h39.json`. Detailed write-up and every original script: `../branch_judge_20261209/`. Cards: `lab/cards/H34`, `H37`, `H39` (this idea), `H35`
(a trained one-layer checker, planned), `H36` (shrink the drafter too), `H06` (word-pair counts), `H33`. Whole-project log:
`lab/LOG.md`. Raw data: `run_logs/branch_judge_20261209`, `run_logs/dflash_topk_sphinx_20261113`, `run_logs/path_prior_20261208`.
