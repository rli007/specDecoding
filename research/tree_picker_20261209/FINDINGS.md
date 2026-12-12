# What we know about the tree picker

## 1. How decoding works, and where the picker sits

1. **The drafter (DFlash)** guesses the next 12 tokens in one go. For each of the 12 slots it gives a ranked list. It fills all slots
   at once, so a slot does not know what the slots before it became. 31.48 ms.
2. **The picker** turns the lists into a tree of 23 guesses (24 rows, with the token the round starts from). ← *this folder*
3. **The target (Llama 3.1 8B, 4 bits)** checks all the guesses in one pass, 163.32 ms. It keeps tokens up to the first wrong
   one and adds its own correct token there.
4. Repeat.

`speed = tokens per round / time per round`. Today 4.3428 / 194.8 ms = 22.29 tokens/s. **In replay the output is always the target's**, so a
bad pick costs time and does not change the answer. That is assumed, not shown: no decoder that verifies a tree in one pass
has matched the sequential 4-bit text (CLAIMS.md B2). Extra rows cost about 0.8 ms each; reading a model's numbers from memory
costs 1 ms per 64 million numbers at 4 bits, and that is what makes a helper model slow.

## 2. Glossary

| Term | Meaning |
|---|---|
| Tokens per round | Tokens added per target pass, the target's own free token included |
| Tiny judge | Two pickers carry this name. In sections 3 and 4 it is `judge_chat` at 24 rows; in section 10 and the README's fresh table it is `judge_look` with the tree size rule |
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
  the time (78.4% at slots 1 to 4, 89.2% at slots 9 to 12), counted after the true words at every position and slot, not only
  at the tokens a round reaches (`h39_lists.json`). That is an upper bound. The replay recovers much less, because the 1B
  scores only the 63 guesses it read and cannot read below a token it suggested.

Right token in the drafter's list, by slot: first choice 81, 68, 56, 47, 39, 33, 28, 24, 19, 15, 11, 9%; top 16: 99, 95, 91, 86,
81, 77, 73, 69, 65, 61, 58, 54%; top 32: 99, 97, 94, 90, 87, 84, 81, 78, 75, 73, 70, 67%.

**Why 100% accuracy is not infinite tokens.** The drafter guesses 12 ahead, so 13 a round is the most. Without that limit,
tokens per round would be 1 / (1 - acceptance): 5 at 80%, 10 at 90%, 100 at 99%.

## 4. What has been tried

Gains are tokens/s at 24 rows unless noted. Names are pickers in `pickers.py`; "old" means a script in `../branch_judge_20261209`.
The rows mix one-seed and three-seed runs and two scripts' prices; the README holds the checked numbers. Every row that asks
the 1B was charged the formula's 28.1 ms; compiled, its pass is 33.2 ms at a short cache. **Scored again on 2026-12-11 with the
compiled price and an even last-round charge (README): `judge_look` +10.98%, `squeezed_1b` +10.14%, `suggest_1b_grow` +16.79%,
and today's tree with the size rule -0.58%. The table below is as it read before.**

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
| Full 1B model's scores, `full_1b` (unquantized scores, priced as 4 bits) | 5.71 reading 63 guesses | +3.9% at its best mix: 32 guesses read, 5.52 a round (old script) | no | Knowing the topic is worth far more, and costs 43 to 56 ms. The bench's own +4.2% for 63 guesses was printed and never logged |
| 1B at 4 bits, 128 tokens back, `squeezed_1b` | 5.61 | +12.6% | yes | Short memory is what makes it fast |
| + tree size set by chance, `--stop 0.01` | 5.74 | +13.5% | yes | |
| + the 1B's own top 4 as candidates, `suggest_1b` | 6.01 | +16.2% | yes | The 1B's list holds most of what the drafter's lacks |
| Branches the 1B has not read grow by the judge, `squeezed_1b_grow` | 6.04 | +14.9% | yes | A branch should not stop because the 1B did not read it |
| Both, `suggest_1b_grow` | 6.45 | +18.2% | yes | They add up: a suggested token is worth more when it can grow. 49 rows a round |
| + tree size set again, `--stop 0.02`, chosen out of fold | 6.17 | +19.99% | **champion** | A guess is worth a row only above about a 2% chance: 33 rows a round, not 49 |
| 1B with fewer bits or layers (old) | – | 3 bits: +0.8% at full memory, +7.2% with a 64-token memory (4 bits there: +11.7%). 2 bits: -3.4%. 14 of 16 layers: +1.3%; 12 layers: -0.9% | no | Worse than 4 bits everywhere, not zero |
| Ask the 1B only when unsure (old) | 5.29 | -0.6 points | no | The judge does not know when it is wrong. Knowing would give +21% |

Also settled, elsewhere in the repo (the entries are in `lab/LOG.md`; no file is named here): optimal-transport links between slots, no help; a second drafter pass, about +1%;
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

The rows are on different bases. The two "suggested" rows are one-seed runs with up to 64 rows at a 1% stop and the 1B's time
charged; the others are at a fixed 24 rows with no helper time, and "the 1B's picking cost nothing" uses the unquantized 1B.
Perfect picking needs about 13 rows, and at fewer rows the older folder's `ceiling.json` reads higher, so +60% is not an
upper bound for a picker that sizes its own tree.

## 6. How far to trust the numbers

- **Chance in the choice of 80 prompts:** about ±1.2 points for the judge, ±1.5 for `squeezed_1b` at 24 rows. The champion's own
  intervals are ±1.7 on the old 80 and ±2.8 on the locked fresh half. 320 prompts would halve it.
- **Training luck:** about 0.3%, typed from seed-to-seed runs; no script wrote it. Use `--seeds 3` before believing anything under a point.
- **Contamination:** the judge is never scored on a prompt it was fitted on. The word-pair text overlaps the test a little (mostly
  web-page boilerplate); removing it costs 0.2 points. Whether Meta trained the 1B on MT-Bench cannot be checked.
- **Worn-out prompts:** choosing the best of 40 settings on half the prompts flattered it by 0.2 points. That was measured for
  card H37's 40 settings only and does not bound the choices made since.
- **More training prompts for the judge:** little to gain (about 9.1% more tokens averaged over three draws of 16 prompts, 9.8%
  from one draw of 64; the 9.3% quoted here before was the highest draw).
- **More text behind the word pairs:** still climbing. 6.6% more tokens from 1,000 answers, 8.0% from 3,000, 9.8% from 10,000.
- **What none of this covers:** every prompt is MT-Bench and every answer stops at 160 tokens.

## 7. How time is charged

| Item | ms a round | How sure |
|---|---:|---|
| Target, 24 rows | 163.32 | compiled |
| Each further row | about 0.8 to 0.9 | compiled at 24, 32, 60 and 64 rows; straight lines between |
| Drafter | 31.48 | compiled |
| Judge and word-pair lookups | 0.5 | **assumed**. The table has 1.6 million entries and no home on the chip yet |
| Squeezed 1B, 64 rows | 33.18 at a 256-slot cache; 53.70 at 2,048 slots | compiled 2026-12-10 (`helper_compiled.json`). The result files were charged 28.08 by the formula `helper_ms` in `pickers.py` |
| The 1B's log-softmax over the vocabulary, 64 rows | 1.03 | borrowed from the DFlash drafter's compile; not charged in the result files |
| The search for the 1B's top 4, the second tree build, the rows it needs to catch up on tokens it never read | 0 | **not priced** |

## 8. Papers that did something close

| Paper | What it did | What it leaves |
|---|---|---|
| DForkTree (2611.12356) | Our `counts`, the same formula | |
| **TreeGraft (2608.26112)** | **The champion's mechanism:** a stronger same-family model (a Llama 3.2 1B among them) rescores a cheaper drafter's candidates and grafts its own guesses into one tree the target checks; a learned scheduler calls it only where it pays | A block drafter; one pass over the tree; a trained judge; a 4-bit target on a chip where reading is the cost; the short cache. Its rule on our bench: README Limits |
| Strong Drafts Need Compact Memories (2608.30252) | A short window plus compressed memory slots makes a draft model cheap, losslessly | Chains at long context; not a model that ranks a tree |
| GRAFT (2608.20375) | Our tiny judge: a trained word-pair scorer for DFlash trees; also sets the tree size | Conversation clues; neighbouring slots; our kind of chip |
| Weaver (2607.06763) | One small layer that reads the target's and drafter's states and picks among DFlash's tokens: more tokens per round on a GPU with a 27B target (figures and their basis: `lab/papers/weaver.md`) | How small it can be; 4 bits on a memory-bound chip |
| TreeFlash (2606.03819), DSpark (2607.05147) | A small add-on that sees the previous token | Too heavy for our chip as built (TreeFlash) |
| TriSpec (2601.23180) | A small model in the middle that may approve tokens unchecked | Lossless use |
| SpecMQuant (2505.22179) | A small model between the drafter and a 4-bit target, on a GPU | A chip where reading is the cost |
| C2T, D3Tree, TreeSpark | Tiny classifiers that keep or drop guesses | |

**So the judge is not new**, and neither are two things this page used to call unpublished. Short attention windows on helper
models, and scoring how well candidates in neighbouring slots fit each other, both have records in `lab/papers/`, several of
them only at abstract depth (DFlash 2, UBTree). ML-SpecQD (read) belongs beside SpecMQuant: three levels with a 4-bit middle
model, argued from memory bandwidth. `counts` is DForkTree's scoring form on our own table, not a reproduction, and the rows
for C2T, D3Tree and TreeSpark rest on abstracts. Not found so far: the window as the main cost of a model that only ranks
guesses on a memory-bound chip;
how much each kind of picker is worth there; conversation clues. How hard anyone looked: six quick searches for the judge,
one for the squeezed helper, and on 2026-12-11 a `/survey` with discovery for the champion's mechanism (two passes; the
closest papers read in full). **That survey found the mechanism published (TreeGraft)**, so no novelty is claimed for a
helper whose own guesses join the drafter's in one tree. Its other finds (retrieval or n-gram tokens merged into one tree,
three-model chains, a target re-ranking branches) are further from it. Records: `lab/papers/`.

## 9. Where the rest lives

Card H39's three-seed numbers: `h39.json`. Detailed write-up and every original script: `../branch_judge_20261209/`. Cards: `lab/cards/H34`, `H37`, `H39` (this idea), `H35`
(a trained one-layer checker, planned), `H36` (shrink the drafter too), `H06` (word-pair counts), `H33`. Whole-project log:
`lab/LOG.md`. Raw data: `run_logs/branch_judge_20261209`, `run_logs/dflash_topk_sphinx_20261113`, `run_logs/path_prior_20261208`.

## 10. On fresh prompts (one look, 2026-12-10)

The champion and the tiny judge, fitted on the old 80 prompts only, replayed on the 160 fresh prompts of card H02
(`fresh_look_H39.json`). The locked half is the test; nothing had been chosen on either half.

| Fresh prompts | Prompts | Today, tokens per round | `judge_look` gain | Champion, tokens per round | Champion gain |
|---|---:|---:|---:|---:|---:|
| Locked half | 80 | 4.65 | +13.2% | 6.65 | +20.8% (+17.9 to +23.5) |
| Open half | 80 | 4.58 | +13.2% | 6.61 | +22.3% (+19.7 to +24.9) |
| Locked: chat questions | 38 | 4.34 | +11.9% | 6.38 | +23.5% |
| Locked: arithmetic | 14 | 4.83 | +16.4% | 8.29 | +44.1% |
| Locked: code | 14 | 6.83 | +17.3% | 9.49 | +16.9% |
| Locked: summaries | 14 | 3.87 | +12.5% | 4.70 | +5.2% |

- **Read the README's Answer first.** These gains are as charged by a formula: 28.1 ms for the 1B. With its 64-row pass compiled
  at a short cache and its log-softmax charged, the locked half reads +17.65%; with the usual 2,048-slot cache, +8.70%, below
  the tiny judge alone.
- **It was not fitted to the old prompts.** The old 80 gave +19.99%; fresh prompts give the same or a little more. Both tiny
  judge and champion came out above what I predicted.
- **It depends on the task, as far as 14 prompts a source can say.** The 1B is worth most on short reasoning (arithmetic, chat).
  On code the halves disagree: 0.4 points below the tiny judge on the locked 14 prompts, 3.1 above on the open 14. On summaries
  it does worse than the judge alone on both halves. It looks back 128 tokens and the article is further back than that,
  which may be why; no run tested that. Its time is paid every round either way.
- **The pooled number depends on the mix.** Locked half without arithmetic, +18.4%; without summaries, +24.7%
  (`fresh_look_H39_mix.json`).
- **Still a replay.** The 1B's time is an estimate, its top-4 search is not priced, and no live decoder has reproduced a
  lossless tree pass (CLAIMS.md B2).

**Scored again on 2026-12-11** under the corrected scoring (`fresh_look_H39_look2.json`; the README has the table). Locked half:
champion +17.54% (+14.72 to +20.21), `judge_look` +12.91%, today's tree with the size rule -0.65%. By source the 1B now reads
+20.2% on chat questions and +39.9% on arithmetic, +13.8% on code where the tiny judge alone gives +17.2%, and +2.2% on
summaries where the judge gives +12.1%. The table above is the first look, as charged by the formula.
