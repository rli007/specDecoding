---
key: graft-dlm
title: GRAFT: Adaptive DLM-Based Draft Tree Construction with Target-Distilled Edge Scoring
authors: Xuming Ye, Zeming Ma, Runjie Yu et al.
year: 2026
id: arXiv:2608.20375
url: https://arxiv.org/abs/2608.20375
identity: verified 2026-12-11
depth: read
checked: 2026-12-09
bears_on: rows, drafters
one_line: A tiny trained scorer of which words follow which, added to DFlash's scores, builds better draft trees; a second part sets the tree size each round. GPU.
---

## What it does

The scorer compares the previous word and the candidate through the target's word tables cut to a small size, plus the depth, and adds the result to DFlash's score. It is trained on the target's own choices. A separate rule sets how many guesses to check each round from the expected gain and the measured cost.

## Setup

Qwen3-4B, 8B and Coder 30B on one A100 80GB, batch 1, nine benchmarks; precision not stated.

## Numbers

- 7.53 to 8.00 tokens per round, +5.7% tokens per second: the scorer alone at the same tree size, Qwen3-8B (Table 2)
- +19.4% tokens per second with 48.9 nodes against 110.2: the whole method over DDTree, Qwen3-8B; the size rule alone gives +12.8% (Table 2)
- 0.3 ms: the scorer's time per round (Inference)
- 3,046 prompts, 8 epochs: training, from seven of the nine test benchmarks (TDES training)

## Limits the paper states

- The training prompts come from seven of the nine benchmarks it is tested on.
- Most of the whole method's gain is the smaller tree, not better picking (second reader).

## Answers to our questions

- What does the picker see? The previous word, the candidate and the depth, added to DFlash's score. (Equations 4 to 6)
- Is its size or training data varied? Only the strength of the scorer. (Table 3)
- Quantized target, or memory-bound hardware? Neither is mentioned. (whole paper)
- Is an already-built set of guesses scored in one pass? No; the scorer runs as the tree grows. (Inference)

## What it means for us

Opened in full on 2026-12-09 by one reader. It is card H34's judge, published: a tiny scorer of previous word and next word, trained on the target's own choices, added to DFlash's score, with the tree grown best first. It uses the target's word tables cut to a few numbers, as our reader did. It also sets the tree size each round. Not in it: the words two back, the conversation so far, a quantized target, or a memory-bound chip.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: GRAFT-DLM [memory note only]; GRAFT-DLM
- As recorded (venue, year): not recorded
- Repo says: 'distinct from retrieval Graft 2605.20104': 'builds trees from DLM per-position distributions, per-round budget vs verify cost (SABA)'.
- Repo says: 'distinct from retrieval Graft 2605.20104'; 'builds trees from DLM per-position distributions, per-round budget vs verify cost (SABA)'.
- Numbers the repo attributes to it (unverified): '2.13-6.36x'
- Numbers the repo attributes to it (unverified): '2.13-6.36x' (memory).
- How the repo got this: 'Web survey 2026-10-08'
- How the repo got this: 'Web survey 2026-10-08'; no full-read statement.

## Cited in

- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/sd-frontier-survey-2026-10-08.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2608.20375 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-09: full text read; a second reader confirmed the numbers
- 2026-12-11: arXiv returned this title for 2608.20375 (lab/fetch.py); nothing was read.
