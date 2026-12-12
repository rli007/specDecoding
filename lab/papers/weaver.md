---
key: weaver
title: Trees from Marginals: Autoregressive drafting with factorized priors
authors: Yuma Oda, Ryan Mathieu, Roman Knyazhitskiy et al.
year: 2026
id: arXiv:2607.06763
url: https://arxiv.org/abs/2607.06763
identity: verified 2026-12-11
depth: read
checked: 2026-12-09
bears_on: rows
one_line: A one-layer model picks among DFlash's own top words, seeing the branch so far, to build better draft trees; unquantized, on a B200.
---

## What it does

Weaver is one transformer layer. It reads the target's state at the last word, DFlash's states for the block and the words of the branch, and corrects DFlash's scores for the top 512 words of each position. It reads only those 512 rows of the output head, to save memory bandwidth. The tree is grown by expanding two to eight guesses at a time, so it runs many times a round.

## Setup

Qwen3.6-27B, bf16, one B200, batch 1, SGLang; trees of up to 64 nodes in the main table. Eight datasets, greedy and temperature 1, with and without reasoning.

## Numbers

- 56.7M numbers, one layer of width 2048, 512 candidates per position: Weaver's size (Section 4.1.5)
- 300k completions, one epoch, 128 anchors each: training data (Sections 4.1.2 and 4.1.4)
- 8.31 against 6.98 tokens per round (+19.1%): Weaver against DDTree at 64 nodes, temperature 1 with reasoning; the percentage is the second reader's, and the four settings span +12.9% to +21.3% (Table 2)
- 22.3%: the paper's own figure for that gain, which appears to leave out the free token (Section 5.1)
- 6% to 15%: faster than DDTree, depending on the setting (Table 2 caption)
- +2.2% to +14.6%: faster than the best baseline in each of the four settings, worked out by the second reader; the plain chain often beats DDTree (Table 2)
- 5.1 of 21 ms: drafting and Weaver preparation in one step (Section 5.2)

## Limits the paper states

- No ablation of size, width, candidates or training data.
- The claim of being fastest on every task does not match Table 2: the chain wins HumanEval without reasoning (second reader).
- Greedy output is not tested for exactness.

## Answers to our questions

- What does the picker see? The target's last state, DFlash's states, the last word and the branch. Never the conversation itself. (Equation 5, Algorithm 1)
- Is its size or training data varied? No. (whole paper)
- Quantized target, or memory-bound hardware? Not tested. It argues that single-user decoding is memory-bound. (Section 1)
- Is an already-built set of guesses scored in one pass? No. Pruning a tree against an estimated acceptance probability is named as future work. (Section 6)

## What it means for us

It is the small checker card H34 was heading towards, published: one layer that reads the target's and DFlash's states and the branch, and picks among DFlash's own words. Good evidence that a very small model can do the job. It runs several times a round; on our chip each run streams its weights again, so reading all the guesses in one pass is the open variation. Not in it: a quantized target or a memory-bound chip. Read it with a second reader before quoting more than the abstract.

## Source log

- 2026-12-09: PDF text read by one reader; no second reader
- 2026-12-09: arXiv returned this title for 2607.06763 (lab/fetch.py); nothing was read.
- 2026-12-09: full PDF text read; a second reader confirmed the numbers and corrected the headline; figures not viewed
- 2026-12-11: arXiv returned this title for 2607.06763 (lab/fetch.py); nothing was read.
