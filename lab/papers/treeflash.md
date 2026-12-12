---
key: treeflash
title: TreeFlash: Parallel AR-Approximation for Faster Speculative Decoding
authors: Peer Rheinboldt, Frédéric Berdoz, Roger Wattenhofer
year: 2026
id: arXiv:2606.03819
url: https://arxiv.org/abs/2606.03819
identity: verified 2026-12-11
depth: read
checked: 2026-12-09
bears_on: rows
one_line: Adds a small layer that sees the previous word to the released DFlash drafter, so draft trees hang together better; unquantized, on GPU.
---

## What it does

A SwiGLU layer takes DFlash's state at each draft position plus the embedding of the previous draft word, and corrects the state. DFlash's own scores first pick the top 16 words per position; the layer and the target's output head then rescore every one of them in parallel, and a best-first tree is built. The released DFlash checkpoint is fine-tuned together with the layer.

## Setup

Qwen3 4B, 8B and Coder 30B, BF16, GH200, batch 1. Block 16, trees of 16 to 64 nodes and more. 64 samples from each of MATH-500, GSM8K, HumanEval, MBPP and MT-Bench, temperatures 0 and 1.

## Numbers

- +7.5% tokens per round and +3.9% speedup at 16 tree nodes; +12.4% and +9.1% at 64: TreeFlash over DDTree, average over three targets and both temperatures (Section 4.1)
- +10.2%: tokens per round over DDTree on MT-Bench at 64 nodes (Section 4.1)
- 7.7 DDTree, 7.9 linear add-on, 8.6 with the DFlash weights frozen, 8.6 full: mean tokens per round, Qwen3-4B, 64 nodes, temperature 0 (Table 3)
- 4.9 DDTree, 5.0 linear add-on, 5.4 with the DFlash weights frozen, 5.4 full: the same on MT-Bench (Table 3)
- +125M, +251M, +63M: parameters added for Qwen3 4B, 8B and Coder 30B (Section 4)
- 100k samples, one epoch: training data (Section 4)
- 7.6 against 7.7: mean tokens per round after fine-tuning DFlash with no add-on, against the released checkpoint: no gain (Table 3)

## Limits the paper states

- Single-batch only; quantization and multi-batch serving are untested.
- Starts from a DFlash checkpoint; longer fine-tuning of it may degrade the first-stage candidates.
- Trained on correct previous words, used on drafted ones.
- Qwen-family models only.

## Answers to our questions

- What does the add-on see and produce? The drafter block's state and the previous word's embedding in, a corrected state out; the target's full output head is then applied a second time, to 1 + M(block size - 1) nodes. (Equation 1, Section 3, Figure 8)
- Is the number of drafter layers varied? No; nor is the add-on's width. (Section 4.2)
- Quantized target, or memory-bound hardware? Neither is tested. Quantization is listed as untested; all runs are BF16 on GH200. (Limitations, Section 4)

## What it means for us

The closest work to card H33: an add-on that sees the previous word, on DFlash, for trees. The idea is not ours. Two things are useful. Training only the add-on, with DFlash frozen, keeps nearly all the gain, so a first pilot is cheap. And its add-on is built for a GPU: on our chip it adds 251M weights and re-reads the target's output head. The weak "linear" variant is not evidence about DSpark's word table: it is tied to the model's embeddings and was trained differently.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: TreeFlash
- As recorded (venue, year): not recorded
- Repo says: 'a search summary of TreeFlash quotes +4% over DDTree' (README); CLAIMS A12 repeats it.
- Numbers the repo attributes to it (unverified): '+4% over DDTree' (README, CLAIMS A12)
- How the repo got this: README: 'a search summary of TreeFlash ...'; 'None of those papers was read in full.'

## Cited in

- CLAIMS.md
- research/make_rows_pay_20261130/README.md

## Source log

- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-01: arXiv returned this title for 2606.03819 (lab/fetch.py); nothing was read.
- 2026-12-01: merged with the stub that the repo had under this name; one record per paper.
- 2026-12-09: full text read at https://arxiv.org/html/2606.03819; a second reader confirmed 7 of 7 numbers; sections seen: all, figures not viewed
- 2026-12-11: arXiv returned this title for 2606.03819 (lab/fetch.py); nothing was read.
