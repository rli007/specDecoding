---
key: redrafter
title: Recurrent Drafter for Fast Speculative Decoding in Large Language Models
authors: Yunfei Cheng, Aonan Zhang, Xuanyu Zhang et al.
year: 2024
id: arXiv:2403.09919
url: https://arxiv.org/abs/2403.09919
identity: verified 2026-12-11
depth: read
checked: 2026-12-09
bears_on: drafters
one_line: A one-layer recurrent drafter, shared across draft positions and fed by the target's last hidden state, with beam search; tested on an H100 and on Apple Silicon.
---

## What it does

The drafter is one recurrent layer, a few MLP layers with skip connections and a softmax, all shared across draft positions. It reads the target's last hidden state and the embedding of each drafted token. Beam search grows candidates, shared prefixes are merged into a tree, and the target verifies it in one pass. The drafter is trained to predict the target's next few tokens after ground-truth text; the target stays frozen.

## Setup

Vicuna 7B, 13B and 33B, mostly greedy, on MT-Bench and AlpacaEval. PyTorch on an H100, against Medusa and EAGLE; MLX on M1 Max (7B only) and M2 Ultra with beam length 4.

## Numbers

- 2.80x at 4.20 tokens per step, vs EAGLE 2.69x at 3.96 and Medusa 2.39x at 2.55: Vicuna 7B on MT-Bench, H100; beam width not stated (Table 1)
- 2.61x at 3.87 tokens per step, vs EAGLE 2.80x at 3.71: Vicuna 33B on MT-Bench, H100: more tokens, less speed (Table 1)
- 2.73 at beam width 4, 3.09 at 16, 3.58 at 64: tokens per step with distillation, Vicuna 7B, batch 1; dataset not stated, and the 64-beam value is below Table 1's 4.20 without explanation (Table 4)
- 2.15 at beam width 1, 2.44 at 4: tokens per step on Apple Silicon, Vicuna 7B, beam length 4 (Table 2)
- 1.52x on M2 Ultra at beam width 3, 1.32x on M1 Max at beam width 1: best on-device speedup, Vicuna 7B (Table 2 (the prose of Section 4.2 says 1.37x on M1 Max))
- 2.28x at 1.33 tokens/s: best on-device speedup, Vicuna 33B on M2 Ultra, which the authors think is dominated by memory swapping (Table 2 and Section 4.2)
- 30% to 60%: draft tokens removed by merging shared beam prefixes, beam length 5, beam widths 5 to 70 (Section 4.3.2)
- about 10%: gain in speedup and tokens per step from training on the target's predicted next tokens instead of the ground truth (Section 4.3.3)

## Limits the paper states

- On-device speedup peaks at narrow beams (1 on M1 Max, 3 on M2 Ultra for 7B), while H100 runs favour 50 or more (Section A.2.1).
- Beam length is limited by the length used in training, 5 (Section A.2.1).
- More complex recurrent designs are left to future work (Section 3.1).

## Answers to our questions

- How big is the drafter, in parameters or bytes? Not stated. (Section 3.1)
- Is the drafter sized for memory bandwidth or held on chip? No. It names memory bandwidth as the bottleneck it relieves and tunes beam width to the hardware, but drafter size is not varied. (Sections 1 and 4.2)
- How many tokens per round at about 24 tree rows? Not stated per row. Beams of 4 to 16 give 2.73 to 3.09 tokens per step with distillation on Vicuna 7B; the count after merging shared prefixes is not given for these. (Table 4)
- How does it compare with EAGLE-3 or DFlash? Not compared; both are later. Baselines are Medusa and EAGLE. (Table 1)
- Quantized target, or Llama-3.1-8B? No Llama-3.1. Vicuna 7B, 13B and 33B. The appendix says 4-bit speeds up MLX programs; no quantized ReDrafter result is given. (Sections 4 and A.2.2)
- One drafter pass per draft token? Yes: one recurrent step and one softmax over the beam per draft position, up to about 5. (Sections 3.1, 3.2, A.2.1)

## What it means for us

A small recurrent drafter for memory-bound devices is published, so card H27 cannot claim that. Never asked here: how many bytes a drafter should be; the drafter's size is not even reported. A weak warning for a purely recurrent design: beams of 4 to 16, which bracket our 24 rows, commit 2.73 to 3.09 tokens per step (Vicuna 7B). It is weak because the model differs, the dataset is not stated, and the rows come from beam search rather than from a probability-ordered tree. Later drafters keep a parallel block and add a small previous-token or recurrent head (dspark, dominotree).

## Source log

- 2026-12-09: full text read at https://arxiv.org/html/2403.09919v5; a second reader confirmed 8 of 8 numbers and corrected the description; sections seen: all, figures not viewed
- 2026-12-09: arXiv returned this title for 2403.09919 (lab/fetch.py); nothing was read.
- 2026-12-11: arXiv returned this title for 2403.09919 (lab/fetch.py); nothing was read.
