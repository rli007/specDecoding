---
key: trispec-ternary-speculative-decoding-via
title: TriSpec: Ternary Speculative Decoding via Lightweight Proxy Verification
authors: Haoyun Jiang, Junqi He, Feng Hong et al.
year: 2026
id: arXiv:2601.23180
url: https://arxiv.org/abs/2601.23180
identity: verified 2026-12-11
depth: read
checked: 2026-12-09
bears_on: verification
one_line: A smaller model of the same family verifies drafts and fixes them itself when confident; the target is called only at low-margin words. Lossy, on GPU.
---

## What it does

An EAGLE-style drafter proposes a tree. A proxy (Qwen3-1.7B for a 32B target) verifies it first. If the proxy's top-two probability margin is at least 0.5 up to and including its first rejection, the round ends without the target. Otherwise the target verifies the part of the tree after the trusted prefix. In this default form words the proxy finalized are never revised; the next target pass processes them with that round's drafts to update its cache. An ablation re-checks the current round's words only (3.46x at 84.2%, against 3.55x at 84.0%).

## Setup

One A100 80GB, batch size 1. Qwen3-32B with a 1.7B proxy, DeepSeek-R1-Distill-Qwen-32B with 1.5B, DeepSeek-R1-Distill-LLaMA-70B with 8B; retrained HASS and EAGLE-3 drafters, depth 6, 60 draft tokens. Five reasoning and code sets, 100 questions each, plus SpecBench and others.

## Numbers

- 3.55x vs 2.85x, accuracy 84.2% vs 84.4%: EAGLE-3 with TriSpec vs EAGLE-3 alone, Qwen3 average over five sets, temperature 0 (Table 1)
- 3.36x vs 2.48x, accuracy 82.8% vs 83.4%: EAGLE-3 with TriSpec vs EAGLE-3 alone, 70B DeepSeek-R1-Distill-LLaMA (Table 1)
- 2.85x at 73.8% accuracy, vs 84.4% for the target: the 1.7B proxy alone, Qwen3 average (Table 1)
- 82% vs 68%: tokens where the 1.7B proxy, or the EAGLE-3 drafter, matches the 32B target, ShareGPT (Section 3.1)
- 6%: salient divergences of the proxy, judged neither acceptable to the target nor to a stronger model (Section 3.1)
- 21.38% to 9.95%: target calls per generated token, Qwen3 EAGLE-3 on MATH500, without and with TriSpec (Table 4)
- 2.96x at 84.2% (SpecCascade token rule) vs 2.85x at 84.4% (EAGLE-3): letting a draft word stand by its probability relative to the target's top word, alpha 0.2, Qwen3 average (Table 1 and Appendix B.2)
- 2.98x at 73.2%: trusting the EAGLE-3 drafter's own confidence (SpecCascade Chow rule), Qwen3 average (Table 1)
- 2.93x to 3.17x on GSM8K, 3.27x to 3.73x on MATH500: HASS without and with TriSpec, Llama-3.1-8B-Instruct with a 1B proxy (Table 9)
- 94.3% to 92.9% on GSM8K, 74.2% to 71.4% on MBPP: accuracy of EAGLE-3 without and with TriSpec on the full test sets, Qwen3 (Table 8)
- 6.4%: proxy share of total memory at 8k context (Table 7)

## Limits the paper states

- Gives up the exactness guarantee; behaviour on new tasks and models is not guaranteed (Appendix F).
- Confidence margins supply no distribution-free guarantee (Appendix D.2).
- Trusting a single-layer drafter's confidence, or the target's top-k, lost accuracy quickly; a same-family smaller model tolerated it at a suitable threshold (Appendix C.3, chains of 3, MATH500 only).
- Proxy and target must share a tokenizer (Appendix F).
- The 70B target's precision is not stated, though all inference is said to run on one A100 80GB (second reader's observation).

## Answers to our questions

- Is the output exactly the original model's? No; words the proxy finalizes are not checked. (Sections 3.2 and Appendix F)
- When does the original model run? In rounds where the proxy's margin falls below the threshold at or before its first rejection. (Section 3.2)
- Does the check pass also verify a fresh draft tree? In effect yes: the target pass takes uncached accepted words from earlier rounds together with the current round's drafts, less the trusted prefix. (Section 3.2, Appendix B.1)
- Does it choose the quantization recipe? No; the proxy is a smaller model, and quantization is not considered. (Section 3.1)
- May a near-tie word stand? At the proxy, a confident word stands unchecked. A rule based on the target's own scores is tried as a rival (SpecCascade token rule) and for small chains (top-k). (Table 1, Appendix C.3)
- What hardware, and is it memory-bound? A100 GPU; memory bandwidth is not analysed. (Appendix B.1)

## What it means for us

It takes the margin signal, calling the target only when a cheaper model is unsure, and one target pass over earlier words plus the current drafts. Left for us: judging those earlier words in that pass and rolling back, adding risk up across words rather than per word, and a 4-bit copy as the proxy, which it never tries. A 4-bit copy under TriSpec's rule is now the rival H32 must beat. Leniency judged by the target's own scores is not new: its SpecCascade token-rule row shows +0.11x at 0.2 points of accuracy with EAGLE-3 on Qwen3.

## Source log

- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-01: arXiv returned this title for 2601.23180 (lab/fetch.py); nothing was read.
- 2026-12-09: full text read at https://arxiv.org/html/2601.23180; a second reader confirmed 11 of 11 numbers and corrected the description; sections seen: main text and Appendices A to G
- 2026-12-11: arXiv returned this title for 2601.23180 (lab/fetch.py); nothing was read.
