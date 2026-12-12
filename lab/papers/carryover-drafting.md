---
key: carryover-drafting
title: Carryover Drafting: Recycling Rejected States for Speculative Decoding
authors: Jahyun Koo, Sunghyeon Woo, Jaeeun Kil et al.
year: 2026
id: arXiv:2609.14717
url: https://arxiv.org/abs/2609.14717
identity: verified 2026-12-11
depth: read
checked: 2026-12-01
bears_on: drafters, rows
one_line: Carryover Drafting lets a speculative drafter attend to recycled hidden states from rejected tokens as temporary context to improve its next draft.
---

## What it does

Carryover Drafting keeps the target hidden states of the rejected rows from each verification round (the positions after the accepted prefix) and feeds them to the drafter's next draft as read-only extra KV context. They go through the drafter's existing key and value projections, with one learned embedding added to tell them apart from accepted context. The rejected rows never enter the target's committed KV cache and do not replace accepted-token states. Each verification replaces the previous carried context, and full acceptance leaves it empty, so the extra context stays bounded at B rows per drafter layer (Section 2.1). Training uses parallel "draft–verify–draft" on recorded responses: 512 random anchors per response, a detached first draft verified by a frozen target gives the shifted anchor and the rejected states, and gradients flow only through the second draft (Section 2.2). The claimed speedup comes from a higher acceptance length τ per target pass, net of the added drafting latency; Section 2 gives a latency model where speedup needs "higher acceptance with low overhead". The paper does not claim fewer weight reads or FLOPs per token.

## Setup

Targets: Qwen3-4B and Gemma 4 12B (Section 3, "Targets and drafters"). Drafters: DFlash, and "Markov", a DSpark-derived semi-autoregressive drafter with a rank-256 first-order correction head; both use 5 drafter layers and 15 proposed tokens, and confidence scheduling is disabled to keep verification length fixed (Section 3). Each target regenerated the training responses. Training data: 500K prompts from UltraChat-200K and Magpie-Llama-3.1-Pro-300K-Filtered (Section 3). Baselines are autoregressive decoding, the baseline drafter with nothing carried over, and DFlash for the Markov comparison. Evaluation: Red Hat speculator benchmark, 844 prompts (164 HumanEval, 200 tool calling, 80 each for Math, MT-Bench, QA, RAG, summarization, translation), at T=0 and T=1 (Section 3). Hardware: 1 H200 GPU. Serving: vLLM (Section 3); Table 1 per-dataset speedup is offline-vLLM, and the Avg. speedup is a separate online-vLLM measurement (Table 1 caption); Table 2 sweeps concurrency 1 to 32 on a mixed workload. Precision: inference precision is not stated in the text I read. Training bf16 is stated only in the unverified summary.

## Numbers

- τ 3.78 → 4.14 (+9.4%); speedup 3.34× → 3.60× (+7.9%): Avg. over 844 prompts, T=0, Qwen3-4B DFlash, baseline → +Carryover, speedup over autoregressive decoding (Table 1, Avg. row)
- τ 4.33 → 4.85 (+11.8%); speedup 3.44× → 3.83× (+11.5%): Avg., T=0, Qwen3-4B Markov, baseline → +Carryover (Table 1, Avg. row)
- τ 3.65 → 4.03 (+10.3%); speedup 2.58× → 2.79× (+8.1%): Avg., T=0, Gemma 4 12B DFlash, baseline → +Carryover (Table 1, Avg. row)
- τ 4.13 → 4.74 (+14.7%); speedup 2.73× → 3.13× (+14.4%): Avg., T=0, Gemma 4 12B Markov, baseline → +Carryover (Table 1, Avg. row)
- τ 2.65 → 3.41 (+28.6%); speedup 1.94× → 2.50× (+28.8%): Translation, T=1, Qwen3-4B Markov, baseline → +Carryover (largest gains in the table) (Table 1, Transl. row; also Section 4.1 text)
- τ 2.96 → 2.99 (+1.1%): RAG, T=1, Qwen3-4B DFlash (smallest acceptance gain in the T=1 Qwen3-4B DFlash block) (Table 1, RAG row)
- AR 251; DFlash 837 → 903 (+7.9%); Markov 861 → 961 (+11.5%) tok/s: Output throughput at concurrency 1, T=0, Qwen3-4B, mixed 844-prompt workload, single H200 (Table 2)
- Markov 304 → 347 tok/s (+14.4%): Output throughput at concurrency 1, T=0, Gemma 4 12B Markov, baseline → +Carryover (Table 2)
- Markov 2,973 → 3,315 tok/s (+11.5%) at c=32; Qwen3-4B Markov 8,608 → 9,402 (+9.2%) at c=32: Throughput at high concurrency, T=0, baseline → +Carryover (Table 2)
- Target hidden states: τ 3.41 (+10.0%) HumanEval, 4.27 (+14.8%) Math, 2.70 (+9.6%) MT-Bench; baseline 3.10 / 3.72 / 2.46: Diagnostic probe, Qwen3-4B Markov, T=0, 6 epochs on about 40K examples; carrying target hidden states beats carrying draft-emitted tokens (3.05 / 3.76 / 2.41, −1.8% / +1.2% / −2.4%) (Table 3(a) and Section 4.3 text)
- Math τ 4.28 (+15.2%) with separate projector vs 4.27 (+14.8%) with carryover embedding; projector has 19.7M parameters: Interface ablation, Qwen3-4B Markov, T=0; the single embedding is the one kept (Table 3(b) and Section 4.3 text)
- 844 prompts; 15 proposed tokens; 512 anchors per response: Evaluation set size, draft block length, and training anchors per response (setup values, not results) (Section 3 (Evaluation, Targets and drafters); Section 2.2)

## Limits the paper states

- Section 4.3: the carried-information ablation 'does not completely isolate their individual contributions', because token hints and hidden states also enter the drafter differently.
- Section 4.3: the Table 3 probe is a diagnostic (6 epochs on about 40K examples, three benchmarks), not the main training setting.
- Section 3: confidence scheduling is disabled 'to keep verification length fixed', and Section 4.2 says the experiments 'use fixed verification lengths'; the results do not cover adaptive verification.
- Section 4.2: the speedup numbers include the carryover projection and attention overhead, but no separate overhead figure is reported in the text I read.
- Section 4.1 and the abstract: gains vary by dataset (RAG +1.1% vs translation +28.6% at T=1 on Qwen3-4B Markov, Table 1).
- UNVERIFIED, from the model-extracted summary of the unread part (Section 6 and later), not from verbatim text: the paper says confidence scheduling and tree verification were not evaluated (tree selection left to future work), and multi-round retention would need rollout-based training.

## Answers to our questions

- Q1: Does the method avoid reading some model weights for some tokens, and does it report measured latency or memory traffic, or only FLOPs? Not stated. The method does not skip any weights or units; it adds read-only KV rows for the drafter. The paper reports measured vLLM speedup and tok/s (Tables 1 and 2), not memory traffic, and it gives no FLOP counts in the text I read. Section 2 uses a latency model. (Section 2 (Acceptance and the cost of reuse); Tables 1 and 2; Section 3 (Evaluation))
- Q2: What agreement with the unmodified model is reported (token match, perplexity, task score), and at what sparsity or skip fraction? Not stated in the text I read. The quality metrics are acceptance length τ and speedup against autoregressive decoding (Table 1). Token-level recall against the target's top token is in Section 5.1, which I did not read verbatim. No skip fraction applies. (Table 1; Section 4.1; Section 5.1 (not read verbatim))
- Q3: Is the skipped set chosen before the layer's weights are read, or after part of the layer is computed? What does the predictor cost? Not applicable. There is no skipped set and no predictor. Carryover keeps all B rejected rows and adds one learned embedding. A separate projector alternative costs 19.7M parameters, but the paper does not use it. The overhead of the carried rows is not separated from the net speedup. (Section 2.1 (A lightweight recycling interface); Section 4.3 text and Table 3(b); Section 4.2)
- Q4: Does it keep the model frozen, or require training or fine-tuning, and how much? Target frozen; drafter fine-tuned. The target verifies drafts as a frozen model (Section 2.2). The drafter and its existing projections are fine-tuned along with the carryover embedding (Section 2.1). Training: 10 epochs for the baseline on 500K prompts, then 3 more epochs of Carryover from the baseline checkpoint (Section 3). Learning rate and batch size are in Table 4, which I did not read verbatim. (Section 2.1; Section 2.2; Section 3 (Training configuration))
- Q5: Is there a periodic or deferred full-model check that restores exact output, and how are rollbacks handled? No periodic or deferred full-model check is stated in the text I read. Rejected states are read-only context, replaced at each verification, and left empty on full acceptance. They do not enter the target KV cache. Exactness is handled by the per-round target verification; the detailed inference cache semantics are in Appendix A.1, which I did not read verbatim. (Section 2.1 (Equation 2 and the text after it); Section 2.2 ('Greedy verification'); Appendix A.1 (not read verbatim))
- Q6: Is anything measured on a quantized model (8 bits or fewer) or on memory-bandwidth-bound hardware? Not stated in the text I read. The only hardware named is one H200 GPU, and no quantized target is named. Training is described as bf16 only in the unverified summary, and inference precision is not stated. (Section 3 (Evaluation); no quantization mention in the text read)

## The repo's earlier statements, checked against the paper

- **confirmed**: Carryover Drafting reuses rejected verifier hidden states as temporary context so a speculative drafter can improve its next draft. (Section 2.1 says rejected states 'serve as additional read-only drafter context', and each verification replaces them (temporary). Table 1 shows higher acceptance length on the next draft across datasets. The claim covers the acceptance side only; the paper's speedup numbers are net of overhead.)

## What it means for us

The gain reported is a higher acceptance length per target verification pass, with rejected-row context of at most one block of B rows per drafter layer, read-only and kept out of the target's KV cache. The paper's experiments use a linear block of 15 proposed tokens with confidence scheduling disabled, so they do not show the effect on tree verification or on per-pass weight traffic. Nothing I read measures a quantized (4-bit) target or a memory-bandwidth-bound setting; the paper uses bf16 training and H200 vLLM runs, so the quantization question stays open. The paper does not separate the drafting cost of carried rows from the net speedup, so the cost to our roughly one-sixth drafting share cannot be read from it.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: Carryover Drafting [outside assigned sources]; Carryover Drafting
- As recorded (venue, year): not recorded
- Repo says: 'trains a drafter to use rejected target hidden states as temporary, explicitly marked context'; 'The paper explicitly leaves extension to multiple rejected tree branches open.'
- Repo says: 'conditions the next drafter on rejected target hidden states in temporary draft context' (batch1). 'The paper explicitly leaves extension to multiple rejected tree branches open' (useful_compute_directions).
- Numbers the repo attributes to it (unverified): '6.5-14.7%' useful-length gains and '7.9-14.4%' throughput gains over its own baselines
- Numbers the repo attributes to it (unverified): 'reports 6.5-14.7% acceptance improvements and 7.9-14.4% end-to-end speedups over its own baselines' (batch1; same ranges in useful_compute_directions).
- How the repo got this: no statement

## Cited in

- research2/specmquant_20260929/briefing/batch1_efficiency_analysis.md
- research2/specmquant_20260929/briefing/useful_compute_directions.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2609.14717 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-01: full text read at https://arxiv.org/html/2609.14717v1; a second reader confirmed 12 of 12 numbers; sections seen: Fetched https://arxiv.org/html/2609.14717v1 (HTTP 200, text/html, 84,411 characters). Verbatim text was read through character 39,956 (about 47%), and the cut is in Section 5.1 ("Controlling the decoding point"). Section headings seen verbatim, in order: Abstract; 1 Introduction; 2 Carryover Drafting (Preliminaries; Acceptance and the cost of reuse; 2.1 One-round reuse through the existing interface, with "A lightweight recycling interface"; 2.2 Parallel training on recorded target responses, with "Parallel draft–verify–draft" and Table 1); 3 Experimental setup (Targets and drafters; Training configuration; Evaluation); 4 Results (4.1 Acceptance across tasks and drafting regimes; 4.2 End-to-end speedup and throughput, with Table 2; 4.3 Carryover interface ablation, with Table 3, "What should be recycled?" and "How should rejected states be distinguished?"); 5 How do rejected states contribute to drafting? (5.1 heading, "Controlling the decoding point" partly). The rest (rest of 5.1, 5.2, 6 Discussion, 7 Related work, 8 Conclusion, Appendices A to F) was NOT read verbatim. The tool returned a model-extracted summary of that remainder, and it is untrusted. That summary says the page starts mid-paragraph in 5.1 and that Sections 1 to 4 are missing, and it says Table 1 values are not visible. Both statements are wrong, since the verbatim text shows Sections 1 to 4 and Table 1 in full. Numbers, limits and claims taken only from that summary are marked as unverified below. No instructions addressed to the reader were found in the page text. The abstract page was not fetched because the full text was read.
- 2026-12-11: arXiv returned this title for 2609.14717 (lab/fetch.py); nothing was read.
