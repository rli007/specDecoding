---
key: kv-quality-recovery
title: Quality Recovery for Quantized KV Caches via Low-Rank Attention Adaptation
authors: Seifeldin Abdellatif
year: 2026
id: arXiv:2609.04263
url: https://arxiv.org/abs/2609.04263
identity: verified 2026-12-11
depth: read
checked: 2026-11-30
bears_on: verification, acceptance, quantization
one_line: It adapts low-rank attention projections to recover perplexity lost from quantized KV caches while the packed cache stays in use.
---

## What it does

The paper is about post-training quality recovery for quantized KV caches, not speculative decoding. The base model and quantizer stay fixed, and only low-rank (LoRA-style) Q/K/V projection adapters are trained. Training distills the float-cache model (teacher: adapters off, no quantized cache) into a student that runs with adapters on and a physically bit-packed KV cache, minimizing KL divergence (Section 3.3, Eq. 4). A straight-through estimator passes gradients through the hard quantization step. The adapters change the queries and keys/values that feed the fixed cache format, so the cache storage itself is unchanged. The adapters are then either merged into dense weights (dense base, TinyLlama) or kept as an explicit branch (NF4 base, Gemma and Llama-3.1), which adds MACs per token (Section 3.4). The paper does not claim a speed or traffic reduction; it says fused-kernel benchmarks would be needed for that.

## Setup

Models: TinyLlama-1.1B (FP16 base, WikiText-2 evaluation, WikiText-103 calibration); Gemma-4-12B (frozen NF4 base, WikiText-103; RULER subset); Llama-3.1-8B (frozen NF4 base, used for placement ablations and KIVI/KVarN transfer). Cache precision: 2-, 4- and 8-bit affine (group size 64) and symmetric caches, plus KIVI K2V2 and KVarN K4V2 formats. Hardware: not stated. Serving stack: not stated beyond "framework attention rather than a fused low-bit kernel" (Section 3.1). Baselines: floating cache (teacher) and the unadapted packed cache; for placement, Q, K, QK vs QKV at matched budgets. Datasets: WikiText-2, WikiText-103 (perplexity); associative NIAH (own synthetic suite, 90-180 cases); official RULER subset (4 of 13 tasks, 25 examples per task-length cell, Gemma only). No speculative decoding, draft model, or serving benchmark.

## Numbers

- Tiny QKV 4-bit affine: float 10.3988, packed 10.7228, adapted 10.5471 +/- 0.0080; recovery 54.24 +/- 2.47 %: held-out WikiText-2 perplexity, recovery of the packed-cache gap, TinyLlama-1.1B, three seeds; baseline is the unadapted packed cache (Section 5.1, Table 1)
- Gemma QK 4-bit affine (NF4 base): float 26.5067, packed 27.6208, adapted 26.7745 +/- 0.0450; recovery 75.96 +/- 4.04 %: held-out WikiText-103 perplexity, recovery of the packed-cache gap, Gemma-4-12B, three seeds (Section 5.1, Table 1)
- Llama-3.1-8B NF4 base, QKV vs QK: recovery 63.21 % (PPL 8.9034) vs 44.01 % (PPL 8.9472); float 8.8195, packed 9.0475: placement ablation at near-matched adapter budgets, one seed; QK is the strongest comparison baseline for the QKV headline (Section 5.2, Table 2)
- TinyLlama 4-bit QKV placement: QKV 56.95 % recovery (PPL 10.5383) vs QK 44.47 % (PPL 10.5787); QKV repeated over three seeds gives 56.95, 52.12, 53.64 %: recovery at matched budgets, TinyLlama, 4-bit affine (Section 5.2, Table 2)
- KIVI K2V2 on Llama-3.1-8B NF4 base: test PPL 6.6637 float, 7.1586 unadapted, 6.8596 adapted (5M-token checkpoint); recovery 60.42 %: held-out test perplexity, one validation-selected run, KIVI cache format (Section 5.3, Figure 2 (values in text))
- KVarN K4V2 on Llama-3.1-8B NF4 base: unadapted 6.7076, adapted 6.6911 (20M-token checkpoint); recovery 37.61 %: held-out test perplexity, one run, KVarN cache format; the unadapted gap is small (6.6637 float) (Section 5.3)
- Affine 2-bit, 20M-token QKV rank 48: packed 576.1030, adapted 11.4000 +/- 0.0059, float 10.3988; recovery 99.823 %: TinyLlama 2-bit perplexity, three seeds; the unadapted 2-bit cache is the baseline (Section 5.4, Table 3)
- Affine 2-bit NIAH, 180 fresh cases: float 170/180, packed 0/180, adapted 11, 12, 11 (three seeds); accuracy 6.1-6.7 %: associative retrieval on TinyLlama, 2-bit, after the PPL recovery above (Section 5.5, Table 4)
- Affine 4-bit NIAH QKV: float 171/180, packed 163/180, adapted 168, 169, 167: associative retrieval on TinyLlama, 4-bit, three independently trained adapters (Section 5.5, Table 4)
- Gemma QK 4-bit NIAH: float 114/120, packed 112/120, adapted 116, 117, 115: associative retrieval on Gemma-4-12B, 4-bit (Section 5.5, Table 4)
- RULER 8-cell macro average on Gemma: floating 46.15, packed 42.80, adapted 48.33: official RULER subset (4 of 13 tasks), 25 examples per cell; single-needle declines (84/80 to 56 at 4K) (Section 5.5, Table 5)
- Gemma QK rank-32 adapter: 21.889M parameters (0.18 % of 12B); explicit branch adds 21.889M MACs per processed token: adapter size and per-token compute, NF4 base kept as an explicit branch (Section 3.4)
- Gemma optimizer skipped 158, 137, 139 non-finite updates out of 6,500 per seed: numerical limitation of the Gemma calibration run, seeds 0-2 (Section 5.1)

## Limits the paper states

- The paper says NIAH and the four-task RULER subset measure synthetic behavior, not broad downstream performance (Section 6).
- Three model families do not establish universality; Gemma has no placement sweep (Section 6).
- Placement, KIVI and KVarN results use one seed; the paper says these do not quantify variance or support quantizer comparisons (Sections 5.2, 5.3, 6).
- The paper says end-to-end fused-kernel benchmarks would be needed to map the added arithmetic to latency, traffic, energy or throughput (Section 6; Section 3.4).
- Reconstruction feeds framework attention, not a fused low-bit kernel (Section 3.1).
- Compatibility with other outlier, layer-mixed and learned-state methods is described as theoretical (Section 6).
- The recovery metric is unstable when the packed-minus-float gap is near zero; the 8-bit ratio of 121 % is flagged as not informative (Sections 4, 5.4).
- 2-bit adapted retrieval remains far from floating (6.1-6.7 % vs 94.4 %) even after PPL nearly matches floating (Section 5.5, Section 6).
- Gemma's optimizer skipped a small fraction of non-finite updates (Section 5.1).
- Calibration budgets differ across models, so cross-model differences are not a controlled comparison (Section 4).

## Answers to our questions

- 1. Passes over target weights per decoding round; does the method reduce target work per accepted token? Not stated. The paper has no decoding round, no speculative decoding and no count of weight passes. Its method reduces KV-cache memory (2- and 4-bit packed caches, Section 3.1) and adds adapter MACs per token (Section 3.4). It does not skip layers, sparsify, or verify periodically. (Sections 3.1, 3.4; no decoding-round analysis anywhere in the paper)
- 2. How many candidate tokens (tree nodes or rows) does one verification pass check, and how are they chosen? Not stated. The paper has no candidate tokens, tree or verification pass. (Not in the paper (whole text))
- 3. Is the output identical to the target's own output (lossless), or approximate? How is quality measured and how much is lost? Approximate. The paper does not claim losslessness. Quality is held-out perplexity against the float-cache model, with recovery R = 100 (Pq - Pa)/(Pq - Pf) (Eq. 6), plus NIAH and RULER. Residual loss after adaptation: Gemma 26.7745 vs 26.5067 float (4-bit); TinyLlama 2-bit 11.4000 vs 10.3988 float. (Section 4 (Recovery metric, Eq. 6); Section 5.1, Table 1; Section 5.4, Table 3)
- 4. What is the drafter (size, passes per round, extra parameters), and how much does drafting cost relative to the target? Not stated. The paper has no drafter. The only added parameters are LoRA-style Q/K/V adapters on the model being served: 21.889M for Gemma QK rank-32, and 9.191M for TinyLlama 2-bit rank-48 QKV. These are a fixed per-token cost, not a draft model. (Section 3.4)
- 5. Which target models, quantization formats and hardware were measured? Is there a result on Llama-3.1-8B or on a 4-bit target? Models: TinyLlama-1.1B (FP16 base), Gemma-4-12B (NF4 base) and Llama-3.1-8B (NF4 base). Cache formats: 2-, 4- and 8-bit affine and symmetric, KIVI K2V2 and KVarN K4V2. Yes, Llama-3.1-8B has results, with an NF4 (4-bit) base and 2-bit KIVI or 4-bit KVarN caches (placement and KIVI/KVarN transfer, one seed each). Hardware is not stated. (Section 4 (Main models; Established quantizers); Section 5.2, Table 2; Section 5.3, Figure 2)
- 6. What is the headline gain over its strongest baseline, and which baseline is that? The paper has no serving baseline. Its headline is perplexity-gap recovery against the unadapted packed cache: 54.24 % (TinyLlama, 4-bit QKV) and 75.96 % (Gemma, 4-bit QK). On the placement comparison the strongest alternative is QK: on Llama-3.1-8B, QKV reaches 63.21 % vs QK 44.01 %. (Section 5.1, Table 1; Section 5.2, Table 2)
- 7. Does the paper say how verification cost grows with the number of tokens verified at once, or does it treat verification as one flat cost? Not stated. The paper has no verification step. (Not in the paper (whole text))

## The repo's earlier statements, checked against the paper

- **confirmed**: KV quality recovery ('A later study'): 'A later study fits low-rank attention updates against a floating-cache teacher with the packed cache active.' (The teacher disables adapters and uses no quantized cache; the student enables adapters and the packed cache; the loss is KL(p_float || p_packed) (Section 3.3, Eq. 4). The paper's own description is of a post-training distillation, not of speculative decoding.)
- **confirmed**: 'On another model, perplexity recovered far more than retrieval accuracy.' (The paper shows this on TinyLlama at 2 bits, not on a second model: PPL recovery 99.823 % (Table 3) while associative NIAH is 11-12/180 adapted vs 170/180 float (Table 4; Section 5.4-5.5). The paper does not frame it as a comparison across models. At 4 bits the retrieval gains are modest but positive (Table 4: TinyLlama 163 to 167-169/180; Gemma 112 to 115-117/120).)

## What it means for us

The paper is about recovering quality of a quantized KV cache with post-training low-rank Q/K/V adapters. It does not describe speculative decoding, tree verification, drafting, or any change in target passes, rows per pass, or acceptance rule, and it reports no latency or throughput numbers. For the group, the only relevant facts are that 4-bit packed KV caches on Llama-3.1-8B (NF4 base) and Gemma-4-12B can recover much of the perplexity gap, while 2-bit recovers PPL but only a small share of retrieval accuracy.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: KV quality recovery ('A later study')
- As recorded (venue, year): not recorded
- Repo says: 'A later study fits low-rank attention updates against a floating-cache teacher with the packed cache active.' 'On another model, perplexity recovered far more than retrieval accuracy.'
- Numbers the repo attributes to it (unverified): 'On a frozen NF4 Llama-3.1-8B with 2-bit keys and values, it reports recovery of 60.42% of the held-out perplexity gap in one selected run' (Nov 30 table)
- How the repo got this: no per-paper statement (Nov 30 update header only)

## Cited in

- deliverables/dse_framing_20261027/related_work_index_2026-10-29.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2609.04263 (lab/fetch.py); nothing was read.
- 2026-11-30: full text read at https://arxiv.org/html/2609.04263v1; a second reader confirmed 13 of 13 numbers; sections seen: Full text read, from the abstract through the references; the page was not cut off. Section headings in order: Abstract; 1 Introduction; 2 Related Work (Cache quantization; Cache-error correction; Low-rank adaptation and evaluation); 3 Method (3.1 Physical incremental cache; 3.2 Quantizer interface and compatibility, with "Compatibility observation"; 3.3 Calibration objective; 3.4 Deployment overhead); 4 Experimental Protocol (Main models and training; Established quantizers; Two-bit capacity study; Evaluation; Recovery metric; Ablations; Synthetic retrieval); 5 Results (5.1 Three-seed quality recovery; 5.2 Where should the adapter be placed?; 5.3 Recovery transfers to KIVI and KVarN; 5.4 Bit width and adapter capacity; 5.5 Behavioral retrieval beyond perplexity); 6 Discussion and Limitations; 7 Conclusion; References. Figures 1-4 were seen only as captions and image links, not as plotted data. The page contained no instructions addressed to this reader.
- 2026-12-11: arXiv returned this title for 2609.04263 (lab/fetch.py); nothing was read.
