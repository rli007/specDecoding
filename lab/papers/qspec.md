---
key: qspec
title: QSpec: Speculative Decoding with Complementary Quantization Schemes
authors: Juntao Zhao, Wenhao Lu, Sheng Wang et al.
year: 2024
id: arXiv:2410.11305
url: https://arxiv.org/abs/2410.11305
identity: verified 2026-12-11
depth: read
checked: 2026-11-30
bears_on: quantization, verification
one_line: QSpec is a self-speculative scheme that drafts with low-precision quantization and verifies with higher-precision weight-only quantization, reusing weights and KV cache.
---

## What it does

Corrected by the second reader: Most of the summary is supported by the verbatim text. Sec 3.1 (Acceptance Policy): drafted tokens are accepted only when top-1 tokens coincide; on rejection the rest are discarded and the token is 'resampled according to the distribution' from the verifier (greedy in the experiments). Sec 3.1 (KV Cache Overwriting): W4A16 KV entries overwrite W4A4 entries for accepted tokens. Sec 3.2: the paper says tree-structured drafting becomes compute-bound in batched serving and that QSpec 'avoids tree structures'; it does not use the phrase 'linear chain'. Sec 4.3 attributes the speedup to 'fast drafting and parallel verifying'. Remove the final sentence ('does not reduce the number of weight reads per round, skip layers, or use sparsity'): the read text does not address weight reads, layer skipping or sparsity, so it is unsupported by what was read. (The first reader had written: QSpec uses one weight-quantized model (W4A16 target, 4-bit weights) that runs in two activation modes. A low-activation-precision mode (W4A4) drafts gamma tokens, and the high-precision mode (W4A16) verifies all of them in one parallel forward pass. Verification uses greedy top-1 matching: a drafted token is kept only if it equals the verifier's top-1; the first mismatch is replaced by the verifier's token and the rest are discarded (Sec. 3.1, Acceptance Policy). Because weights are shared, there is no separate draft model and no extra weights. For accepted tokens, the verifier's higher-precision KV cache entries overwrite the draft's KV entries (Sec. 3.1, KV Cache Overwriting). The claimed speedup comes from running drafting at W4A4 compute speed and verifying several tokens in parallel. The method does not reduce the number of weight reads per round, skip layers, or use sparsity. The paper argues that tree-structured drafting (as in EAGLE) becomes compute-bound in batched serving, so QSpec uses a linear chain instead (Sec. 3.2).)

## Setup

Target: W4A16 (4-bit weights, FP16 activations), using AWQ-style dequantization (Sec. 4.1). Draft: the same weights run with W4A4 activations; no separate model. Base 4-bit methods: Atom and QuaRot, group size 128 (Sec. 4.1). Default gamma = 3 (Sec. 4.1). Models named in Sec. 4.1: Llama3.2-3B, Llama2-7B, Llama3-8B-Instruct, Llama2-13B. Llama3-8B-Instruct is also used in the Sec. 2 motivation study. Hardware: a node with four NVIDIA L20 GPUs (48 GB each), CUDA 12.5 (Sec. 4.1). Serving stack: Atom's system with FlashInfer and ORCA-style continuous batching; batch sizes 8 to 32, greedy sampling throughout (Sec. 4.1). Baselines: W4A4, W4A16, W16A16 (Atom and QuaRot); EAGLE with an FP16 draft and EAGLE-Quant (W4A16) target (Sec. 4.1). Datasets, from Sec. 4.1: PIQA, WinoGrande, WikiText2, GSM8K, MATH, MBPP, HumanEval, plus ShareGPT and LMsys-1K for throughput. Not verified verbatim (summary only): an A100 vLLM integration, Llama-2-7b-chat and DeepSeek-R1-Distill-Qwen-14B results, WildChat/MT-Bench/GPQA.

## Numbers

- up to 1.64x: throughput of QSpec vs W4A16 (its own high-precision baseline), Llama2-7B, batch 32, GSM8K, 441.8 vs 268.9 token/s (Table 4 (Sec. 4.3 text cites the peak); also Abstract)
- 1.38x average: throughput of QSpec vs W4A16, averaged across all model sizes, batch sizes and datasets in Table 4 (Section 4.3 (text))
- up to 1.55x: QSpec vs state-of-the-art speculative decoding (EAGLE, per the paper's comparison) in batched settings (Abstract only; the supporting table was not read verbatim)
- 1.41x (GSM8K), 1.35x (HumanEval), 1.32x (LMsys-1k): QSpec vs W4A16 throughput, Llama3.2-3B, batch 8 (QSpec 594.1, 723.6, 738.8 vs W4A16 420.0, 535.7, 559.8 token/s) (Table 4, 3B block)
- Avg 1.58x / 1.39x / 1.36x: QSpec vs W4A16 average speedup across batch sizes for GSM8K / HumanEval / LMsys-1k, 7B model (Table 4, 7B block 'Avg.' row)
- GSM8K 73.4 (W4A16) = 73.4 (QSpec) vs 54.7 (W4A4), Atom: EM on GSM8K (8-shot), Atom quantization; the model for Table 3 is not named in the verbatim text read (Table 3, Atom rows)
- MBPP 42.0 (W4A16) vs 40.5 (QSpec) vs 33.0 (W4A4), Atom: Pass@1 fidelity; QSpec is below W4A16 on MBPP by 1.5 points (Table 3, Atom rows)
- MATH 24.7 (W4A16) = 24.7 (QSpec) vs 12.3 (W4A4), printed as -51.11%, QuaRot: EM on MATH; QSpec matches W4A16 while W4A4 drops sharply (Table 3, QuaRot rows; Sec. 4.2 text)
- GSM8K 79.0 (W16A16), 73.4 (W4A16, -7.09%), 54.2 (W4A4, -31.39%): Motivation: Atom quantization on GSM8K (8-shot EM) (Table 1, Sec. 2.1)
- gamma = 3: default draft token length in the implementation (Section 4.1 (Implementations))
- Mostly above 80%: token prediction probabilities of W4A4 and W4A16 on the GSM8K test set; few rejected tokens (Sec. 2.2 and Figure 2 (text, not a table))

## Not confirmed

A second reading could not find these on the page. Do not quote them.

- 26.5%-30.6% latency reduction: Only in the model-generated summary of the unread part; not checked verbatim (Section 4.3 (not read verbatim))

## Limits the paper states

- Stated in the verbatim Sec. 4.3: larger-model speedup needs more validation, which the authors defer to future work because of resource constraints.
- Stated in Sec. 4.2 (verbatim): QSpec's small fidelity differences from W4A16 may come from PyTorch non-determinism or ties in top-1 probability; Table 3 shows QSpec below W4A16 on MBPP (40.5 vs 42.0, Atom).
- Stated in the unread Sec. 7.2 (from summary only): gains depend on high acceptance rate; benefit is clearest at small-to-moderate batch sizes; weaker for single-request decoding where other methods are optimized.
- From summary only (A.4/A.5, not verified): the vLLM integration is partial, EAGLE could not be reproduced there, and cold-start auto-tuning adds delay.
- The paper does not state a formal losslessness guarantee; the abstract's 'without quality degradation' is backed by benchmark scores (Table 3), not a token-exact proof.

## Answers to our questions

- 1. Passes over target weights per round; does the method reduce target work per accepted token? Each round has gamma sequential low-precision draft steps (default gamma = 3) followed by one parallel W4A16 verification forward pass over the drafted tokens. Both modes use the same 4-bit weights, so weight reads per round are not reduced. The paper describes no skipped layers, sparsity, or periodic verification. The saving comes from W4A4 compute on the draft steps and from parallel verification. The paper does not count weight bytes per round (this reading is mine, from the method description). (Sec. 3.1 (Draft Phase, Verify Phase: 'single forward pass'); Sec. 4.1 (gamma = 3))
- 2. Candidate tokens per verification pass; how chosen? One linear chain of gamma tokens (3 by default), not a tree. The chain is built greedily: each draft token is the W4A4 model's top-1 given the previous draft tokens. The verifier checks all of them in one pass and supplies one extra token from its own distribution. The paper says it avoids tree structures to keep verification cost low in batched serving. (Sec. 3.1 (Draft Phase, Verify Phase); Sec. 3.2 (Batch serving efficiency); Sec. 4.1)
- 3. Lossless or approximate? How is quality measured and how much is lost? The acceptance rule is greedy top-1 agreement with the verifier, and all experiments use greedy sampling. The paper does not claim a formal losslessness proof. Quality is measured by benchmark accuracy against W4A16 (Table 3). QSpec matches W4A16 on several tasks but is below it on MBPP (40.5 vs 42.0 for Atom). The paper attributes small differences to non-determinism or ties. The paper does not test sampled decoding. (Sec. 3.1 (Acceptance Policy); Sec. 4.1 (greedy sampling); Sec. 4.2 and Table 3)
- 4. Drafter: size, passes per round, extra parameters, cost relative to target? There is no separate drafter. The draft is the same quantized model run with W4A4 activations, so it has no extra parameters and no extra memory for weights. It runs gamma sequential passes per round. The paper gives no numeric draft-to-target cost ratio. Eq. 3 has a drafting-cost term C_d but no measured values. The per-round latency split in Figure 4 was not read verbatim. (Sec. 3.1 (Draft Phase, KV Cache Overwriting, Table 2); Sec. 3.2 (Eq. 3))
- 5. Target models, quantization formats, hardware; any Llama-3.1-8B or 4-bit target result? Targets named in Sec. 4.1: Llama3.2-3B, Llama2-7B, Llama3-8B-Instruct, Llama2-13B. The target is 4-bit weight, with W4A4 draft and W4A16 verify, on Atom and QuaRot (group size 128). Hardware: four NVIDIA L20 48 GB GPUs, CUDA 12.5. No Llama-3.1-8B result was seen. The 4-bit target is the W4A16 weight-only case, with FP16 activations. (Sec. 4.1 (Models, Implementations))
- 6. Headline gain over strongest baseline; which baseline? Headline: up to 1.64x throughput over W4A16, which is the paper's high-precision quantized baseline, not a speculative-decoding method. Against speculative decoding, the abstract claims up to 1.55x in batched settings; that is EAGLE's comparison, and the supporting table was not read verbatim. Average gain over W4A16 is 1.38x. (Abstract; Sec. 4.3 (text) and Table 4)
- 7. Does the paper model how verification cost grows with tokens verified, or treat it as flat? Neither a flat cost nor a measured curve. The paper gives a formula, Eq. 3, with verification cost C_p(k^(gamma-1); s+gamma) for a tree. It argues that tree verification scales poorly and enters the compute-bound regime in batched serving, while the flat-cost assumption holds only in single-request, memory-bound cases. It gives no measured verification-cost curve in the text read. (Sec. 3.2 (Cost Analysis; Batch serving efficiency))

## The repo's earlier statements, checked against the paper

- **partly wrong**: our description of the paper (Identity matches. The abstract says verification uses 'high-precision weight-only quantization', not higher activation precision as the Nov 30 table states. The abstract says draft and verify share weights and KV cache across stages, consistent with the self-drafting description. The 'GPU only' note is not stated in the abstract. The record's 'target drafts for itself in lower precision' is not worded in the abstract. The record's quoted phrase is not in the abstract.)
- **confirmed**: The target drafts for itself in lower precision, then verifies in higher precision. (Sec. 3 and Fig. 1: the same weight-quantized model drafts with W4A4 and verifies with W4A16. Strictly, the precision that changes is the activation precision; the weights stay 4-bit in both modes.)
- **not in the paper**: GPU only (All experiments were run on NVIDIA GPUs (four L20s, Sec. 4.1). The paper does not state that the method is GPU-only or restrict it to GPUs. The Appendix hardware (A100) was not verified.)
- **confirmed**: QSpec shares weights and KV between low-activation-precision drafting and higher-activation-precision verification. (Abstract: 'reuses both weights and KV cache across stages'. Sec. 3.1 (KV Cache Overwriting): for accepted tokens, the W4A16 KV cache overwrites the W4A4 draft cache, so KV is shared and also replaced, not only reused.)
- **corrected by the second reader**: the first reader's summary of the method (Most of the summary is supported by the verbatim text. Sec 3.1 (Acceptance Policy): drafted tokens are accepted only when top-1 tokens coincide; on rejection the rest are discarded and the token is 'resampled according to the distribution' from the verifier (greedy in the experiments). Sec 3.1 (KV Cache Overwriting): W4A16 KV entries overwrite W4A4 entries for accepted tokens. Sec 3.2: the paper says tree-structured drafting becomes compute-bound in batched serving and that QSpec 'avoids tree structures'; it does not use the phrase 'linear chain'. Sec 4.3 attributes the speedup to 'fast drafting and parallel verifying'. Remove the final sentence ('does not reduce the number of weight reads per round, skip layers, or use sparsity'): the read text does not address weight reads, layer skipping or sparsity, so it is unsupported by what was read.)

## What it means for us

The paper's speedup comes from running the drafting steps at W4A4 compute speed and verifying a linear chain of gamma = 3 tokens in one pass, not from fewer target weight reads, so the draft steps still stream the same 4-bit weights. Its verifier is W4A16 (4-bit weights, FP16 activations), which is close to your 4-bit target, but it was tested only on Llama-family 3B to 13B models on NVIDIA GPUs, not on Llama-3.1-8B or your accelerator. The paper argues that tree verification becomes compute-bound at large batch and uses a linear chain instead, but it gives no measured verification-cost curve, so your 64-row budget is not covered by this paper.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: QSpec [13]; QSpec
- As recorded (venue, year): EMNLP 2025 (J. Zhao, W. Lu, S. Wang, L. Kong, C. Wu; pp. 4779-4795 in references.bib); EMNLP 2025
- Repo says: Oct index (with QuantSpec): 'The target drafts for itself in lower precision, then verifies in higher precision.' 'GPU only'. Nov 30 table: 'QSpec shares weights and KV between low-activation-precision drafting and higher-activation-precision verification.'
- Repo says: 'Low-precision activation/weight drafting with higher-precision weight-only verification, sharing weights/cache' (notebook). 'Different activation precision for draft/verify, shared weights and cache reuse' (follow-up).
- Numbers the repo attributes to it (unverified): 'reports up to 1.64x' (docs notebook)
- Numbers the repo attributes to it (unverified): 'reports up to 1.64x' (notebook).
- How the repo got this: part6_related_work.md: 'The linked primary pages were checked'. Otherwise no statement.
- How the repo got this: no per-paper statement; file-level: 'The linked primary pages were checked' (Part 6).

## Cited in

- deliverables/dse_framing_20261027/formal_intro_latex/main.tex
- deliverables/dse_framing_20261027/formal_intro_latex/references.bib
- deliverables/dse_framing_20261027/formal_intro_review_2026-11-03.md
- deliverables/dse_framing_20261027/isca_isscc_introduction_v2.md
- deliverables/dse_framing_20261027/paper_draft_intro_methods_2026-10-28.md
- deliverables/dse_framing_20261027/paper_intro_methods_readable_2026-10-29.md
- deliverables/dse_framing_20261027/related_work_index_2026-10-29.md
- deliverables/research_map_20261027/report_index.json (mirror)
- docs/sd_quant_hardware_novelty_brief_2026-09-23.md
- docs/sd_quant_hardware_novelty_followup_2026-09-23.md
- docs/sd_quant_hardware_research_notebook_2026-09-23.md
- docs/sd_quant_hardware_research_statement_2026-09-23.md
- research/specmquant_20260929/research_notes.md
- research/specmquant_20260929/research_notes.md (outside assigned sources)
- research2/specmquant_20260929/briefing/briefing.html
- research2/specmquant_20260929/briefing/briefing.md
- research2/specmquant_20260929/briefing/part6_related_work.html
- research2/specmquant_20260929/briefing/part6_related_work.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2410.11305 (lab/fetch.py); nothing was read.
- 2026-11-30: full text read at https://arxiv.org/html/2410.11305v3; a second reader confirmed 11 of 12 numbers; sections seen: Read verbatim, in order: Abstract; 1 Introduction; 2 Motivation (2.1 Compromised Performance of Activation Quantization; 2.2 High-Similarity Token Predictions); 3 Method (3.1 QSpec, with Draft Phase, Verify Phase, Acceptance Policy, KV Cache Overwriting; 3.2 Advantages of High Acceptance Rate); 4 Experiments (4.1 General Setup, 4.2 Fidelity Evaluation, 4.3 Acceleration Evaluation, first part only). The fetch was cut at 39,956 of 92,918 characters, in the middle of Section 4.3. Everything after that point (rest of 4.3, 4.4 Ablation, 5 Related Work, 6 Conclusion, 7 Limitations, Appendices A-F) is known only from a model-generated summary of the page, not from verbatim text. Claims from that summary are marked below. The summary conflicts with the verbatim text: it gives an overall average of 1.28x and a Table 6 with an 8B row, while Section 4.3 verbatim says 1.38x on average and Table 4 has no 8B row. I did not rely on those summary figures.
- 2026-12-11: arXiv returned this title for 2410.11305 (lab/fetch.py); nothing was read.
