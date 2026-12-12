---
key: speq
title: From Quarter to All: Accelerating Speculative LLM Decoding via Floating-Point Exponent Remapping and Parameter Sharing
authors: Yushu Zhao, Yubin Qin, Yang Wang et al.
year: 2025
id: arXiv:2510.18525
url: https://arxiv.org/abs/2510.18525
identity: verified 2026-12-11
depth: read
checked: 2026-11-30
bears_on: hardware, quantization, drafters
one_line: It accelerates speculative decoding by building a quantized draft from the target's own weight bits and running draft and verify on one hardware array.
---

## What it does

SPEQ is a self-speculative decoder. The draft model is not a separate network: it is built from the FP16 weights of the target by a bit-sharing format (BSFP). The paper observes that the FP16 exponent field of nearly all linear weights stays in [0,15], so one exponent bit is unused (III-A). For each group of 128 weights, the middle three exponent bits are extracted and stored as an FP4 (E3M0) value with a per-group least-squares scale (III-B, Eq. 4). A remapping gives 9 and 11 their own codes, and the unused bit flags remapped values, so the 4-bit draft shares bits with the full FP16 model. Drafting runs up to L=16 tokens, and it stops early when the maximum draft probability falls below gamma=0.6 (III-C, V-B). The draft and the target share one KV cache. Verification is a single FP16 forward pass over the drafted tokens on the same reconfigurable 32x32 PE array (IV-A, IV-C). In quantized mode each PE takes three 5-bit weights and one FP16 activation and adds exponents; in full mode it is a standard FP16 MAC. Speed comes from cheap drafting on the shared array, a high accept rate (about 0.97), and no extra training or extra weight storage. The gains are reported on the paper's own accelerator model, not on a GPU.

## Setup

Target models (FP16 in all experiments): Llama3.1-8B, Vicuna-7B, Llama2-7B, Llama3.2-3B and Llama2-13B (V-A; Tables II and III). The abstract and conclusion say 15 LLMs, but the tables show five. Qwen2.5-7B appears only in the exponent analysis (III-A). Draft: 4-bit FP4 E3M0 with group size 128, derived from the target's own FP16 exponent bits (III-B); verification is FP16 (IV-A). BF16 models are converted to the FP16 layout, with exponents below 112 rounded up to 112 (IV-A). Hardware: a custom accelerator, synthesized, placed and routed in 28 nm CMOS, 500 MHz, 32x32 PE array, three 512 KB buffers, 6.3 mm2; power from VCS/Verdi simulation (IV-A, V-A, Table IV). Serving stack: not stated. Speedup baselines: FP16 autoregressive decoding; hardware quantization accelerators Olive [7] and Tender [9] at 4-bit and 8-bit. Speculative baselines (Vicuna-7B on MT-Bench only, V-D): Swift [18] and Medusa [1]. Datasets: MT-Bench, GSM8K (8-shot), HumanEval (V-A); WikiText-2 with sequence length 2048 for the perplexity study (III-B, Table I). Defaults: L=16, gamma=0.6 (V-B).

## Numbers

- 2.07x: SPEQ speedup over FP16 autoregressive decoding, mean of three tasks (the paper's headline; equals the Vicuna-7B row mean in Table III; the 5-model average is stated as 2.08x in V-B) (Abstract; V-C (Fig. 7); Table III)
- 1.53x and 1.45x: SPEQ speedup over 8-bit Olive and 8-bit Tender accelerators, respectively (4-bit Olive and Tender are shown grayed as severely degraded; SPEQ is said to be similar to 4-bit Olive) (V-C (Fig. 7); Abstract gives 1.53x and 1.45x)
- 1.74x (vs FP16); 1.35x and 1.32x (vs 8-bit Olive and Tender): energy efficiency of SPEQ (V-C (Fig. 8))
- 0.977 (mean over 5 LLMs); per model 0.970 Vicuna-7B, 0.985 Llama2-7B, 0.974 Llama3.1-8B, 0.965 Llama3.2-3B, 0.990 Llama2-13B: average draft accept rate across HumanEval, MT-Bench and GSM8K (Table II; V-B text)
- Llama3.1-8B: avg draft length 5.10 (HumanEval), 5.69 (MT-Bench), 5.31 (GSM8K): average draft length L per task (Table II)
- Llama3.1-8B: 2.01x (HumanEval), 2.08x (MT-Bench), 2.00x (GSM8K), mean 2.03x vs FP16: end-to-end speedup of SPEQ with the target in FP16, from the paper's accelerator model (Table III)
- Vicuna-7B on MT-Bench: 2.03x; the text says this surpasses Swift by 1.52x and Medusa by 1.05x, without extra training or memory: comparison with self-speculative (Swift) and head-based (Medusa) methods; the paper does not say clearly whether these ratios are speedup ratios (V-D (the paper cites Fig. 2(a) here, which the introduction describes as a memory breakdown))
- Llama3.1-8B wikitext2 perplexity: FP16 6.2; naive E3M0 shared draft 251.8; with remapping 10.5: draft-model quality without verification, showing why remapping is needed (Table I (III-B))
- 4-bit Olive: Llama2-7B perplexity 5.5 to 44.2; 4-bit Tender: 5.5 to 36.5: quality cost the paper cites for the quantized-accelerator baselines (V-A)
- 508 mW (quantize mode) vs 559 mW (full mode) at 500 MHz; 6.3 mm2 total: power of SPEQ in each mode; the paper reads this as high utilization in both modes (V-C (Table IV))
- L=16, gamma=0.6 default; ablation L from 4 to 20 and gamma from 0 to 0.8: draft-length and early-stop settings used for the reported speedups (V-B; V-E (Fig. 9))

## Limits the paper states

- The paper has no separate limitations section. The only limitation it states is that the best hyperparameters depend on model and task, and that the defaults L=16 and gamma=0.6 may not be the absolute optimum, though they are said to be comparable to the optimum (V-E).
- Results are from a simulated or synthesized accelerator (28 nm, 500 MHz), not measured on GPUs or any serving stack. The speedups are compared with accelerator baselines, not with GPU speculative decoding systems.
- Only FP16 targets are evaluated. No 4-bit target and no Llama-3.1-8B-on-4-bit result appears. The 4-bit draft is derived from FP16 exponent bits, which the paper says are the basis of the bit-sharing.
- The 'lossless' claim is not backed by a stated verification or acceptance rule (greedy vs sampling) and no output-quality metric on SPEQ's own outputs. The perplexity in Table I is for the draft, not the final output.
- The BF16 path rounds exponent values below 112 up to 112 before remapping (IV-A), which changes stored weights; the paper does not quantify any effect of that step on outputs.
- Outlier handling rescales tensors when max |W| > 2.0 and claims no performance degradation, with no numbers shown (III-A, Algorithm 1).
- Stated numbers are inconsistent in places: the abstract says 15 LLMs, but only five appear in Tables II and III; the headline 2.07x equals the Vicuna-7B row mean, while the five-model mean is 2.08x (V-B).
- The per-PE description in IV-C gives quantized-mode weights as 'one sign bit and 4 exponent bits' (5 bits each), while the abstract and III-B describe a 4-bit draft; the paper does not reconcile these.
- Fig. 7, Fig. 8 and Fig. 9 are images; their values (including the ablation grid) cannot be read from the text.

## Answers to our questions

- 1. Passes over target weights per round, and does the method reduce target work per accepted token? Not stated as a count. The speedup model (Eq. 2, III-B region) uses one verification time T_v per round and L drafting steps at cost T_d. The method is one FP16 verification pass per round, plus up to L draft steps that read 4-bit-style bit-shared weights (III-C, IV-C). It does not skip layers or verify partially. The only target-side reduction is that drafting uses the bit-shared low-precision weights, and the paper says the draft costs no extra storage (V-D). Whether draft steps re-read the full weight memory is not stated. (Section II-B (Eq. 1-2); III-C; IV-C; V-D)
- 2. How many candidate tokens does one verification pass check, and how are they chosen? A single linear draft chain, not a tree. Its maximum length is L=16 (V-B, V-E), and it stops early when the maximum draft probability falls below gamma=0.6 (III-C). The average draft length is 4.5 to 8.4 tokens per task across the five models (Table II). The paper says nothing about tree or branching candidates. (III-C; V-B; Table II; V-E)
- 3. Is the output identical to the target's output (lossless), or approximate? How is quality measured? The paper calls the method lossless in several places: the abstract ('remains lossless' for speculative decoding in general), I, and V-B ('the accuracy is the same as the full model'). No acceptance rule (greedy vs sampling) is given, and no output-quality metric is reported for SPEQ's final outputs. The quality numbers that appear (Table I) are perplexities of the 4-bit draft on WikiText-2, and the quantized baselines' perplexity changes (V-A). (Abstract; I; V-A; V-B; Table I (III-B))
- 4. What is the drafter (size, passes per round, extra parameters), and what does drafting cost relative to the target? The drafter is the target itself at reduced precision: a 4-bit FP4 E3M0 code with a group size of 128 and a scale per group, built from the target's FP16 exponent bits (III-B). It has no extra parameters and no extra KV cache (III-C). Passes per round: up to L=16 sequential draft steps. Relative cost: no numeric ratio of T_d to T_ar is given. The only cost figures are the mode powers, 508 mW (quantize) and 559 mW (full) at 500 MHz, with similar power in both modes (IV-C, V-C, Table IV). (III-B; III-C; IV-C; V-C; Table IV)
- 5. Which target models, quantization formats and hardware were measured? Any Llama-3.1-8B or 4-bit-target result? Targets (FP16): Llama3.1-8B, Vicuna-7B, Llama2-7B, Llama3.2-3B, Llama2-13B (V-A). Draft format: 4-bit FP4 E3M0 (III-B). Verification: FP16 (IV-A). Hardware: a simulated 28 nm accelerator at 500 MHz with a 32x32 PE array (IV-A, V-A, Table IV); no GPU. Llama3.1-8B results: Table I perplexity, Table II draft lengths and accept rates, Table III speedup (2.03x mean). No 4-bit target was evaluated. The 4-bit figures are for the draft, and the 4-bit baselines (Olive, Tender) are quantized-only accelerators. (V-A; Tables I-III; III-B; IV-A)
- 6. What is the headline gain over its strongest baseline, and which baseline is that? Headline: 2.07x speedup over the FP16 baseline (Abstract; V-C). Strongest quantized-accelerator baseline: 8-bit Olive, at 1.53x (V-C). Among speculative-decoding methods, the paper compares only on Vicuna-7B MT-Bench, reporting 2.03x and saying it surpasses Swift by 1.52x and Medusa by 1.05x, which is the closest of the two (V-D). The paper does not say whether these ratios are speedup-over-baseline figures, so they are quoted as printed. (Abstract; V-C (Fig. 7); V-D)
- 7. Does the paper say how verification cost grows with the number of tokens verified at once, or does it treat verification as one flat cost? Not stated. Verification appears as a single term T_v in Eq. 2 (II-B). V-C says a high accept rate and long drafts 'minimize the latency overhead of the verification process'. The paper gives no per-token verification cost, no scaling with draft length, and no timing for a verification pass with different L. The ablation over L from 4 to 20 (V-E) is only shown in Fig. 9, which is an image, so its values cannot be read. (II-B (Eq. 2); V-C; V-E (Fig. 9))

## The repo's earlier statements, checked against the paper

- **partly wrong**: our description of the paper (The page is the SPEQ paper, but its title is different from the short name in our record. The record's specifics (4-bit draft, 32x32 array, FP16 verification) do not appear in the abstract, and I did not open the full text to check them. The abstract does say the draft uses part of the full-model weight bits and that one reconfigurable PE array runs draft and verification passes. The page lists 8 authors, so the form 'et al.' is used.)
- **not in the paper**: SPEQ [17] (The paper does not number itself. Its reference [17] is Touvron et al., 'Llama 2' (arXiv:2307.09288), which is a model citation, not SPEQ. The bracketed number in our note does not match this paper's bibliography.)
- **confirmed**: SPEQ: '4-bit draft taken from the target's own FP16 weight bits.' (Abstract: the draft uses 'part of the full-model weight bits to form a quantized draft model'. Intro and III-B: a 4-bit draft is extracted from the FP16 exponent bits in BSFP format (E3M0, group size 128).)
- **confirmed**: One 32x32 array runs both. (IV-A: 'The reconfigurable PE array contains 32x32 PE units, which are capable of handling quantized forward and full forward.' IV-C gives it as 8 tiles of 128 PEs.)
- **confirmed**: Verify stays FP16. (IV-A: 'during the full forward pass, both the activations and weights are represented in FP16'. BF16 models are converted into the FP16 layout (S1E5M10) before running on the same array.)

## What it means for us

The paper covers a self-speculative draft built from the target's FP16 exponent bits, with one FP16 verification pass per round over a single chain of at most 16 tokens, and no tree. Reported gains (2.07x over FP16, 2.03x for Llama3.1-8B on its simulated accelerator) come from a 28 nm model at 500 MHz with an FP16 target, so they do not transfer directly to a 4-bit target or to our hardware. The method does not reduce target passes per round, and the paper gives no ratio of drafting cost to verification cost; its only cost figures are mode powers (508 mW draft, 559 mW full). The bit-sharing idea depends on FP16 exponent headroom, which the paper uses to fit a 4-bit draft; the paper does not test a 4-bit target, so nothing in it answers what survives quantization of the target.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: SPEQ [17]; SPEQ
- As recorded (venue, year): arXiv, 2025 (Y. Zhao et al.); 2025
- Repo says: '4-bit draft taken from the target's own FP16 weight bits. One 32x32 array runs both.' 'Verify stays FP16.'
- Repo says: 'Bit-sharing quantization plus reconfigurable draft/verify hardware'; 'Specialized representation and a 32x32 PE design' (notebook). 'Uses a subset of full-model weight bits for a quantized draft and a reconfigurable PE array for the two phases' (Part 6). Memory: 'nearest prior' for a nested bit-plane self-draft idea.
- Numbers the repo attributes to it (unverified): 32x32 array (index); 'reports 2.07x over FP16' (docs notebook)
- Numbers the repo attributes to it (unverified): 'reports 2.07x over FP16' (notebook).
- How the repo got this: part6_related_work.md: 'The linked primary pages were checked'. Otherwise no statement.
- How the repo got this: no per-paper statement; file-level: 'The linked primary pages were checked' (Part 6).

## Cited in

- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/sd-quant-hw-directions-2026-09-23.md
- deliverables/dse_framing_20261027/formal_intro_latex/references.bib
- deliverables/dse_framing_20261027/formal_intro_review_2026-11-03.md
- deliverables/dse_framing_20261027/isca_isscc_introduction_v2.md
- deliverables/dse_framing_20261027/paper_draft_intro_methods_2026-10-28.md
- deliverables/dse_framing_20261027/paper_intro_methods_readable_2026-10-29.md
- deliverables/dse_framing_20261027/related_work_index_2026-10-29.md
- deliverables/dse_framing_20261027/research_question_and_introduction.md
- deliverables/research_map_20261027/report_index.json (mirror)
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
- 2026-12-01: arXiv returned this title for 2510.18525 (lab/fetch.py); nothing was read.
- 2026-11-30: full text read at https://arxiv.org/html/2510.18525v1 (read in two fetches: characters 0-39956, then offset 39956 to the end of the paper text; the HTML page is the full text, with no fallback to the abstract needed); a second reader confirmed 11 of 11 numbers; sections seen: Read in full. Headings seen verbatim, in order: Abstract; I Introduction; II Background (II-A LLM Quantization, II-B Speculative Decoding); III SPEQ Algorithm (III-A Bit-level Underutilization in LLM Weights, III-B Bit-sharing Quantization, III-C Optimization for Speculative Decoding); IV SPEQ Hardware Accelerator (IV-A Overview, IV-B Decoder for BSFP, IV-C Reconfigurable PE Array); V Evaluation (V-A Experiment Setup, V-B LLM Benchmarks, V-C Hardware Accelerator Performance, V-D Comparison with Other Speculative Decoding Methods, V-E Ablation Study on Hyperparameter Settings); VI Conclusion; References [1]-[22]. Figures 1-9 are images; only their captions are text, so Fig. 7-9 and Fig. 9 ablation values are not readable. The first fetch was cut at character 39956 of 54262 and I read on from that offset to the end. Note: the model-written summary returned with the first fetch said Sections I-IV, V-A and V-B were missing. That is wrong; the verbatim text contains them, and I relied on the verbatim text only.
- 2026-12-11: arXiv returned this title for 2510.18525 (lab/fetch.py); nothing was read.
