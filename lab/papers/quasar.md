---
key: quasar
title: Quasar: Quantized Self-Speculative Acceleration for Rapid Inference via Memory-Efficient Verification
authors: Guang Huang, Zeyi Wen
year: 2026
id: arXiv:2603.01399
url: https://arxiv.org/abs/2603.01399
identity: verified 2026-12-11
depth: read
checked: 2026-11-30
bears_on: verification, quantization
one_line: Quasar quantizes only the verification step of self-speculative decoding to cut memory traffic and raise throughput, without training.
---

## What it does

Quasar keeps self-speculative drafting but replaces the BF16 target with a W8A8 (INT8 weights and activations) copy of the same model as the verifier. Its verify step is one parallel forward pass over the prefix plus the drafted tokens, and standard rejection sampling (Eqs. 2-3) accepts or corrects each token. SmoothQuant-style per-channel smoothing factors are computed offline, and activations are smoothed and quantized on the fly before INT8 GEMMs, with results dequantized to BF16 for the non-linear layers and softmax (Sec. 3.2-3.3). The stated speed mechanism is that loading INT8 weights halves weight memory traffic in a memory-bound verify pass (Sec. 3.2, Eqs. 11-12). The drafter in the experiments is prompt-lookup (n-gram) matching, which needs no trained parameters. The paper argues that its W8A8 verifier stays close enough to the BF16 target that acceptance length and downstream accuracy hold (Sec. 2.3, 3.4, 4.2); the KL claim in Sec. 3.4 is asserted, not measured.

## Setup

Target models: Qwen3-8B and OpenPangu-7B (Sec. 4.1). Draft: prompt-lookup (n-gram) drafter with prompt-lookup length adjusted between a minimum of 1 and a maximum of 4 (Sec. 4.1); no separate draft model. Precision: verifier W8A8 (INT8 weights and activations, SmoothQuant-based); the drafter is not quantized because it is a lookup. Hardware: a single Ascend 910B2 (64GB) NPU (Sec. 4.1). Serving stack: W8A8 "integrated into a vLLM-Ascend inference engine" (Sec. 4.1; the text says "NCLL", as printed). Baselines: Vanilla (standard vLLM autoregressive generation) and Ngram (prompt-lookup drafting with BF16 verification) (Sec. 4.1). Datasets: MT-bench, HumanEval, GSM8K, Alpaca, CNN/DM (Sec. 4.1). Accuracy benchmarks (MMLU-Pro, CEval, GPQA-Diamond, MATH-500, AIME24/25, LiveCodeBench, MBPP+ via lm-eval-harness) appear only in the model summary of the unread part, not verbatim.

## Numbers

- 1.28x (Quasar) vs 1.18x (Ngram), Vanilla 1.00x: Overall end-to-end speedup, Qwen3-8B, T=0 (Quasar is W8A8 verifier; Ngram is BF16 verifier) (Table 1 (Qwen3, T=0, Overall); Sec. 4.2 End-to-End Speedup; Abstract)
- LL 1.40 (Quasar) vs 1.33 (Ngram): Mean acceptance length, Qwen3-8B, T=0, overall (Table 1 (Qwen3, T=0, Overall); Sec. 4.2 Impact on Acceptance Length)
- 1.13x (Quasar) vs 1.08x (Ngram); LL 1.29 vs 1.27: Overall speedup and acceptance length, OpenPangu-7B, T=0 (Table 1 (OpenPangu, T=0, Overall); Sec. 4.2)
- 1.64x (Quasar) vs 1.43x (Ngram); LL 1.66 vs 1.47: GSM8K speedup and acceptance length, Qwen3-8B, T=0 (the largest gain in the table) (Table 1 (Qwen3, T=0, GSM8k); Sec. 4.2)
- 1.12x (Quasar) vs 1.07x (Ngram); LL 1.27 vs 1.24: Overall speedup and acceptance length, OpenPangu-7B, T=1 (Table 1 (OpenPangu, T=1, Overall))
- 1.23x (Quasar) vs 1.15x (Ngram); LL 1.36 vs 1.31: Average over all tasks, Qwen3-8B, T=1.0 (Table 2 (T=1.0 row))
- 1.28x (Quasar) vs 1.18x (Ngram); LL 1.40 vs 1.33 at T=0: Average over tasks, Qwen3-8B, across T=0 to T=1 (T=0 row matches Table 1) (Table 2 (T=0.0 row))
- 1.47x (Quasar) vs 1.28x (Ngram); LL 1.46 vs 1.43: Speedup and acceptance length, HumanEval-style sensitivity cell with lookup range K=(1,3) and gamma=5 (the peak cell; the table's dataset is not named in the visible text) (Table 3 (K=(1,3), gamma=5); Sec. 4.4 (RQ3))
- 1.42x (Quasar) vs 1.23x (Ngram); LL 1.59 vs 1.52: Same K=(1,3) setting at gamma=9, showing Quasar speedup falls from its gamma=5 peak (Table 3 (K=(1,3), gamma=9); Sec. 4.4)
- reduces memory access volume by 50% (INT8 vs BF16 weights): Design-level claim about weight memory traffic per verify pass; a derivation from byte width, not a measured result (Sec. 3.2 Quantized Inference (after Eq. 8); Eqs. 11-12 in Sec. 3.4)

## Not confirmed

A second reading could not find these on the page. Do not quote them.

- 1.28x vs 1.18x: Derived by the reviewer (not printed in the paper): Quasar over Ngram on Qwen3-8B, T=0 overall, about 1.08x relative (Computed from Table 1 (Qwen3, T=0, Overall))

## Limits the paper states

- Not read verbatim: the paper's own limitations section (Sec. 5-6) lies in the unread part. The model summary of that part says the gains depend on how closely the quantized verifier matches the original distribution, that complex reasoning may lower acceptance rate, that the implementation relies on optimized INT8 kernels (portability), and that 4-bit/2-bit verification, dynamic precision, and tree-based speculation are future work. Treat these as unverified.
- Sec. 3.4 asserts that the SmoothQuant variant keeps KL divergence to the original 'negligible'; no KL number appears in the verbatim text.
- Sec. 3.1 Verification ('single parallel forward pass') and Sec. 3.3 'Lossless Rejection Sampling' argue losslessness relative to the dequantized W8A8 verifier, not to the BF16 model; the verbatim text reports no token-level match rate between W8A8 and BF16 outputs.
- Only Qwen3-8B and OpenPangu-7B appear in the verbatim text. No Llama-3.1-8B result and no 4-bit result appear in what I read.
- Hardware is a single Ascend 910B2 NPU, not a GPU; INT8 tensor-core framing in Sec. 3.3 may not transfer to other hardware.
- Table 3 dataset is not named in the verbatim text, so the K=(1,3) cell cannot be assigned to a task.
- Baseline gains are measured against the Ngram (prompt-lookup, BF16 verify) baseline, not against any tree-based or EAGLE-style drafter; the paper's own Table 1 only compares against Vanilla and Ngram.

## Answers to our questions

- 1. How many passes over the target model's weights does one decoding round take, and does the method reduce target work per accepted token (skipped layers, sparsity, lower precision, partial or periodic verification)? One parallel forward pass over the prefix plus the drafted tokens per round: the target 'performs a single parallel forward pass' (Sec. 3.1, Verification). Target work per token is reduced only by lower precision: W8A8 weights 'reduce memory access volume by 50%' versus BF16 (Sec. 3.2). The verbatim text describes no skipped layers, sparsity, or partial or periodic verification. (Sec. 3.1 Verification; Sec. 3.2 Quantized Inference; Eqs. 11-12 (Sec. 3.4))
- 2. How many candidate tokens (tree nodes or rows) does one verification pass check, and how are they chosen? A linear draft of gamma tokens per round, not a tree (Eq. 1, Sec. 3.1). Gamma is a sweep parameter: gamma=5 is the peak in Table 3 for K=(1,3), and gamma=9 is slower. Candidates come from prompt-lookup matching with lookup length between 1 and 4. Tree-based drafting is not in the verbatim text; the summary of the unread part lists it as future work. (Sec. 3.1 Drafting (Eq. 1); Sec. 4.1 Implementation Details; Table 3; Sec. 4.4)
- 3. Is the output identical to the target's own greedy or sampled output (lossless), or approximate? If approximate, how is quality measured and how much is lost? Approximate with respect to the BF16 target. The paper calls its rejection sampling lossless relative to the W8A8 verifier it runs, and says the outputs align with 'the target model' (Sec. 3.3, Lossless Rejection Sampling). No token-level or distributional comparison against BF16 appears in the verbatim text. Quality is judged through mean acceptance length (Tables 1-2) and the speedup numbers; accuracy on downstream benchmarks is reported in the unread Sec. 4.5. The model summary gives average drops of 3.1% (OpenPangu-7B) and 2.9% (Qwen3-8B) from Table 4, but I did not see that table verbatim, so those numbers are not reported here as verified. (Sec. 3.3 Lossless Rejection Sampling; Sec. 3.4; Sec. 4.2 Impact on Acceptance Length; Tables 1-2; Sec. 4.5 (unread))
- 4. What is the drafter (size, passes per round, extra parameters) and how much does drafting cost relative to the target? No trained drafter is described. The baseline and the experiments use prompt-lookup (n-gram) matching, which adds no parameters. The verbatim text does not state drafting cost as a fraction of the target pass. The 'Drafting' paragraph describes a draft model autoregressively producing gamma tokens in general terms only. (Sec. 2.2 (Retrieval and Pattern Matching); Sec. 3.1 Drafting; Sec. 4.1 Baselines and Implementation Details)
- 5. Which target models, quantization formats and hardware were measured? Is there any result on Llama-3.1-8B or on a 4-bit target? Target models: Qwen3-8B and OpenPangu-7B. Format: W8A8 (INT8 weights and activations). Hardware: a single Ascend 910B2 (64GB) NPU, with the method integrated into vLLM-Ascend. No Llama-3.1-8B result and no 4-bit result appear in the verbatim text. (Sec. 4.1 Models and Datasets; Sec. 4.1 Implementation Details)
- 6. What is the headline gain over its strongest baseline, and which baseline is that? Headline: 1.28x end-to-end throughput over Vanilla (1.00x) on Qwen3-8B at T=0. The strongest baseline is Ngram (prompt-lookup with BF16 verification), at 1.18x, so the gain over it is 1.28/1.18, about 1.08x (my computation, not printed in the paper). Other rows in Table 1 show smaller margins, e.g. OpenPangu-7B 1.13x vs 1.08x. (Abstract; Sec. 4.2 End-to-End Speedup; Table 1 (Qwen3 and OpenPangu, T=0, Overall))
- 7. Does the paper say how verification cost grows with the number of tokens verified at once, or does it treat verification as one flat cost? No explicit cost model in the verbatim text. Sec. 3.4 writes verification latency as weight-load time M*2B/BW plus a compute term T_compute, with no dependence on token count written out. The RQ3 text mentions a 'trade-off between draft length and verification latency', and Table 3 shows speedup falling at gamma=9 versus gamma=5 (1.42x vs 1.47x). So the paper does not treat verification as flat in practice, but it does not give a formula for how the cost scales. (Sec. 3.4 (Eqs. 11-13); Sec. 4.3 (RQ3 text); Table 3)

## The repo's earlier statements, checked against the paper

- **confirmed**: Quantizes verification to reduce memory traffic (Abstract: 'employing low-bit quantization specifically for the verification stage'; Sec. 3.2 says W8A8 'reduces memory access volume by 50%' versus BF16 weights.)
- **confirmed**: A quantized verifier is a different target unless equivalence is separately established. (The paper itself replaces the full-precision target with a quantized verifier ('we replace the full-precision target model M with a quantized verifier Mq', Sec. 3.2). Equivalence is argued from a KL claim in Sec. 3.4 and from acceptance-length and speedup results in Tables 1-2, not from a separate token-level BF16-vs-W8A8 comparison in the text I read. The accuracy comparison in Sec. 4.5 was not read verbatim.)

## What it means for us

The paper's verify pass is one full pass over the target's weights per round with no skipping, and its only saving is halving weight bytes by moving the verifier to W8A8. Its drafter is zero-parameter prompt lookup, with a linear draft of up to gamma=5 to 9 tokens rather than a tree, so none of its speed numbers transfer to a tree-based verifier or to 4-bit weights. The paper's losslessness is relative to its own W8A8 verifier, and its 1.08x gain over the BF16 n-gram baseline is measured on GPU-free Ascend hardware, so it is only a rough reference for our 4-bit target.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: Quasar
- As recorded (venue, year): '2026 preprint' (docs notebook); authors 'G. Huang, Z. Wen' (review); 2026 preprint
- Repo says: Notebook: 'Quantizes verification to reduce memory traffic'; 'A quantized verifier is a different target unless equivalence is separately established.'
- Repo says: 'Quantizes verification to reduce memory traffic'; 'A quantized verifier is a different target unless equivalence is separately established. Its memory-bound characterization is regime-dependent.'
- How the repo got this: no statement
- How the repo got this: no per-paper statement; file-level: 'the literature search establishes close overlap, not a guarantee of novelty'.

## Cited in

- deliverables/dse_framing_20261027/formal_intro_review_2026-11-03.md
- deliverables/research_map_20261027/report_index.json (mirror)
- docs/sd_quant_hardware_research_notebook_2026-09-23.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2603.01399 (lab/fetch.py); nothing was read.
- 2026-11-30: full text read at https://arxiv.org/html/2603.01399v1; a second reader confirmed 10 of 11 numbers; sections seen: Read verbatim from the HTML full text, in order: Abstract; 1 Introduction (Contributions.); 2 Related Work (2.1; 2.2 with Retrieval and Pattern Matching, Parallel Fixed-Point Iteration, Auxiliary Verification Structures, The Verification Bottleneck; 2.3 with Differentiation from Our Work); 3 Methodology (3.1 Preliminaries with Drafting and Verification; 3.2 W8A8 Verification via Enhanced SmoothQuant with Smoothing Transformation and Quantized Inference; 3.3 Execution Pipeline with Offline Weight Preparation, Online Activation Smoothing and Quantization, INT8 Gemm and Dequantization, Lossless Rejection Sampling; 3.4 Theoretical Speedup Analysis); Table 1; 4 Experiments (RQ list; 4.1 Models and Datasets, Baselines, Implementation Details; 4.2 End-to-End Speedup, Impact on Acceptance Length); 4.3 with Table 2; Table 3; 4.4 (RQ3) cut off mid-sentence ("...on the HumanEval benc"). The verbatim text stops there, at about 39,956 of 70,341 characters. Everything after that point (rest of 4.4, 4.5 Accuracy RQ4 with its two subsections, 5 Discussion, 6 Conclusion, references) was seen only through a model-extracted summary, and I have not used any number from that summary in the numbers list. Note: the summary says the page starts mid-4.4 and lacks the abstract, method and setup; that is wrong, since I read those sections verbatim. No second fetch was made. The GitHub code link in the abstract was not fetched because it was not one of the allowed URLs.
- 2026-12-11: arXiv returned this title for 2603.01399 (lab/fetch.py); nothing was read.
