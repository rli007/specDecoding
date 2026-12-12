---
key: deja-vu-contextual-sparsity
title: Deja Vu: Contextual Sparsity for Efficient LLMs at Inference Time
authors: Zichang Liu, Jue Wang, Tri Dao et al.
year: 2023
id: arXiv:2310.17157
url: https://arxiv.org/abs/2310.17157
identity: verified 2026-12-11
depth: read
checked: 2026-12-01
bears_on: verification
one_line: Proposes DejaVu, which predicts input-dependent contextual sparsity on the fly to speed up LLM inference in wall-clock time without losing quality.
---

## What it does

Deja Vu (dejavu) predicts, for each input token and each layer, which MLP neurons and attention heads will produce large outputs, and computes only those. Small two-layer fully connected classifiers, one per MLP block and one per attention block, are trained on dense-model activations (threshold labels) and run on the layer input to pick the neurons (columns of W1 and W2) or heads to load. Sparse MLP and attention then read only the selected weight slices. Because the predictor is itself a sequential step before each block, the method runs an asynchronous lookahead: the predictor for layer l+1 uses layer l's input and runs in parallel with layer l's compute, which the paper justifies by slowly changing residual embeddings (Sec. 3.3, 4.3). For attention heads that are skipped for the current token, the input is saved so the missing keys and values can be computed later when a selected head needs them (Sec. 4.2). Kernel fusion in Triton loads the selected weight slices and the input in one pass, and column-major storage for W2 and W_O keeps the loads contiguous (Sec. 4.4). The reported speedups come from single-token (batch 1) generation on GPUs, which the paper treats as memory-I/O bound.

## Setup

Target models: OPT-175B (main), OPT-66B (Table 5), BLOOM (Table 6, MLP sparsity 30% because of its activation function). Draft model: none; this is contextual sparsity of one model, not speculative decoding. Precision: FP16 for latency (Fig. 7); 4-bit weights (W4A16) only for an accuracy test (Table 7). Hardware: 8 x A100-80GB with NVLink (Fig. 7 caption); the Sec. 5 text says A100 80GB GPU servers. Serving stack: the authors' Python implementation with Triton fused kernels (Sec. 4.4, 5). Baselines: NVIDIA FasterTransformer and Hugging Face transformers (Sec. 5.1). Datasets: WikiText and C4 for perplexity; CB, COPA, Lambada, OpenBookQA, PIQA, RTE, Winogrande zero-shot and five-shot via lm-eval-harness; predictor training on 500 random C4 training samples (Sec. 5.1). Latency at batch size 1, prompt lengths 128 to 1024 (Fig. 7 caption).

## Numbers

- 1.8-2x vs FasterTransformer; 4.8-6x vs Hugging Face (average per-token latency): Token-generation speedup for OPT-175B at about 75% sparsity, batch size 1, FP16, on 8 x A100-80GB; compared with FasterTransformer and Hugging Face (Figure 7 caption and Section 5.1)
- no average zero-shot accuracy drop until 75% sparsity: Accuracy trend of dejavu-OPT-175B vs sparsity (zero-shot and five-shot, language modeling) (Figure 6 and Section 5.1)
- MLP 85%: Wikitext 10.8221 dense vs 10.7988; C4 7.7224 dense vs 7.7393; Lambada 0.7584 vs 0.7619: Perplexity and accuracy, OPT-175B dense vs MLP-only sparsity at 85%, attention dense (Table 4, Section 5.2)
- Attention 50%: Wikitext 10.8696 vs dense 10.8221; Lambada 0.7586 vs 0.7584: OPT-175B dense vs attention-only sparsity at 50%, MLP dense (Table 4, Section 5.2)
- OPT-66B at 50% sparsity: Lambada 0.7508 dense vs 0.7458 sparse; CB 0.3928 vs 0.4285: Zero-shot accuracy, OPT-66B dense vs dejavu at 50% sparsity (Table 5, Section 5.2)
- up to 80% of attention heads and 95% of MLP neurons can be left out for a given token; about 85% total: Contextual sparsity found by keeping only large-output heads and neurons, OPT-175B, with no output change claimed (Section 3.1 and Figure 3 (also Section 1, Figure 1(a)))
- HNSW more than 10 ms; FAISS more than 4 ms; MLP computation 0.2 ms: Time for generic nearest-neighbor search to select neurons vs the MLP block compute, OPT-175B (why they use a small classifier instead) (Section 4.1 (Design))
- up to 4x over standard PyTorch sparse implementation; over 2x vs optimized dense model: Triton fused indexing and multiply vs PyTorch indexing (4x); end-to-end vs dense (over 2x) (Section 4.4)
- kernel fusion avoids roughly 3x the memory I/Os of separate indexing and multiplying: Memory traffic of a standard sparse matvec (PyTorch indexing then multiply) vs the fused kernel (Section 4.4 (Kernel fusion))
- MLP block I/O 2.25 GB vs attention block 1.12 GB per layer; I/O latency 0.14 ms vs 0.07 ms (theoretical); MLP about 2/3 of I/O: Theoretical per-layer I/O for one generated token, tensor-parallel on 8 x A100-80GB, FLOPs also listed (GFLOPs 2.41 vs 1.21) (Table 2 and Section 2.2)
- predictor validation accuracy over 99% in shallow layers, about 93% in the last layers (MLP); attention predictor about 93% in middle layers, near 99% in shallow and deep layers: Held-out accuracy of the learned neuron and head predictors, OPT-175B (Section 5.2 (contextual sparsity on MLP and attention blocks))
- Dejavu-OPT-175B at 75% sparsity: CB 0.365 vs 0.356 for OPT-175B + W4A16 alone; Lambada 0.754 vs 0.757: Accuracy of 4-bit weight quantization (W4A16) with and without 75% contextual sparsity; no latency reported for this row (Table 7 and Section 5.2 (Compatibility with Quantization))
- about 15% of token latency is GPU communication; speedup upper bound about 6x if all blocks were skipped: Latency breakdown, tensor parallel, batch 1, prompt 128 on 8 x A100-80GB (theoretical discussion) (Table 3 and Section 2.2)

## Limits the paper states

- The paper says it focuses on latency-sensitive settings with small batches (Section 5.2). Large batches need union sparsity to get a fast sparse GEMM; the paper says the activated count does not grow linearly with batch size, but gives no numbers for batch sizes near the 64-row case (Section 5.2 and Figure 8, which I read only as a caption).
- Non-contextual (static) sparsity loses accuracy even at 50% sparsity (Section 5.2, Figure 1).
- MLP sparsity is lower for BLOOM (30%) because of its activation function (Section 5.2, Table 6).
- Predictor accuracy drops to about 93% in late MLP layers and middle attention layers (Section 5.2).
- Sparse inference is approximate: the accuracy evidence is task scores and perplexity, not exact output agreement (Sections 5.1 and 5.2).
- Sec. 2.2 notes that GPU communication (about 15% of token latency) caps the speedup. Layer skipping is described as preliminary and it degrades some tasks (Appendix C.3, seen only in the model-generated summary, not verbatim).
- The paper reports no dedicated limitations section in the text I read.

## Answers to our questions

- 1. Does the method avoid reading some weights for some tokens, and does it report measured latency or memory traffic, or only FLOP counts? Yes. For each token, it skips MLP neurons (columns of W1 and rows of W2) and attention heads and reads only the selected slices (Section 4, Section 2.3). It reports measured wall-clock latency per token on A100s (Figure 7, Section 5.1). Memory traffic is argued (3x I/O for naive indexing, Section 4.4; theoretical I/O in Table 2) but not measured. FLOPs are listed in Table 1 and Table 2 as theory. (Section 4 intro, Section 4.4, Section 5.1, Figure 7, Table 2)
- 2. What agreement with the unmodified model does it report, and at what sparsity? Token-level agreement is not reported. It reports perplexity (WikiText, C4) and zero-shot and five-shot task accuracy compared with dense OPT. At 85% MLP sparsity (attention dense) perplexity and task scores are close to dense (Table 4). At 50% attention sparsity, similar (Table 4). OPT-66B at 50% sparsity shows Lambada 0.7508 dense vs 0.7458 (Table 5). Zero-shot average shows no drop until 75% sparsity (Figure 6). (Table 4, Table 5, Figure 6, Section 5.1, Section 5.2)
- 3. Is the skipped set chosen before the layer's weights are read, or after part of the layer is computed? What does the predictor cost? Before. A small predictor runs on the layer input (for MLP, the post-attention embedding per Section 4.3 notation) and picks the neurons or heads to read (Section 4.1, 4.2, 4.3). Asynchronous mode runs layer l+1's predictor on layer l's input in parallel with layer l's compute (Section 4.3). Predictor cost: a two-layer fully connected network per block, cheap matmuls on GPU. No predictor FLOP or latency figure is given in the Section 4 and 5 text I read; the comparison given is HNSW over 10 ms and FAISS over 4 ms vs 0.2 ms MLP compute (Section 4.1). (Section 4.1 (Design), Section 4.2 (Approach), Section 4.3 (Approach and Lemma 4.3))
- 4. Does it keep the model frozen, or require training or fine-tuning, and how much? The LLM stays frozen; the method does not change the pretrained weights. It does train one small two-layer classifier per MLP block and per attention block (Section 4.1 and 4.2). Training data: 500 random C4 training samples (Section 5.1). The training cost, time, or number of predictor parameters is not stated in the text I read. (Section 4.1, Section 4.2, Section 5.1 (Experiment Setting))
- 5. Is there a periodic or deferred full-model check that restores the exact output, and how are rollbacks handled? Not stated. The text I read (Sections 1 to 6) describes no periodic dense check and no rollback. The only deferred step is for attention: the input to skipped heads is saved so that KV entries for those heads can be computed later when a selected head needs them (Section 4.2). That is a missing-cache fill, not a restore. Appendix content was not read verbatim. (Section 4.2 (Approach); no check or rollback found in Sections 1 to 6)
- 6. Is anything measured on a quantized model (8 bits or fewer) or on memory-bandwidth-bound hardware? Quantized: yes, only accuracy. 4-bit weights (W4A16) with 75% sparsity give task accuracy (Table 7), not latency. Bandwidth-bound: the paper argues small-batch generation is bound by GPU memory I/O (Section 4.4), and its latency measurements are on A100-80GB GPUs (Figure 7). No measurement of memory traffic or latency for quantized models appears in the text I read. (Table 7 and Section 5.2 (Compatibility with Quantization); Section 4.4; Figure 7)

## The repo's earlier statements, checked against the paper

- **confirmed**: Deja Vu: input-dependent sets of attention heads and MLP neurons predicted by small predictors (identifier supplied from memory, must be confirmed on the page). (The title on the page is 'Deja Vu: Contextual Sparsity for Efficient LLMs at Inference Time' (arXiv:2310.17157v1, Oct 2023). The abstract describes 'small, input-dependent sets of attention heads and MLP parameters'. Section 4.1 and 4.2 describe small two-layer classifiers that predict neurons and heads. The short slug 'deja-vu-contextual-sparsity' does not appear on the page; the system is named 'dejavu' in the text.)

## What it means for us

The paper's skip is per token and per layer, with structured neuron and head sets chosen before the weights are read. Its speedups are for batch-1 generation on A100 GPUs, and the paper says that when batches grow, the union of activated units is what matters, not each row's set; this bears on tree verification with up to 64 rows, though it gives no numbers at that size. It reports accuracy only, not exact agreement, and its only quantized result is accuracy at 4-bit weights with no latency.

## Source log

- 2026-12-01: full text read at https://arxiv.org/html/2310.17157v1 (read verbatim at offset 0 and offset 39956; the arXiv abstract page was not needed because the full text loaded); a second reader confirmed 13 of 13 numbers; sections seen: Verbatim text read through about character 79,912 of the HTML page, which covers the main paper: Abstract; 1 Introduction; 2 Related Work and Problem Formulation (2.1, 2.2, 2.3); 3 Pre-trained LLMs are Contextually Sparse (3.1, 3.2, 3.3, Lemma 3.1); 4 dejavu (4.1 MLP prediction, 4.2 attention prediction, 4.3 asynchronous execution, 4.4 hardware-efficient implementation); 5 Empirical Evaluation (5.1 End-to-End Result, 5.2 Ablation Results); 6 Conclusion; Acknowledgements; start of References. Appendices A to I were NOT read verbatim. The fetch tool gave only a model-generated summary for roughly characters 79,912 to 179,912 (references and appendices A to C, D, E, F, G, H, I). The final roughly 28,900 characters (end of Appendix I, from about character 179,912) were not read at all. Appendix C.2, D and E figures used below come from that summary, not verbatim text, and are not quoted. No instructions aimed at the reader were found in the page text.
- 2026-12-11: arXiv returned this title for 2310.17157 (lab/fetch.py); nothing was read.
