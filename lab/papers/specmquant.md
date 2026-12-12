---
key: specmquant
title: Speculative Decoding Meets Quantization: Compatibility Evaluation and Hierarchical Framework Design
authors: Yudi Zhang, Weilin Zhao, Xu Han et al.
year: 2025
id: arXiv:2505.22179
url: https://arxiv.org/abs/2505.22179
identity: verified 2026-12-11
depth: read
checked: 2026-11-30
bears_on: quantization, verification, rows
one_line: It shows that tree-style speculative drafts erode the speed gain of 4-bit quantization and proposes a hierarchical draft-to-chain design to recover it.
---

## What it does

The paper names its method HierSpec (the GitHub repo is named SpecMQuant, per the abstract). It builds on EAGLE-2, whose lightweight drafter (one Transformer layer with the original LM head, FP16) proposes a tree of candidates. Its key move is a small intermediate model between drafter and target: the intermediate is a W4A16 Llama-3-8B that runs EAGLE-2-style tree drafting for a short first stage (d1 = 3 or 4 steps), and then verifies the tree, converting it into a sequential (chain) draft of length d (6 or 7). The 4-bit 70B target then verifies that chain in a single forward pass, so the expensive tree verification happens on the small model. The paper's diagnosis is that on 4-bit weight models, tree verification's compute cost grows with tree size and erodes the memory-bandwidth gain of 4-bit weights. Speedup comes from longer accepted length (tau 5.28 vs 3.57 for EAGLE-2 in Table 2) and a cheaper target verify (30.0 ms vs 45.3 ms for EAGLE-2, Figure 5 labels).

## Setup

Target: W4A16 Llama-3-70B-Instruct (Section 4.2; Table 2). Intermediate model and Vanilla SP drafter: W4A16 Llama-3-8B (Section 4.2). Study models for the integration analysis: Llama-3-8B-Instruct and Llama-3-70B-Instruct (Sections 1, 3.1). The summary says Appendix A uses Llama-3.1-8B-Instruct as the intermediate and Llama-3.3-70B-Instruct as target for EAGLE-3 (summary only; the verbatim 4.2 text says Llama-3-8B). Quantization: W8A8 (SmoothQuant); W4A16 (GPTQ, g128, with and without Hadamard rotation; Marlin kernels via vLLM); W4A8 (QoQ, QoQ-g128, QQQ, QQQ-g128; QServe and QQQ kernels). Calibration: 128 Pile validation sequences (Section 2.2). Hardware: a single 80GB A100 for HierSpec and Table 2 (Section 4.2); an RTX 3090 was used only for the Llama-3-8B EAGLE-2 integration study (Section 3.1). Serving stack: EAGLE-2 in a native C and CUDA implementation (Section 3.1, citing Zhao et al. 2025), chosen to avoid Python overhead. Baselines (Table 2, relative to W4A16 vanilla autoregressive at 35.28 tok/s): Vanilla SP with draft lengths 6 and 7; EAGLE-2 with draft lengths 3 to 6 and tree sizes 24 to 48. Datasets: SpecBench, six tasks: MT, Conv, RAG, Math, QA, Summ (Section 4.2). The integration study used MT-Bench (Section 3.1). Quality benchmarks for quantization: WikiText2 perplexity, GSM8K 8-shot, HumanEval 0-shot (Section 2.2).

## Numbers

- 98.19 tok/s (2.78x over W4A16 AR at 35.28 tok/s), tau 5.28: HierSpec, config 6(3) (d1=3, d=6), average over SpecBench tasks, W4A16 Llama-3-70B, A100 (Table 2 (avg column))
- 74.93 tok/s (2.12x), tau 3.57: EAGLE-2 best of the listed configs (draft length 4), same average, same target (Table 2 (avg column))
- 81.46 tok/s (2.31x), tau 5.09; draft 6 gives 81.33 tok/s (2.31x), tau 4.72: Vanilla speculative decoding with W4A16 8B draft, strongest baseline by tok/s, same average and target (Table 2 (avg column))
- 1.31x (98.19 / 74.93, my arithmetic from Table 2; matches the paper's abstract): HierSpec vs EAGLE-2 (best listed config) (Abstract; Table 2)
- 1.21x (98.19 / 81.46, my arithmetic from Table 2): HierSpec vs strongest baseline (Vanilla SP, draft 7), same target and average (Table 2 (computed by me; the 1.21x is also in the summary of Section 4.3, summary only))
- 98.00 tok/s (2.78x) at 7(3); 91.14 tok/s (2.58x) at 6(4): HierSpec other configs (d1=3 vs d1=4), average, same target (Table 2)
- Average draft latency (ms): Vanilla SP 73.4, EAGLE-2 6.4, HierSpec 76.4: Draft latency (draft model prefill time), W4A16 Llama-3-70B on A100; Section 4.2 says draft latency is excluded from decoding time (Table 3 (avg column); Section 4.2)
- Llama-3-70B: FP16 GSM8K 91.05, HumanEval 78.65; W4A16 GPTQ-g128 GSM8K 89.31 (-1.74), HumanEval 75.00 (-3.65): Quantization quality, 70B target, W4A16 vs FP16 (Table 1)
- Llama-3-8B: FP16 HumanEval 61.59; W4A16 GPTQ-g128 HumanEval 53.05 (-8.54); WikiText2 8.28 to 8.73: Quantization quality, 8B, W4A16 vs FP16 (Table 1)
- Verify-to-decode ratio at tree size 60: below 1.2 for FP16 and W8A8, 1.8 for W4A16: EAGLE-2 on Llama-3-8B, A100; the rising ratio with tree size is the paper's key measurement (Section 3.3 (text, and Figure 2(b)))
- EAGLE-2 tree settings: depth 6 with tree size 60 (8B), depth 6 with tree size 48 (70B): Default EAGLE-2 configs used for the integration study (Section 3.1)
- tau 5.28 (HierSpec 6(3)) vs 4.72 (Vanilla SP draft 6): Mean accepted length, SpecBench average, 70B W4A16 target (Table 2 (avg column))
- Not reported in the visible text: HierSpec output quality (lossless or not) and any quality metric for it (Not stated in the visible text)

## Not confirmed

A second reading could not find these on the page. Do not quote them.

- Draft time (ms): EAGLE-2 2.7, Vanilla SP 5.2, HierSpec 3.8; verify time (ms): EAGLE-2 45.3, Vanilla SP 29.7, HierSpec 30.0: Per-step draft and verify times, A100, 70B target; these are figure labels read from the extracted text. The Figure 5 caption is cut, so the unit and per-step meaning are unconfirmed, and HierSpec's 3.8 ms draft figure does not match Table 3's 76.4 ms average. I could not reconcile the two. (Figure 5 (labels, caption cut))

## Limits the paper states

- Paper-stated (from the summary of unread text, summary only): the study covers weight-only and weight-activation quantization on common tasks, not long-context tasks or KV-cache quantization. EAGLE-3 training details are unpublished, so EAGLE-3 could not be built into the framework directly. The EAGLE-3 comparison is described as an unfair configuration because the 8B intermediate is Llama-3.1 rather than Llama-3.3. Weaker alignment between the 8B intermediate and the 70B target limits the gains.
- Visible in the verbatim text, not framed as a limitation by the paper: all HierSpec experiments are on one 80GB A100; the trees go up to 60 rows (8B) and 48 rows (70B) in the EAGLE-2 integration study; the tree size of the intermediate stage is not given.
- The paper does not model verification cost as a function of tokens verified; it measures the verify-to-decode ratio instead.
- The paper gives no quality result for HierSpec in the visible text; only Table 1 quality for the quantized models themselves.
- Section 4.2 says draft latency (draft prefill) is excluded from decoding time, so the tok/s in Table 2 do not include the intermediate model's prefill overhead; that overhead is reported separately in Table 3.

## Answers to our questions

- 1. Target passes per round and whether target work per accepted token is reduced One target pass per round: the target 'verifies the sequential draft with length d ... in one forward pass' (verbatim, Section 4.1). The paper does not describe skipped layers, sparsity, lower target precision beyond the W4A16 already used, or partial or periodic verification. Per-token work falls only through a longer accepted length (tau 5.28 vs 3.57 for EAGLE-2, Table 2) and a cheaper verify step (30.0 ms vs 45.3 ms, Figure 5 labels). The number of 8B passes per round is not stated. (Section 4.1; Table 2; Figure 5 labels)
- 2. Candidate tokens checked per verification pass and how they are chosen The target checks a chain of length d, with d = 6 or 7 in the reported configs (Table 2). The candidates are built by the intermediate 8B model: EAGLE-2 beam search over the drafter's softmax output (Section 2.1) produces a tree in a first stage of d1 = 3 or 4 steps, and the 8B verifies that tree and converts it into the sequential draft. The intermediate's tree size is not stated. (Sections 2.1, 4.1, 4.2; Table 2)
- 3. Lossless or approximate output; how quality is measured and how much is lost Lossless status of HierSpec is not stated in the visible text. The paper calls EAGLE-2 lossless and says quantization may degrade output. Quantization quality is measured by WikiText2 perplexity, 8-shot GSM8K, and 0-shot HumanEval (Table 1, Section 2.2). Losses for W4A16 GPTQ-g128 on 70B are -1.74 (GSM8K) and -3.65 (HumanEval). No quality result for HierSpec output is shown. (Section 2.2 (EAGLE-2 lossless claim in Section 3.2); Table 1)
- 4. Drafter: size, passes per round, extra parameters, drafting cost vs target EAGLE-2 drafter: a single Transformer layer with the original LM head, FP16, run for d forward passes with beam search (Section 2.1, Section 3.1). HierSpec adds a W4A16 Llama-3-8B intermediate (a second model in memory) that runs its own EAGLE-2 drafting (d1 = 3 or 4 steps) and then verifies the tree. Its passes per round are not stated. Draft cost: average draft latency is 76.4 ms for HierSpec, 73.4 ms for Vanilla SP, and 6.4 ms for EAGLE-2 (Table 3). Figure 5 labels give 3.8 ms for HierSpec draft and 2.7 ms for EAGLE-2, which conflicts with Table 3; I could not reconcile them. Table 2 tok/s exclude draft prefill (Section 4.2). (Sections 2.1, 3.1, 4.1, 4.2; Table 3; Figure 5 labels)
- 5. Target models, quantization formats, hardware; any result on Llama-3.1-8B or a 4-bit target Targets: Llama-3-8B-Instruct and Llama-3-70B-Instruct (Sections 1, 3.1). Formats: W8A8, W4A16 (GPTQ g128 and rotated), W4A8 (QoQ, QQQ, with g128 variants). Hardware: a single 80GB A100 (Section 4.2); RTX 3090 for the 8B integration study only (Section 3.1). Llama-3.1-8B: no result in the visible text; it appears only in the summary as the Appendix A intermediate, which conflicts with the verbatim Section 4.2 (Llama-3-8B). 4-bit target: yes, W4A16 Llama-3-70B is the target for HierSpec (Table 2, Table 3) and W4A16 8B appears in the integration study (Figures 2 and 4). (Sections 1, 3.1, 4.2; Table 1; Table 2; Table 3; Figures 2 and 4; Appendix A (summary only))
- 6. Headline gain over its strongest baseline, and which baseline The headline 1.31x is over EAGLE-2 (98.19 vs 74.93 tok/s, Table 2; the abstract says 'outperforming EAGLE-2 by 1.31x'). The strongest baseline in Table 2 is Vanilla speculative decoding with draft 7 (81.46 tok/s, 2.31x over AR). Against that baseline, HierSpec is 98.19 / 81.46, about 1.21x (my arithmetic from Table 2). The 2.78x figure is over W4A16 autoregressive decoding. (Abstract; Table 2)
- 7. Does verification cost grow with the number of tokens verified, or is it one flat cost? Not flat. Equation 1 writes verification time as T_v(n) for n tokens, and Section 3.3 reports that the verify-to-decode ratio rises with tree size for 4-bit models (1.8 at tree size 60 for W4A16 8B on A100, versus under 1.2 for FP16 and W8A8). The paper measures this ratio; it gives no analytic cost model beyond T_v(n). (Section 2.1 (Equation 1); Section 3.3; Figure 2(b))

## The repo's earlier statements, checked against the paper

- **confirmed**: SpecMQuant [12] (also called HierSpec) (The paper calls the method HierSpec. The abstract gives the code URL as AI9Stars/SpecMQuant, so the repo name is SpecMQuant. I did not read the reference list, so the [12] index is not checked.)
- **confirmed**: EAGLE-2 on 4-bit models (A100, RTX 3090). Tree verify eats the 4-bit gain. (EAGLE-2 on W4A16 and W4A8 models is evaluated on A100 and RTX 3090 for Llama-3-8B (Section 3.1, Figure 2), and on A100 for Llama-3-70B (Figure 3). The paper says verification compute 'undermines' the 4-bit gain (abstract: 'memory benefits from 4-bit weight quantization are diminished'). On the 3090, EAGLE-2 gives no added gain over W4A16 8B (Section 3.2).)
- **not in the paper**: Closest work ... on GPUs, and they blame compute. (The paper attributes the 4-bit conflict to the compute cost of tree verification (abstract; Section 3.3). The related-work text (Section 5) that would compare to other GPU work was not read verbatim (headings only), so I cannot confirm what it says about other work.)
- **confirmed**: HierSpec uses an intermediate model to turn a tree into a chain for the 4-bit target. (The intermediate W4A16 Llama-3-8B 'converts the tree-based drafts into sequential drafts' before the W4A16 70B target verifies the chain (Section 4.1; introduction says the same).)
- **not in the paper**: CLAIMS: 'the quantizat' (text truncated in our notes) (The fragment in our notes is truncated, so I could not test it and did not evaluate it.)

## What it means for us

The paper's HierSpec replaces the target's tree verification with a single chain of length 6 or 7, verified in one pass by the 4-bit 70B. The tree is built and checked on a 4-bit 8B intermediate, so the target's rows per pass are the chain length, not the tree size. The paper's 4-bit trees run to 60 rows (8B) and 48 rows (70B) on A100 and RTX 3090 GPUs, and it does not test verify cost at the 64-row scale your assumption covers. The paper's own numbers put the gain over its strongest baseline (Vanilla speculative decoding, draft 7) at about 1.21x, not the 1.31x headline over EAGLE-2, and its table tok/s exclude the intermediate's prefill overhead (76.4 ms average in Table 3, versus 6.4 ms for EAGLE-2).

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: SpecMQuant [12] (also called HierSpec); SpecMQuant / HierSpec
- As recorded (venue, year): arXiv, 2025 (Y. Zhang et al.); 2025 (notebook); authors 'Zhang et al.' (tools/plot_quant_sd_interaction.py)
- Repo says: Index: 'EAGLE-2 on 4-bit models (A100, RTX 3090). Tree verify eats the 4-bit gain.' 'Closest work ... on GPUs, and they blame compute.' Nov 30 table: 'HierSpec uses an intermediate model to turn a tree into a chain for the 4-bit target.' CLAIMS: 'the quantization x speculation interaction on GPUs'. Oct 28 draft: authors 'offer no kernel-level mechanism [8, Secs. 3.2-3.3]'; 'never states its batch size'.
- Repo says: 'Demonstrates costly tree verification on 4-bit targets; an intermediate model converts trees to sequences' (notebook). 'explicitly investigates the quantized verification penalty' (docs 09-07). 'Quantization and speculation need not yield multiplicative gains; broad verification becomes relatively expensive for low-bit weight models. A hierarchy reduces the large target's verification breadth' (Part 6). 'HierSpec addresses a different target cost curve' (batch1).
- Numbers the repo attributes to it (unverified): Oct 28 draft: verify/decode near 1.1-1.15 at FP16 and W8A8, rising 1.32 to 1.80 and 1.48 to 2.37 at W4A16 (30-60 node EAGLE-2 trees, A100 and RTX 3090). research_notes.md: Fig. 1 SD gains about 2.3x FP16, 2.0x W8A8, W8A8 AR about 1.4x faster; Fig. 2 about 1.8 for W4A16 at 60 nodes; HierSpec 1.31x over EAGLE-2, 100.12/97.65 (about 1.025x) vs EAGLE-3 on Llama-3.3-70B. docs notebook: 'reports 2.78x on 4-bit Llama-3-70B/A100'.
- Numbers the repo attributes to it (unverified): 'reports 2.78x on 4-bit Llama-3-70B/A100' (notebook). 'verify/decode 1.8x at tree 60' (memory 09-23). research_notes.md: 'Figure 1 reports A100 8B relative SD gains of about 2.3x for FP16 and 2.0x for W8A8, with W8A8 AR about 1.4x faster'; 'Figure 2 gives verification/AR below 1.2 for FP16 and W8A8 at 60 nodes, versus approximately 1.8 for W4A16'; 'EAGLE-2 comparison improves by 1.31x; the appendix's best EAGLE-3 comparison is only 100.12/97.65, approximately 1.025x, on Llama-3.3-70B'.
- How the repo got this: Oct 28 draft: 'values read from the paper's Figure 2 rather than stated in its text'. research_notes.md cites '[Paper, revision 2]'. part6_related_work.md: 'The linked primary pages were checked'. Diagnosis: 'the GPU "Marlin roll-off" story is our inference, not the paper's claim'. No full-read statement.
- How the repo got this: Strongest in the repo: local PDFs of v1 and v2 plus text extracts of selected pages (v1 pages 7 and 12; v2 pages 4, 5, 12) and page renders; research_notes.md: 'The relevant paper observations are these. Figure 1 reports ...'; Part 6: 'The linked primary pages were checked'. No statement that it was read in full.

## Cited in

- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/first-author-tradeoff-project.md
- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/sd-quant-hw-directions-2026-09-23.md
- CLAIMS.md
- deliverables/debloat_audit_20261027/audit_evidence.json
- deliverables/dse_framing_20261027/diagnosis_2026-10-28.md
- deliverables/dse_framing_20261027/dse_intro_alignment_review_2026-11-03.md
- deliverables/dse_framing_20261027/formal_intro_latex/main.tex
- deliverables/dse_framing_20261027/formal_intro_latex/references.bib
- deliverables/dse_framing_20261027/formal_intro_review_2026-11-03.md
- deliverables/dse_framing_20261027/isca_isscc_introduction_v2.md
- deliverables/dse_framing_20261027/paper_draft_intro_methods_2026-10-28.md
- deliverables/dse_framing_20261027/paper_intro_methods_readable_2026-10-29.md
- deliverables/dse_framing_20261027/related_work_index_2026-10-29.md
- deliverables/dse_framing_20261027/research_question_and_introduction.md
- deliverables/research_map_20261027/report_index.json (mirror)
- docs/repo_review_throughput_2026-09-07.md
- docs/sd_quant_hardware_research_notebook_2026-09-23.md
- research/fig2_sphinx_calibrated_20261103/AGENT_BRIEF.md
- research/fig2_sphinx_calibrated_20261103/README.md
- research/fig2_sphinx_calibrated_20261103/eagle3_replay_rows_20261103.md
- research/outline_20261116/research_presentation_40min/research/fig2_sphinx_calibrated_20261103/README.md
- research/specmquant_20260929/paper.pdf, paper_v2.pdf, paper_selected_pages.txt, paper_v2_selected_pages.txt, figure1.png, figure1_v2.png, figure2.png (local copies; listed, PDFs not opened)
- research/specmquant_20260929/research_notes.md
- research/specmquant_20260929/research_notes.md (outside assigned sources; opened because Part 6 names it)
- research2/specmquant_20260929/briefing/batch1_efficiency_analysis.md
- and 5 more files

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2505.22179 (lab/fetch.py); nothing was read.
- 2026-11-30: full text read at https://arxiv.org/html/2505.22179v2; a second reader confirmed 13 of 14 numbers; sections seen: Read verbatim, in order: Abstract; 1 Introduction (Table 1: quantization quality); 2 Preliminary, 2.1 Speculative Decoding, 2.2 Quantization (Figure 1 caption); 3 Experimental Study for Integration, 3.1 Experimental Setup (Figure 2 caption), 3.2 Experimental Observation, 3.3 Factors behind Integration Conflict (Figure 3 caption); 4 Hierarchical Framework, 4.1 Methodology (Figure 4 caption), Table 2 (accepted length and tok/s, Llama-3-70B W4A16), Table 3 (draft latency), 4.2 Experimental Setup (text, then cut inside the Figure 5 caption). The verbatim text stops at about 39,956 of 62,927 characters. Not read verbatim: the rest of the 4.2 caption, 4.3 Main Results (prose), 4.4 Integration with EAGLE-3, 5 Related Work (5.1, 5.2), 6 Conclusion, Limitations, References, Appendix A. For those I have only a model-extracted summary of the rest of the page, so any statement below that rests on it is marked "summary only". The summary says the cut falls inside Table 2 of Section 4.3, but Tables 2 and 3 appear verbatim before the 4.2 heading, so that description does not match the page. Section headings seen in the summary and not read: 4.3, 4.4, 5, 5.1, 5.2, 6, Limitations, Appendix A.
- 2026-12-11: arXiv returned this title for 2505.22179 (lab/fetch.py); nothing was read.
