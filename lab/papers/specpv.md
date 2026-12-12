---
key: specpv
title: SpecPV: Improving Self-Speculative Decoding for Long-Context Generation via Partial Verification
authors: Zhendong Tan, Xingjun Zhang, Chaoyi Hu et al.
year: 2025
id: arXiv:2512.02337
url: https://arxiv.org/abs/2512.02337
identity: verified 2026-12-11
depth: read
checked: 2026-11-30
bears_on: verification
one_line: Proposes SpecPV, a self-speculative decoding method that verifies with partial KV states and periodically performs full verification for long-context generation.
---

## What it does

Corrected by the second reader: Two problems. (1) Algorithm 1 line 7 is TreeDraft (the draft step), not TreeDecode. Only line 17 is TreeDecode, the verification call. Cite line 17 alone for \"one TreeDecode call per round\". (2) \"Most rounds attend to a partial KV cache\" is not stated on the page. Section 3.2 and 3.3 describe partial verification when the sequence exceeds the partial budget, with periodic Refresh (full verification) rounds, but give no fraction of rounds. The remaining claims are supported: Section 3.1 (draft reuses target layer features, no extra target forward pass); Section 3.2 and Appendix D (sink, retrieval block max/min key summaries reduced by mean, max or last, 128-token local window, buffer; block size 16, 32 sink tokens, buffer 20); Section 3.3 and Appendix C (buffer size controls refresh frequency); Section 3.3 (only the full KV cache is offloaded to host memory, reducing PCIe traffic); Limitations (\"controlled approximation via partial KV verification\"). (The first reader had written: SpecPV is a self-speculative decoder in which an EAGLE-3 draft module reuses the target's layer features, so drafting itself runs no target forward pass (Section 3.1). Verification is one TreeDecode call per round over the candidate tree (Algorithm 1, lines 7 and 17). The change is in verification attention: when the sequence exceeds the partial budget, most rounds attend to a partial KV cache made of sink blocks, query-selected retrieval blocks (block max/min key summaries, scored per query and reduced by mean, max or last), a 128-token local window and a buffer for unverified candidates (Section 3.2, Appendix D). The buffer size controls how often a Refresh round runs full-KV verification and rebuilds the partial cache (Section 3.3, Appendix C). Only the full KV cache is offloaded to host memory, so the partial cache stays on the device and PCIe traffic falls (Section 3.3). The output is approximate, not lossless (Limitations).)

## Setup

Target models: LLaMA-3.1-8B-Instruct and Qwen3 4B, 8B and 14B (Section 4.1 Models; Tables 1 and 3). Draft: EAGLE-3 with a YaRN extension, fine-tuned with SpecForge on 6,400 PG-19 samples at 32K, 1 epoch, learning rate 2e-5, training-time-test length 4, discount 0.8, scaling factor 16 in training and 32 at inference, aiming at 64K (Appendix B, Table 4). Precision or quantization: not stated anywhere in the text read. Hardware: A100 80GB for efficiency up to 60K; one RTX 4090 24GB with KV offloading (Section 4.1 Implementations; Figure 4). Serving stack: attention through PyTorch scaled dot-product attention for all methods; no serving engine named. Baselines: TriForce (independent Qwama-0.5B-Instruct draft for LLaMA-3), TokenSwift (Medusa-style head), and EAGLE3-YaRN (Section 4.1 Baselines). Datasets: PG-19 story continuation for speed (Section 4.1 Tasks); GovReport and QMSum for summaries scored with ROUGE-L and BLEURT; HotpotQA, MuSiQue and LongBench v2 (up to 64K) for QA exact match (Sections 4.1 and 4.3). Decoding: temperature 0 for LLaMA and Qwen3 non-thinking; Appendix E adds T=0.7 and T=1.0 with top-p 0.9 for LLaMA.

## Numbers

- up to 6×: decoding speedup over standard autoregressive decoding, headline claim, LLaMA and Qwen3 settings, with 'only minor accuracy degradation' (Abstract; Conclusion (Section 5))
- 6.29× (SpecPV-2K, α), τ 3.57; 6.15× (SpecPV-4K), τ 3.56 at 60K: LLaMA-3.1-8B-Instruct throughput speedup over autoregressive decoding and macro-averaged draft accept length, 60K context, partial KV budget 2K or 4K (Table 1 (Section 4.2))
- 3.11× (α), τ 3.48 at 60K: EAGLE3-YaRN baseline (full verification, same draft), LLaMA-3.1-8B-Instruct, 60K context (Table 1 (Section 4.2))
- 3.17× (α), τ 2.61 at 60K: TriForce baseline, LLaMA-3.1-8B-Instruct, 60K; the highest baseline speedup at that length in Table 1 (Table 1 (Section 4.2))
- SpecPV-4K 2.92× vs EAGLE3-YaRN 2.49× at 10K: speedup over autoregressive decoding at the shortest context, LLaMA-3.1-8B-Instruct; the paper says the gain is limited at short contexts (Table 1 (Section 4.2 text))
- SpecPV-4K 5.44× (τ 3.06) vs EAGLE3-YaRN 2.83× (τ 3.22) at 60K: Qwen3-8B throughput speedup and accept length at 60K; the 8B target the group has wired up (Table 3 (Section 4.2))
- SpecPV-4K 5.77× (τ 3.24) vs EAGLE3-YaRN 2.88× (τ 3.13) at 60K, temperature 0.7: LLaMA-3.1-8B-Instruct speedup and accept length under sampling (Table 7 (Appendix E))
- Full 35.3; 4096: 34.4; 2048: 33.8; 512: 30.7 (ROUGE-L, GovReport): LLaMA-3.1-8B-Instruct summary ROUGE-L against the human reference, full verification vs partial KV budgets, temperature 0 (about 0.9 points lost at 4096, computed from these values) (Table 2 (cited in Section 4.3))
- Full 33.7; 4096: 33.3; 2048: 33.1; 512: 31.1 (ROUGE-L, GovReport): Qwen3 summary ROUGE-L against the reference, same budgets, temperature 0 (Table 2 (Section 4.3))
- Full 34.8; 4096: 34.5; 2048: 33.4; 512: 31.7 (ROUGE-L, GovReport, t=0.7): LLaMA-3.1-8B-Instruct summary quality under sampling (Table 6 (Appendix E))
- Mean reduction: ROUGE-L 56.1, τ 3.53 (LLaMA); 56.0, τ 2.77 (Qwen3): similarity to full-verification output (not the reference), 2K budget, GovReport; the mean reduction was chosen for later experiments (Table 5 (Appendix C))
- verification time grows from around 60% to nearly 80% of draft-plus-verify time as context grows: EAGLE-3 on LLaMA-3.1-8B-Instruct; the paper's motivation for targeting verification (Section 1 text on Figure 1 (figure not read))
- Not stated for numeric accuracy: QA accuracy values appear only in Figure 5, which is an image: exact-match accuracy under partial budgets on HotpotQA, MuSiQue, LongBench v2 (Figure 5 caption and Section 4.3 text)

## Limits the paper states

- Stated in the Limitations section: compared with standard lossless speculative decoding, SpecPV is a "controlled approximation via partial KV verification"; it may miss fine-grained details that standard metrics do not reflect.
- Stated: the speedup depends on the draft model (an EAGLE3-style self-speculative model) and may vary across languages or application scenarios.
- Stated: combining speculative decoding with newer long-context attention architectures is left to future work.
- Stated in Section 4.4 (case study): SpecPV may lose fine-grained details that standard accuracy metrics do not capture.
- Stated in Section 4.2 and Appendix E: the 512 budget causes a clearly visible ROUGE-L drop; the average accept length is shorter at T=1.0.
- Stated in Appendix C: longer buffer refresh intervals give more speedup but deviate more from full verification (Figure 8).
- Not a stated limitation, but an inconsistency in the buffer rule: Section 4.2 says the buffer holds all tokens of one verification step plus 20; Appendix D says the buffer size is fixed at 20; Appendix C says it is the verification-step token count plus 20.
- Not stated: quantization, hardware for the Figure 1 timing, tree size or node count, and any verification-cost analysis versus tokens verified.

## Answers to our questions

- 1. Passes over target weights per round; does the method cut target work per accepted token? The paper does not count passes over target weights. Each round runs one TreeDecode call of the target over the candidate tree (Algorithm 1, line 17). Drafting runs only the draft module, with no target forward pass (Section 3.1). The only reduction is in verification attention: in Partial mode the target attends to the partial KV cache (sinks, query-selected blocks, a 128-token local window, buffer) rather than the full cache; Full and Refresh modes use the full cache (Sections 3.2 and 3.3). No skipped layers, weight sparsity or lower precision is described. (Section 3.1; Section 3.2; Section 3.3; Algorithm 1 (Appendix A); Appendix D (128-token window))
- 2. Candidate tokens per verification pass, and how they are chosen? Not stated as a number. Candidates form a tree produced by TreeDraft with the draft module (Algorithm 1, line 7); the tree shape and size are not given. Buffer sizing is tied to the number of tokens in one verification step (plus 20), but the count itself is not reported. (Algorithm 1, lines 7 and 17 (Appendix A); Section 4.2 text on buffer sizing; Appendix C)
- 3. Lossless or approximate; how is quality measured and how much is lost? Approximate. The Limitations section calls it a "controlled approximation via partial KV verification". Quality is ROUGE-L and BLEURT on GovReport and QMSum against the human reference (Table 2), and similarity to full-verification output (Table 5). QA uses exact match, but its values appear only in Figure 5, which was not read as numbers. The largest loss in the numeric tables is LLaMA GovReport ROUGE-L 35.3 full to 34.4 at a 4096 budget (about 0.9 points), dropping to 30.7 at 512. Qwen3 shows a similar trend (33.7 to 33.3 at 4096). (Limitations; Section 4.1 Metrics; Section 4.3; Table 2; Table 5; Figure 5 caption)
- 4. Drafter: size, passes per round, extra parameters; drafting cost relative to target? The drafter is the EAGLE-3 draft module, extended with YaRN and fine-tuned on 6,400 PG-19 samples (Appendix B, Table 4). The paper says the draft module is typically a single decoder layer for this family (Section 3.1), but gives no parameter count for the EAGLE-3 module. One draft pass per round builds the tree (Algorithm 1, line 7). Drafting is kept unchanged in the experiments (Section 4.2). The draft KV cache is said to be much smaller than the full one (Section 3.3). Drafting cost relative to the target is not quantified. The only timing fact is that verification grows from around 60% to nearly 80% of draft-plus-verify time as context grows (Section 1, Figure 1, LLaMA-3.1-8B). (Section 1 (Figure 1 text); Section 3.1; Section 3.3; Section 4.2; Appendix B, Table 4; Algorithm 1 line 7)
- 5. Target models, quantization, hardware; any result on Llama-3.1-8B or a 4-bit target? Targets: LLaMA-3.1-8B-Instruct and Qwen3 4B, 8B, 14B, with LLaMA results in Tables 1, 2, 6 and 7. Quantization or precision: not stated. Therefore there is no 4-bit target result. Hardware: A100 80GB for efficiency up to 60K; a single RTX 4090 24GB with KV offloading. Serving stack: PyTorch scaled dot-product attention for all methods; no serving engine is named. (Section 4.1 Models and Implementations; Figure 4 caption; Tables 1, 2, 3, 6, 7)
- 6. Headline gain over the strongest baseline? Headline: up to 6× decoding speedup over autoregressive decoding. Against baselines at 60K in Table 1, TriForce is the fastest at 3.17×, and SpecPV-4K at 6.15× is about 1.9× that (derived ratio). The paper's own statement is about 2× over full verification at 60K (Section 1); against EAGLE3-YaRN at 3.11× the derived ratio is about 2.0 (Table 1). (Abstract; Section 1; Table 1; Conclusion)
- 7. How does verification cost grow with tokens verified at once; flat cost? Not stated. The paper gives no cost model in the number of candidate tokens. Its cost argument is about context length and KV access (Section 1, Figure 1; Section 3.3). Verification is written as a single TreeDecode call per round (Algorithm 1) with no per-token cost given. It does not explicitly say that verification is a flat cost. (Section 1; Section 3.3; Algorithm 1 (Appendix A))

## The repo's earlier statements, checked against the paper

- **confirmed**: SpecPV verifies against partial KV and periodically checks with full KV on long contexts. (The Abstract says SpecPV uses partial KV for fast verification and periodically applies full verification. Section 3.3 and Appendix C say the buffer size controls how often a Refresh round uses the full cache and rebuilds the partial cache. Full verification also runs when the sequence is shorter than the partial budget (Section 3.3). Algorithm 1, lines 13-14, shows Refresh mode reading both caches. The period is set by the buffer rather than fixed.)
- **corrected by the second reader**: the first reader's summary of the method (Two problems. (1) Algorithm 1 line 7 is TreeDraft (the draft step), not TreeDecode. Only line 17 is TreeDecode, the verification call. Cite line 17 alone for \"one TreeDecode call per round\". (2) \"Most rounds attend to a partial KV cache\" is not stated on the page. Section 3.2 and 3.3 describe partial verification when the sequence exceeds the partial budget, with periodic Refresh (full verification) rounds, but give no fraction of rounds. The remaining claims are supported: Section 3.1 (draft reuses target layer features, no extra target forward pass); Section 3.2 and Appendix D (sink, retrieval block max/min key summaries reduced by mean, max or last, 128-token local window, buffer; block size 16, 32 sink tokens, buffer 20); Section 3.3 and Appendix C (buffer size controls refresh frequency); Section 3.3 (only the full KV cache is offloaded to host memory, reducing PCIe traffic); Limitations (\"controlled approximation via partial KV verification\").)

## What it means for us

The paper's savings come from the attention side of verification, which attends to a partial KV budget of roughly 2K to 8K tokens and refreshes it through a buffer, while each round still runs one target TreeDecode over the full candidate tree. It does not reduce how many times target weights are streamed per round, does not report tree size or rows per pass, and reports no quantized target result. Drafting is unchanged, and the method is approximate, so its reported quality losses (for example about 0.9 ROUGE-L points at a 4096 budget on LLaMA GovReport) would not carry over as a lossless guarantee.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: SpecPV
- As recorded (venue, year): not recorded
- Repo says: 'SpecPV verifies against partial KV and periodically checks with full KV on long contexts.'
- How the repo got this: no per-paper statement (Nov 30 update header only)

## Cited in

- deliverables/dse_framing_20261027/related_work_index_2026-10-29.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2512.02337 (lab/fetch.py); nothing was read.
- 2026-11-30: full text read at https://arxiv.org/html/2512.02337v2 (read in two WebFetch calls: characters 0 to 39,956, then from 39,956 to the end of the 75,854-character page); a second reader confirmed 13 of 13 numbers; sections seen: Read in full, in order. The first call returned characters 0 to 39,956 verbatim and then a model-extracted summary of the rest. I re-read from offset 39,956 and got the remainder verbatim, so the summary is not relied on. Headings seen in order: Abstract; 1 Introduction (Figures 1 and 2 captions); 2 Related Work (Speculative Decoding; Efficient Long-Context Generation); 3 SpecPV (3.1 Self-Speculative Decoding Framework, Figure 3; 3.2 Partial Verification; 3.3 Rectified with Full Verification); 4 Experiments (4.1 Setup: Models, Tasks, Baselines, Metrics, Implementations, Figure 4 caption; 4.2 Generation Efficiency, Tables 1 to 3, Figure 5 caption; 4.3 Generation Quality; 4.4 Case Study, Figure 6 caption); 5 Conclusion; Limitations; References; Appendix A (Algorithm 1, printed up to line 23); Appendix B (Table 4, Equation 5, Figure 7 caption); Appendix C (Table 5, Figure 8 caption); Appendix D (generation settings); Appendix E (Table 6, Table 7). Figures 1 to 3, 5, 6 and 8 are images or captions only, so their plotted values were not read. The page footer is arXiv HTML boilerplate with no instructions addressed to me.
- 2026-12-11: arXiv returned this title for 2512.02337 (lab/fetch.py); nothing was read.
