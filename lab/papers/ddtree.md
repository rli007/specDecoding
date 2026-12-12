---
key: ddtree
title: Accelerating Speculative Decoding with Block Diffusion Draft Trees
authors: Liran Ringel, Yaniv Romano
year: 2026
id: arXiv:2604.12989
url: https://arxiv.org/abs/2604.12989
identity: verified 2026-12-11
depth: read
checked: 2026-11-30
bears_on: rows, drafters
one_line: DDTree builds a best-first draft tree from a block diffusion drafter's per-position distributions and verifies it in one target pass.
---

## What it does

DDTree takes the per-position token distributions from one forward pass of a DFlash block-diffusion drafter (block size 16) and treats each position as an independent marginal. It scores each candidate prefix by the sum of log-probabilities along its path, and a best-first max-heap (Algorithm 1) pops the top-B prefixes under a node budget B, which the paper proves gives the optimal tree for its surrogate objective (Props. 2 and 3). The tree is flattened and verified in one target forward pass using tree attention, so each node attends only to the context, its ancestors and itself. The target then walks the tree with its own decoding rule (greedy or temperature sampling), accepts the matched path, and takes the first unmatched target token as the next bonus token, with the KV cache compacted to the accepted path. The speedup comes from longer accepted prefixes per round (Sec. 5.4), so fewer target verification rounds are needed per generated token; the paper does not reduce per-pass target cost.

## Setup

Targets: Qwen3-4B, Qwen3-8B, and Qwen3-Coder-30B-A3B-Instruct, each paired with its DFlash checkpoint (Sec. 5.1). Precision: bfloat16 only (App. B); no quantized target. Hardware: 8 H200 GPUs, with the evaluation set sharded across workers (App. B). Serving stack: Hugging Face Transformers (Sec. 1 contributions); DDTree target attention uses PyTorch SDPA because FlashAttention-2 lacks the tree pattern, while the DFlash drafter uses FlashAttention-2; baselines run with the faster of SDPA or FlashAttention-2 (App. B). Baselines: autoregressive decoding and vanilla DFlash (Table 1). Datasets: AIME 2024 (30), AIME 2025 (30), Alpaca (128), GSM8K (128), HumanEval (164), LiveCodeBench (128), MATH-500 (128), MBPP (128), MT-Bench (80), SWE-bench Lite (128) (Table 2). Temperatures 0.0 and 1.0; max 2048 new tokens; node budgets {16, 32, 64, 128, 256, 512, 1024}; warmup excluded from timing (App. B).

## Numbers

- Qwen3-8B, temp 0.0, MATH-500: DFlash 5.56x (tau 7.79) vs DFlash+DDTree 7.52x (tau 10.73): End-to-end speedup over autoregressive decoding, DDTree at its best budget vs vanilla DFlash (Table 1, Section 5.2)
- Qwen3-8B, temp 0.0, GSM8K: DFlash 4.78x (tau 6.57) vs DDTree 6.75x (tau 9.54): Speedup and mean acceptance length, DDTree vs vanilla DFlash (Table 1, Section 5.2)
- Qwen3-8B, temp 0.0, AIME 2024: DFlash 5.38x (tau 7.46) vs DDTree 7.35x (tau 10.42): Speedup and mean acceptance length, DDTree vs vanilla DFlash (Table 1, Section 5.2)
- Qwen3-8B, temp 0.0, HumanEval: DFlash 4.84x (tau 6.61) vs DDTree 6.90x (tau 9.67): Speedup and mean acceptance length, DDTree vs vanilla DFlash (Table 1, Section 5.2)
- Qwen3-Coder-30B-A3B, temp 0.0, HumanEval: DFlash 6.09x (tau 8.02) vs DDTree 8.22x (tau 10.72): Speedup and mean acceptance length on the 30B MoE target, DDTree vs vanilla DFlash (Table 1, Section 5.2)
- Qwen3-4B, temp 0.0, Alpaca: DFlash 2.03x (tau 3.11) vs DDTree 3.32x (tau 5.35): Speedup and mean acceptance length, DDTree vs vanilla DFlash; lowest-gain dataset in the table for Qwen3-4B (Table 1, Section 5.2)
- Qwen3-8B, temp 0.0, SWE-bench Lite: DFlash 2.65x vs DDTree 4.23x: Speedup, DDTree vs vanilla DFlash (Table 1, Section 5.2)
- Qwen3-8B, temp 1.0, MATH-500: DFlash 4.56x (tau 6.46) vs DDTree 6.59x (tau 9.54): Speedup and mean acceptance length at temperature 1.0, DDTree vs vanilla DFlash (Table 1, Section 5.2)
- Ratio of DDTree to DFlash speedup, roughly 1.31x to 1.64x across the temp 0.0 rows I computed (my arithmetic from Table 1; the range is not stated in the paper): Relative gain over vanilla DFlash, Qwen3-4B, Qwen3-8B and Qwen3-Coder-30B; the largest I computed was Alpaca on Qwen3-8B (3.36/2.07) (Table 1, Section 5.2 (derived))
- 60 dataset-model-temperature settings, all improved: Count of settings where DDTree beats DFlash (10 datasets x 3 models x 2 temperatures) (Section 5.2)
- Node budgets 16, 32, 64, 128, 256, 512, 1024; best budget per entry in Table 1: Budget sweep range; the paper does not report per-budget numbers at 64 rows or fewer in the text (Table 1 caption, Appendix B)
- Speedup peaks at budgets of about 256 to 512; 1024 gives higher acceptance length but a worse tradeoff: Budget-quality tradeoff on MATH-500, Qwen3-8B, temp 0.0 (figure values not in the text) (Section 5.3, Figure 3)
- B = 512 used for the acceptance-length histogram; full-block acceptance at length 16 is substantially more common with DDTree: Acceptance length distribution, DDTree vs vanilla DFlash, MATH-500, Qwen3-8B, temp 0.0 (no numeric histogram values in text) (Section 5.4, Figure 4)

## Limits the paper states

- The paper states that the optimal budget "can shift across hardware platforms and implementations" (Section 5.3).
- At large budgets the verifier's extra cost for drafted tokens outweighs the gain from longer accepted prefixes; speedup peaks at intermediate budgets (Section 5.3, Figure 3 caption).
- Remark 1: the optimality result is exact for the surrogate objective under the drafter's factorized distribution, not for the true target-model distribution (Section 4.2).
- FlashAttention-2 does not support the tree attention pattern, so DDTree's target uses PyTorch SDPA, while baselines get the faster of SDPA or FlashAttention-2 (Appendix B). The paper says this can only help the baselines.
- Evaluation covers only bfloat16 targets on 8 H200 GPUs; no quantized target or other hardware is reported (Appendix B).
- The paper does not report output-quality metrics; it measures speedup and acceptance length only (Section 5, Table 1).

## Answers to our questions

- 1. Passes over target weights per round; any reduction of target work per accepted token? One target forward pass per round verifies the whole tree (Sec. 4.1 step 3; Sec. 4.4). The paper does not describe skipped layers, sparsity, lower precision, or partial or periodic verification. The gain comes from more accepted tokens per round, so fewer rounds per generated token (Sec. 5.4). (Section 4.1 (steps 2 to 3), Section 4.4, Section 5.4)
- 2. Candidate tokens per verification pass, and how chosen? Up to B tree nodes, where B is swept over {16, 32, 64, 128, 256, 512, 1024}; the root bonus token does not count toward B. Nodes are the top-B prefixes by probability under the drafter's factorized distribution, built by a best-first heap (Algorithm 1), with the optimality argument in Propositions 2 and 3. (Section 4.1, Section 4.2 (Eq. 6, Props. 1-2), Section 4.3 (Alg. 1, Prop. 3), Appendix B)
- 3. Lossless or approximate; how is quality measured? Not stated as a lossless guarantee. The paper says verification follows the target's own decoding rule, greedy or temperature sampling, and accepts a child when the target's chosen token matches it. No rejection-sampling correction is described in the text read. No quality metric is reported; only speedup and acceptance length are measured. (Section 4.4; Section 1 (general statement on speculative decoding); Section 5 (intro to experiments))
- 4. Drafter size, passes per round, extra parameters, drafting cost relative to target? Drafter is the DFlash checkpoint (block size 16), run once per round to give per-position marginals (Sec. 3, 4.1; Appendix B). Its size, extra parameters, and drafting time relative to the target are not stated. The paper says DDTree keeps DFlash's low drafting latency (Sec. 1). Tree construction is O(B log B) heap work (Remark 2), with no timing given. (Section 1, Section 3, Section 4.1, Remark 2, Section 5.1, Appendix B)
- 5. Target models, quantization formats, hardware; any Llama-3.1-8B or 4-bit target? Targets: Qwen3-4B, Qwen3-8B, Qwen3-Coder-30B-A3B-Instruct. Precision: bfloat16. Hardware: 8 H200 GPUs. No Llama-3.1-8B result and no 4-bit or other quantized target appears in the text read. (Section 5.1, Appendix B)
- 6. Headline gain over strongest baseline, and which baseline? The paper states no single headline number in the text read. The strongest baseline is vanilla DFlash (autoregressive decoding is the other). Table 1 entries show DDTree at 1.3x to 1.6x DFlash speedup in the temp 0.0 rows I checked (my arithmetic). The largest single example is Qwen3-8B Alpaca, 3.36x vs 2.07x (ratio about 1.6x). The paper does not compare with EAGLE-3 in its tables, though it cites it in the introduction. (Table 1 (Section 5.2); Section 1)
- 7. Does verification cost grow with tokens verified, or is it flat? Not flat. The paper says verification cost of more drafted tokens eventually outweighs the gain at large budgets, and that verifier cost becomes dominant (Figure 3 caption). No formula or measured cost-vs-rows curve appears in the text (the figure values are images). (Section 5.3 and Figure 3 caption)

## The repo's earlier statements, checked against the paper

- **confirmed**: DDTree builds trees from one DFlash (arXiv 2602.06036) pass. (The tree is built from one block-diffusion drafter forward pass (Contributions, Sec. 4.1). The DFlash paper is cited as arXiv:2602.06036 in reference [4].)
- **not in the paper**: Only the Sphinx-sized (64 rows or fewer) result is ours. (The paper sweeps budgets 16 to 1024 but reports only the best budget per entry in Table 1. It gives no per-budget results at 64 rows or fewer in the text. Figure 3 (budget sweep, MATH-500, Qwen3-8B) is an image with no values in the text.)
- **not in the paper**: Quantized result is ours. (The paper uses bfloat16 only (Appendix B) and reports no quantized target.)
- **confirmed**: Positions are treated as independent marginals. (Section 3: each q_i is a marginal, and the drafter provides a factorized distribution Q (Eq. 2) without conditioning on earlier draft tokens in the block.)
- **confirmed**: Nodes are added best-first by summed log-prob up to the row budget. (Section 4.3: the score is sigma(rho) = sum of log q_i, popped from a max-heap until B nodes (Algorithm 1, Prop. 3). The paper calls B a node budget, and the root does not count toward it (Sec. 4.2).)
- **not in the paper**: ...and there is (remainder of the README claim, truncated in the task text) (The quoted claim is cut off after 'there is', so the remainder could not be tested against the paper.)

## What it means for us

The paper's gains come from accepting longer prefixes per round, not from cheaper target passes: DDTree still does one full target pass per round over up to B tree nodes, with B swept to 1024. Its reported optimum (speedup peaks at 256 to 512 nodes on 8 H200s, bf16) is above our 64-row ceiling, and the paper itself says the optimum shifts with hardware. The drafter stays the single DFlash pass, and the paper reports no drafting cost and no quantized or 4-bit target result, so the quantization question is open.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: DDTree
- As recorded (venue, year): not recorded; memory note gives authors 'Ringel & Romano'; not recorded; authors given as 'Ringel & Romano'
- Repo says: CLAIMS: 'trees from one DFlash (2602.06036) pass. Only the Sphinx-sized (64 rows or fewer) and quantized result is ours.' README: 'Positions are treated as independent marginals, nodes are added best-first by summed log-prob up to the row budget, and there is no extra drafter pass.' Method name is used in many research/ READMEs (not enumerated).
- Repo says: 'ALREADY builds trees from one DFlash pass. Per-position marginals treated as independent (Medusa-style, no parent conditioning, no extra drafter pass), best-first heap under a node budget {16..1024}, one ancestor-masked target pass' (memory). 'constructs trees from block diffusion outputs' (batch1, dated October 4). Tools implement its rule: 'rank paths by the product of raw drafter marginals'.
- Numbers the repo attributes to it (unverified): README: 'Qwen only; MT-Bench 4.28 -> 6.58 at its best budget, up to 1024 nodes'. Memory: Qwen3-8B 4.28 -> 6.58, Qwen3-4B 4.38 -> 6.70, Qwen3-Coder-30B-A3B 3.52 -> 5.36; node budgets 16..1024.
- Numbers the repo attributes to it (unverified): 'MT-Bench greedy tau, best budget: Qwen3-8B 4.28 -> 6.58, Qwen3-4B 4.38 -> 6.70, Qwen3-Coder-30B-A3B 3.52 -> 5.36. Qwen only, no Llama' (memory sd-frontier-survey).
- How the repo got this: CLAIMS section D: 'found by web search on 2026-10-04, 10-08 and 11-12 ... arXiv ids are as recorded at search time; verify each before citing'. Memory: 'found 2026-11-12', 'per-budget tau not extracted'.
- How the repo got this: 'found 2026-11-12' inside a note headed 'Web survey 2026-10-08'; 'per-budget tau not extracted'. No full-read statement.

## Cited in

- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/MEMORY.md
- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/dflash-tree-replay-data-2026-11-12.md
- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/research-direction-2026-11-30.md
- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/sd-frontier-survey-2026-10-08.md
- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/standard-sd-instruct-provenance-2026-11-17.md
- CLAIMS.md
- deliverables/dse_framing_20261027/related_work_index_2026-10-29.md
- research/dflash_tree_replay_20261112/README.md
- research2/specmquant_20260929/briefing/batch1_efficiency_analysis.md
- tools/README.md
- tools/dflash_tree_policies.py
- tools/dflash_tree_replay.py

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2604.12989 (lab/fetch.py); nothing was read.
- 2026-11-30: full text read at https://arxiv.org/html/2604.12989v1; a second reader confirmed 13 of 13 numbers; sections seen: Read in full as HTML, in two WebFetch calls (offset 0, then offset 39956). Both returned verbatim text, so no part is summary-only. Section headings in order: Abstract; 1 Introduction (Contributions); 2 Related Work; 3 Background: Block Diffusion Drafting; 4 The Proposed Method: Diffusion Draft Tree (4.1 Overview, 4.2 Surrogate objective for draft-tree selection, 4.3 Efficient and optimal tree construction, 4.4 Efficient verification and cache update); 5 Experiments (5.1 Experimental setup, 5.2 Main results with Table 1, 5.3 Budget-quality tradeoff with Figure 3, 5.4 Acceptance length distribution with Figure 4); Acknowledgments; References; Appendix A Mathematical proofs; Appendix B Benchmark details with Table 2. Figures 1 to 4 are images, so only their captions were read. Algorithm 1 is present as text. The first call's model-extracted summary said Sections 1 to 4 were absent, which conflicts with the verbatim text it also returned; I relied on the verbatim text. No instructions addressed to the reader appeared in the page text. The page ends after the appendices and site boilerplate.
- 2026-12-11: arXiv returned this title for 2604.12989 (lab/fetch.py); nothing was read.
