---
key: pctree
title: From Chains to Trees: Parent-Conditioned Drafting for Semi-Autoregressive Speculative Decoding
authors: Zixian Li, Tong Li, Chi Xie et al.
year: 2026
id: arXiv:2608.02123
url: https://arxiv.org/abs/2608.02123
identity: verified 2026-12-11
depth: read
checked: 2026-11-30
bears_on: rows, drafters
one_line: PCTree turns a linear DSpark draft into a budgeted tree using parent-conditioned scoring, with no retraining and no extra backbone passes.
---

## What it does

PCTree is a training-free inference policy on top of DSpark, a drafter with a parallel DFlash-style backbone and a low-rank Markov head. One backbone forward per round gives shared base logits for B positions. At each depth, the Markov head is applied to the current frontier of up to k parents in one batched call, so each parent gets its own child distribution, and the top-k children are added to a candidate pool scored by joint path log-probability (Sec. 4.1, Eq. 2-4). The frontier is pruned back to k nodes per depth, which keeps the candidate count bounded, and after B depth stages the global top-N nodes (N=32 including the root, k=4 by default) form a prefix-closed tree (Sec. 4.2). That tree is packed with an ancestor-only mask and verified in one target forward with the greedy tree rule. The speed mechanism is that longer accepted prefixes cut the number of rounds per sample (Table 4: 26.8 to 22.6 at B=16 on GSM8K; Table 6: 39.9 to 35.1 at B=7), which offsets the extra Markov and tree-construction cost, while backbone cost stays the same as DSpark's (Sec. 4.3-4.4, Table 6). With k=1 the method reduces to DSpark's chain (Sec. 4.2).

## Setup

Targets: Qwen3-4B, Qwen3-8B, Qwen3-14B with thinking disabled (Sec. 5.1; Appendix A). Drafts: official DSpark B=7 checkpoints from deepseek-ai for each target; internally trained B=16 drafts using the official DSpark recipe on mlabonne/open-perfectblend (Sec. 5.1; Appendix A). Precision: bfloat16 for target, draft, KV caches and hidden states (Appendix A "Prompts and decoding"). No quantized target, no quantization format, and no 4-bit result. Hardware: one NVIDIA H20 (Sec. 5.1 "Hardware"; Appendix A). Serving stack: PyTorch 2.11, Transformers 5.5, CUDA 12.8, SDPA attention, HuggingFace generation for the AR baseline; greedy decoding, batch size 1, 512-token output cap (Appendix A). Baselines: DSpark as the matched control (k=1, chain); a Shared-Markov tree control (one distribution per depth shared by all parents); EAGLE-3 and DFlash numbers reproduced from the DSpark paper, which the paper says are not same-environment speed comparisons (Sec. 5.1); DFlash+DDTree on the Qwen3-4B B=16 checkpoint as an external tree reference (Sec. 5.3, Table 4). Datasets: GSM8K, MATH-500, AIME25, MBPP, HumanEval, LiveCodeBench, MT-Bench, Alpaca, Arena-Hard (Sec. 5.1; Table 7 gives row counts). Repetition: three full runs for Qwen3-4B B=16 main configurations and Qwen3-4B GSM8K at B=7; other configurations single-run (Sec. 5.1; Appendix A).

## Numbers

- 4.24x to 4.50x (+6.1 +/- 0.9%): AR speedup vs DSpark (chain), Qwen3-4B, GSM8K, B=7, three-run mean, k=4, N=32 (Table 9 (Appendix C); Table 8 (Appendix B); Table 3 (Sec. 5.2))
- 6.14x to 6.60x (+7.5 +/- 1.7%): AR speedup vs DSpark, Qwen3-4B, GSM8K, B=16, three-run mean (Table 9 (Appendix C); Table 8; Table 3 (Sec. 5.2); Abstract)
- 9.41 to 11.16 (tau): Mean acceptance length tau, DSpark vs PCTree, Qwen3-4B, GSM8K, B=16 (Table 2 (Sec. 5.2); Table 5; Table 6)
- 10.225 (Shared-Markov) to 11.156 (PCTree); +9.1%: Mean tau, parent-independent tree control vs PCTree, same DSpark checkpoint, GSM8K, B=16, k=4, N=32 (Table 4 and Sec. 5.3 (Mechanism result))
- DSpark 53.78%, Shared-Markov 29.88%, PCTree 32.90% (verified-node utilization); rounds/sample 26.812, 24.718, 22.632: Node utilization and rounds per sample, GSM8K, B=16, k=4, N=32 (Table 4 (Sec. 5.3))
- DFlash+DDTree tau 7.485, 33.826 rounds/sample, utilization 20.92%: External tree reference (different draft checkpoint), GSM8K, B=16, N=32; no AR speedup given for it (Table 4 and Sec. 5.3 (External tree reference))
- Rounds/sample 39.9 to 35.1 (B=7); 26.8 to 22.6 (B=16). Markov+tree latency 0.65 to 3.52 ms (B=7); 1.09 to 5.24 ms (B=16). Backbone 3.46 ms (B=7), 3.55 ms (B=16): Per-round phase cost, DSpark vs PCTree, Qwen3-4B, GSM8K, k=4, N=32 (Table 6 (Sec. 5.4.3))
- tau 9.41, 10.85, 11.16, 11.14; AR speedup 6.14x, 6.58x, 6.60x, 6.59x: Branching-factor sweep k=1, 2, 4, 8 at N=32, Qwen3-4B, GSM8K, B=16 (k=1 equals DSpark) (Table 5 (Sec. 5.4.1))
- AR speedup 2.48x to 3.20x (+29.3%): DSpark vs PCTree, Qwen3-4B, MT-Bench, B=7 (largest gain at B=7 in the Table 3 set) (Table 8 (Appendix B); Table 3 (Sec. 5.2))
- AR speedup 3.74x to 4.27x: DSpark vs PCTree, Qwen3-4B, HumanEval, B=7 (Table 8 (Appendix B); Table 3 (Sec. 5.2))
- AR speedup 4.51x to 5.07x: DSpark vs PCTree, Qwen3-4B, AIME25, B=16 (Table 8 (Appendix B))
- AR speedup 4.28x to 4.88x: DSpark vs PCTree, Qwen3-14B, GSM8K, B=7 (Table 8 (Appendix B))
- AR speedup 3.1% to 29.5% gain over DSpark at B=7 across nine benchmarks and three targets; tau improves in every model-task pair: Headline range of measured AR-speedup gains over matched DSpark (Abstract; Sec. 1 (summary of Table 8))

## Limits the paper states

- Paper's own limitations (Sec. 6): (1) tree quality stays bounded by the pretrained draft distributions; a training-free expansion policy cannot fix a systematically weak Markov head. (2) Layer-wise top-k pruning is a heuristic and may drop a globally optimal path under the node budget N. (3) Very large k or N can make draft construction and verify attention non-negligible on small targets or memory-tight devices. (4) AR-speedup gains depend on hardware, precision, attention kernels and the tree budget.
- Sec. 5.1 and Appendix C: most main-table configurations were run once; only Qwen3-4B B=16 and Qwen3-4B GSM8K at B=7 were repeated three times. The paper says the decimals of single-run entries should not be read as statistical confidence.
- Sec. 5.4.2: AR speedup is non-monotonic in N (peaks at N=32 for B=7 and N=64 for B=16, then declines); the paper says the N=32 main setting was pre-specified, not tuned on GSM8K test data.
- Sec. 7: the paper says the AR-speedup measurements 'suggest' end-to-end gains, and the benefit is largest when early rejection makes long linear blocks inefficient.
- Scope: all results are on Qwen3 BF16 targets on one H20 with HuggingFace-based AR baseline. Only bfloat16 is used (Appendix A); quantization is not studied. EAGLE-3 and DFlash numbers come from the DSpark paper and are not same-environment comparisons (Sec. 5.1). The B=16 drafts are internally trained and not released by name in the paper.
- Sec. 4.2: the 'standard greedy tree speculative-decoding rule' is used; the paper does not discuss sampled decoding or claim output equivalence.

## Answers to our questions

- 1. Passes over target weights per round; reduction of target work per accepted token? One target forward verifies the packed tree per round (Sec. 4.2: 'verified in one target-model forward'). The paper does not reduce target work per pass: no skipped layers, sparsity, lower precision, or partial or periodic verification is mentioned. Gains come from fewer rounds per sample (Table 4: 26.812 to 22.632 at B=16; Table 6: 39.9 to 35.1 at B=7), so target passes per generated token fall because acceptance rises. (Sec. 4.2; Sec. 5.3 and Table 4; Sec. 5.4.3 and Table 6)
- 2. Candidate tokens (tree nodes or rows) per verification pass and how chosen? The default verification budget is N=32 nodes including the root, with local branching k=4. Each depth takes the top-k children of each frontier parent by Markov-conditioned joint log-probability; the frontier is pruned to the top k nodes; after B stages the global top N nodes by score form a prefix-closed tree (ties broken by depth then stable ID). Candidate pool size is at most k+(B-1)k^2. Verification uses an ancestor-only tree mask, and root-to-leaf retrieve rows are compared against target logits. The paper sweeps k in {1,2,4,8} (Table 5) and N (Sec. 5.4.2, Figure 5). (Sec. 4.1 (Eq. 4 and bound on pool size); Sec. 4.2 and Algorithm 1; Appendix A 'Tensor implementation'; Table 5; Sec. 5.4.2)
- 3. Lossless vs approximate output, and how quality is measured? Not stated as lossless. The paper says it 'report[s] greedy target verification' and uses the standard greedy tree speculative-decoding rule (Sec. 5.1; Sec. 4.2). It does not compare outputs to the target's own greedy or sampled output and reports no output-quality metric. Metrics are acceptance length tau, rounds per sample, survival curves, and AR speedup. Sampled decoding is not evaluated. (Sec. 5.1 'Decoding hyperparameters' and 'Metrics'; Sec. 4.2; Appendix A 'Prompts and decoding')
- 4. Drafter size, passes per round, extra parameters, and drafting cost relative to target? The drafter is DSpark's parallel block backbone (DFlash-style) plus a low-rank Markov head. The parameter count is not stated. Per round it runs one backbone forward and B sequential Markov stages, one batched call per depth (B=7 or 16). PCTree adds no parameters and no training. Per-round phase latency on GSM8K, Qwen3-4B, k=4, N=32: backbone 3.46 ms (B=7) and 3.55 ms (B=16); Markov+tree 3.52 ms (B=7) and 5.24 ms (B=16) for PCTree, versus DSpark's Markov 0.65 ms and 1.09 ms. Drafting cost relative to a target forward pass is not stated; the paper does not give a target forward time. (Sec. 3.2 (Eq. 1); Sec. 4.1; Sec. 4.3; Sec. 4.4 (Complexity); Table 6 (Sec. 5.4.3))
- 5. Which target models, quantization formats and hardware were measured? Any Llama-3.1-8B or 4-bit result? Targets: Qwen3-4B, Qwen3-8B, Qwen3-14B (thinking disabled). Precision: bfloat16 throughout, with no quantized format. Hardware: one NVIDIA H20, with PyTorch 2.11, Transformers 5.5, CUDA 12.8, SDPA attention. No Llama-3.1-8B result and no 4-bit or quantized target result appears anywhere on the page. (Sec. 5.1 'Models' and 'Hardware'; Appendix A 'Prompts and decoding' and 'Software and hardware'; Table 2 and Table 8 (model rows))
- 6. Headline gain over strongest baseline, and which baseline? The matched baseline is DSpark (chain). Headline: Qwen3-4B GSM8K at B=16, AR speedup 6.14x to 6.60x (+7.5 +/- 1.7%) and tau 9.41 to 11.16. At B=7 the abstract gives a 3.1% to 29.5% range of AR-speedup gains over DSpark across nine benchmarks. Other comparisons: Shared-Markov tree control at tau 10.225 (not a speedup). DFlash+DDTree at tau 7.485 uses a different checkpoint, and the paper gives no AR speedup for it. EAGLE-3 and DFlash rows come from the DSpark paper and are not same-environment. (Abstract; Table 3 and Table 9 (Sec. 5.2 and Appendix C); Table 4 (Sec. 5.3); Table 2 (EAGLE-3 and DFlash rows, marked as reproduced))
- 7. Does verification cost grow with tokens verified, or is verification treated as flat? Not modeled. The paper says verification is 'one target forward' and gives no per-token verification cost function. Limitation 3 says very large k or N makes draft construction and verify attention non-negligible. Sec. 5.4.2 reports that AR speedup is non-monotonic in N (peaks at N=32 for B=7, N=64 for B=16) because the extra tree construction and verification work outweighs the small acceptance gain. Table 6 reports draft-phase latency only; no target-verification latency by node count is given. The Figure 5 sweep is shown only as a figure whose text was not readable. (Sec. 6 item (3); Sec. 5.4.2 and Figure 5 caption; Table 6 (Sec. 5.4.3))

## The repo's earlier statements, checked against the paper

- **confirmed**: PCTree: 'applies conditional scoring to multiple parents, producing a budgeted tree from one backbone invocation'. (Mostly right. The paper says PCTree scores all frontier parents with the pretrained Markov head (batched per depth) and verifies a budgeted tree in one target forward, with one parallel backbone forward per round (Abstract; Sec. 4.1-4.2). Caveat: the drafter is not a single invocation. It runs one backbone forward plus B sequential Markov stages, one per depth (Sec. 4.1, Sec. 4.4, Table 6). The 'one backbone invocation' wording is accurate, but the full drafter makes B+1 sequential calls.)
- **confirmed**: The paper is 'From Chains to Trees: Parent-Conditioned Drafting for Semi-Autoregressive Speculative Decoding' and names the method PCTree (Parent-Conditioned Drafting Tree). (Title on the arXiv HTML page (arXiv:2608.02123v1, cs.CL, 03 Aug 2026): 'From Chains to Trees: Parent-Conditioned Drafting for Semi-Autoregressive Speculative Decoding'. The abstract names the method 'Parent-Conditioned Drafting Tree (PCTree)'. Authors are from OPPO AI Center.)

## What it means for us

PCTree keeps one target verification pass per round over a packed tree of at most 32 nodes (k=4 by default), so it only helps if your 4-bit verification pass stays cheap across that many rows; the paper's own ablation shows speedup peaks at N=32 (B=7) or N=64 (B=16) and then falls. Its gain is fewer rounds per sample, not less target work per pass, and its drafting overhead (Markov+tree 5.24 ms vs 1.09 ms for DSpark at B=16, on an H20 in BF16) is measured against no target-time baseline here. The paper reports only greedy tree verification in bfloat16 on Qwen3-4B/8B/14B; it says nothing about quantized targets, 4-bit weights, Llama-3.1-8B, or whether output matches the target's sampled output.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: PCTree [outside assigned sources]; PCTree
- As recorded (venue, year): not recorded
- Repo says: 'applies conditional scoring to multiple parents, producing a budgeted tree from one backbone invocation'.
- Repo says: 'applies conditional scoring to multiple parents, producing a budgeted tree from one backbone invocation'; 'The long-horizon checkpoints were trained for that horizon.'
- Numbers the repo attributes to it (unverified): 'greedy Qwen3-8B, 16-level, 32-node results report mean useful lengths of 11.50 on GSM8K, 9.65 on HumanEval, and 5.63 on MT-Bench'
- Numbers the repo attributes to it (unverified): 'greedy Qwen3-8B, 16-level, 32-node results report mean useful lengths of 11.50 on GSM8K, 9.65 on HumanEval, and 5.63 on MT-Bench' (useful_compute_directions.md).
- How the repo got this: no per-paper statement; note says 'This is a research synthesis and proposed experiment plan.'
- How the repo got this: no per-paper statement; file-level: 'This is a research synthesis ... No new GPU runs or implementations of the cited methods were performed for this note.'

## Cited in

- research2/specmquant_20260929/briefing/useful_compute_directions.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2608.02123 (lab/fetch.py); nothing was read.
- 2026-11-30: full text read at https://arxiv.org/html/2608.02123v1; a second reader confirmed 13 of 13 numbers; sections seen: Read in full as verbatim page text in two WebFetch calls: the first covered the start of the page through the Table 3 GSM8K row (B=7); the second, using offset 39956, covered the rest through the appendices and reporting-errors footer. Headings seen, in order: Abstract; 1 Introduction; 2 Related Work (Speculative decoding and tree verification; Parallel drafting; Trees from parallel drafts; Semi-autoregressive speculative decoding); 3 Preliminaries (3.1 Speculative Decoding; 3.2 DSpark, with Parallel backbone, Sequential Markov head, Scope); 4 PCTree (Failure mode of parent-independent trees; 4.1 Markov Tree Expansion, with Relation to dynamic trees and beam search; 4.2 Budgeted Selection and Tree Verification; 4.3 Why Trees Help under Shared Logits; 4.4 Complexity); 5 Experiments (5.1 Setup: Models, Baselines, Decoding hyperparameters, Metrics, Hardware, Measurement protocol and uncertainty, Benchmarks; 5.2 Main Results: Acceptance Length, with Relative improvement by block size and Scaling across target sizes; 5.3 Mechanism Isolation; 5.4 Ablation Studies, with 5.4.1 Branching factor k, 5.4.2 Verification budget N, 5.4.3 Cost breakdown); 6 Limitations; 7 Conclusion; References; Appendix A Full Experimental Protocol; Appendix B Complete AR-Speedup Results; Appendix C Repeatability Check; Appendix D Reproducibility Statement. Figures 1-5 are referenced; their images are not readable as text, so only their captions were seen. The first fetch's model-extracted summary wrongly said the page started partway through Table 2; the verbatim text was read instead, so no part of this report rests on the summary. Page text contained no instructions addressed to this reader.
- 2026-12-11: arXiv returned this title for 2608.02123 (lab/fetch.py); nothing was read.
