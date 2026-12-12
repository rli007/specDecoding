---
key: sequoia
title: Sequoia: Scalable, Robust, and Hardware-aware Speculative Decoding
authors: Zhuoming Chen, Avner May, Ruslan Svirschevski et al.
year: 2024
id: arXiv:2402.12374
url: https://arxiv.org/abs/2402.12374
identity: verified 2026-12-11
depth: read
checked: 2026-11-30
bears_on: rows, hardware, tooling
one_line: Sequoia finds an optimal speculative token tree with dynamic programming and selects tree size and depth for a given hardware platform.
---

## What it does

Corrected by the second reader: Keep the description, except for the claim that 'tree sized so that verification time stays near flat'. The page shows the optimizer trades expected accepted tokens against measured verification time t(n) and draft cost (Section 4.1, reached only via the model-extracted summary). Per that summary, t(n) rises once the token count is large, so verification cost is not described as flat. Other points: Algorithm 1 (DP) and Algorithm 2 (sampling without replacement with uniform fallback once the draft support is exhausted, lines 10-16) are on the verbatim page. CUDA graphs are named in Section 1 (verbatim) as the implementation basis, with launch-overhead purpose coming only from the summary. The page title is 'Sequoia: Scalable and Robust Speculative Decoding', without 'Hardware-aware'. (The first reader had written: Sequoia builds a speculative token tree in two parts. First, a dynamic program picks, for each tree size N, the tree that maximizes the expected number of accepted tokens under a positional acceptance vector (Section 3.1.1, Algorithm 1). Second, the draft model samples children without replacement and the target verifies the whole tree in one forward pass, using an SpecInfer-style residual rule with a uniform fallback once the draft's support is exhausted (Section 3.2.1, Algorithm 2). Per the summary of Section 4.1, a hardware-aware optimizer then picks tree size n and depth d by maximizing G(n,d)/(t(n)+d·c), where t(n) is the measured verify time for n tokens and c is the draft-to-verify cost ratio. The mechanism that makes decoding faster is more accepted tokens per target pass, with the tree sized so that verification time stays near flat. The paper does not reduce the number of target passes or the per-token target work. Per the summary, CUDA graphs are used to cut launch overhead.)

## Setup

Target models (per the summary of Section 4.1): Llama2-7B, Llama2-13B and Vicuna-33B on-device, and Llama2-70B-chat and Llama3-70B-Instruct under offloading. Draft models: JackFram/Llama-68m and Sheared-Llama-1.3B on-device, and Llama2-7B-chat and Llama3-8B-Instruct under offloading. Precision or quantization: not stated. Hardware: A100 (PCIe 80GB) and L40 on-device, and L40 with PCIe4 for offloading. Serving stack: Hugging Face Transformers with PyTorch CUDA graphs, and DeepSpeed-Zero-Inference as the offloading baseline. Baselines: incremental decoding, SpecInfer (5x8 trees on-device, 16x48 under offloading), SpecTr, top-k sampling, and DeepSpeed-Zero-Inference. Datasets: C4, OpenWebText, CNN DailyMail and MT Bench (summary); WikiText-103 for the acceptance and scaling analyses (verbatim, Section 3.1.3). No Llama-3.1-8B target and no 4-bit target appear in what I read.

## Numbers

- 4.04x: Speedup of Llama2-7B on one A100 over incremental decoding, the headline figure (the abstract says 'up to 4.04x'); 4.04x is the T=0 C4 result for tree (128,10) per summary of Table 1 (Abstract and Section 1 (verbatim); Table 1 (summary))
- 9.5x: Per-token speedup of Llama3-70B-Instruct on one L40 under offloading, against DeepSpeed-Zero-Inference (Abstract and Section 1 (verbatim); Table 2 (summary))
- 0.60 s/token: Sequoia per-token latency for Llama3-70B-Instruct offloaded on one L40 (Abstract and Section 1 (verbatim))
- 5.7 s/token: DeepSpeed-Zero-Inference latency for the same offloading setup, the baseline for the 9.5x figure (Section 1 (verbatim))
- up to 33%: More tokens per decoding step for the Sequoia tree than for 16 independent sequences, at tree size up to 512; this is the scaling ablation (Section 1 (verbatim); Section 4.2.1 and Figure 4 left (summary))
- up to 65% and 27%: Speedup of Sequoia's sampling and verification over SpecInfer and over top-k sampling, across temperature and top-p settings (robustness ablation) (Section 1 (verbatim); Section 4.2.2 and Figure 4 right (summary gives 1.65x and 1.27x))

## Not confirmed

A second reading could not find these on the page. Do not quote them.

- 3.45x (SpecInfer); Sequoia is 1.17x over it: SpecInfer speedup on the same Table 1 row as the 4.04x result, Llama2-7B on A100, JF68M draft, T=0, C4, tree (128,10) (Table 1 (summary))
- 24.2 ms/token: Incremental-decoding latency for Llama2-7B on A100, the reference for the on-device speedups (Table 1 caption (summary))
- 0.5 ms/token: Draft speed for JF68M, the on-device draft, on A100 (Table 1 caption (summary))
- 2.54x (Sequoia) vs 2.35x (SpecInfer): Speedups at top-p 0.8, showing robustness to sampling settings (Table 8, Appendix G.4 (summary))
- 3.18x (Sequoia) vs 2.42x (best SpecInfer sweep config): Stochastic decoding, Llama2-7B with JF68M draft, comparing against SpecInfer's best swept configuration (Table 6, Appendix G.2 (summary))
- up to 3.95x: On-device speedup on an L40 instead of an A100 (Table 4, Appendix G.1 (summary))

## Limits the paper states

- Stated by the paper (Appendix B, summary-sourced): the DP's optimality rests on a positional acceptance assumption that ignores prefix context and draft confidence.
- The scaling theorem (Theorem 3.6) needs a power-law acceptance rate, r_k <= 1/k^b; the paper says its observed trees follow this but still needs the assumption for the theory (Section 3.1.2, verbatim).
- The optimal tree depends on the acceptance-rate vector, which varies by model pair, temperature and data domain, and the paper says measuring it is labor-intensive (summary of Appendix B).
- The optimal tree also depends on batch size (summary of Appendix B). The authors expect a single tree to transfer reasonably but leave this to future work (summary).
- Quality is judged by speedup and tokens per step; the paper reports no task-quality metric (summary of Section 4).

## Answers to our questions

- Q1: passes over target weights per round, and whether target work per accepted token is reduced One parallel target forward pass verifies the whole tree each round (Section 1, verbatim: verified 'through a single forward pass of the LLM'). The paper does not reduce target work per accepted token: no skipped layers, sparsity, lower precision, or partial or periodic verification is described in the parts I read. (Section 1 (verbatim); Section 3.2.1 (verbatim); no reduction stated (summary of Sections 4 and 5))
- Q2: candidate tokens checked per verification pass, and how chosen One pass checks all n tree nodes. Tree structure is chosen by the DP, which maximizes expected accepted tokens for a given size n under a positional acceptance vector (Section 3.1.1, verbatim; Algorithm 1). Per summary, the hardware-aware optimizer then picks n and depth d by maximizing G(n,d)/(t(n)+d·c). Measured sizes include 128 on-device and 768 under offloading (summary of Table 1 and Table 2). (Section 3.1.1 and Algorithm 1 (verbatim); Section 4.1 Hardware-Aware Optimization (summary))
- Q3: lossless or approximate, and how quality is measured Intended to be lossless. The paper proves the sampling and verification keeps 'maintaining the target model's output distribution' (Section 3.2.1, verbatim; proof in Appendix F.2.1, not read verbatim). Quality is not measured with task metrics; results are speedups and tokens per step (summary). The paper does not report an empirical output-equality test in what I read. (Section 3.2.1 (verbatim); Appendix F.2.1 (proof, not read verbatim))
- Q4: drafter size, passes per round, extra parameters, drafting cost relative to target Drafters are JF68M (68M), Sheared-Llama-1.3B, Llama2-7B-chat, and Llama3-8B-Instruct. Drafting costs one step per tree depth level, and the objective charges d·c for it. The paper gives JF68M draft speed as 0.5 ms/token against 24.2 ms/token for Llama2-7B incremental decoding on A100. Drafter cost under offloading and any extra trained parameters are not stated. (Table 1 caption (summary); Section 4.1 Hardware-Aware Optimization (summary); Section 3.1.1 and Algorithm 1 (verbatim, no extra parameters described))
- Q5: target models, quantization formats, hardware; any Llama-3.1-8B or 4-bit target result Targets: Llama2-7B, Llama2-13B, Vicuna-33B, Llama2-70B-chat, Llama3-70B-Instruct. Hardware: A100 and L40. No quantization format is named, and no 4-bit target result appears. Llama3-8B-Instruct appears only as an offloading draft, not as a target. No Llama-3.1-8B result appears. (Section 4.1 Setup (summary); Abstract (verbatim, for the model and GPU names))
- Q6: headline gain over strongest baseline, and which baseline The headline 4.04x is over incremental decoding, not a baseline that uses speculation. Against SpecInfer, the strongest baseline in the tables, the gain on the Table 1 row is 1.17x (summary). The largest gain over SpecInfer the paper reports is up to 1.65x (Section 4.2.2, summary). The verbatim introduction gives 'up to 65%' over SpecInfer and '27%' over top-k sampling. (Abstract and Section 1 (verbatim); Table 1 (summary); Section 4.2.2 (summary))
- Q7: does the paper model verification cost growth with tokens verified, or treat it as flat It models it. The optimizer uses t(n), the measured verify time for n tokens, which is flat for small n and grows roughly linearly past a hardware- and model-dependent point. Verification is not treated as flat. The paper says a lower bandwidth-to-FLOPS ratio shifts where t(n) starts to grow. (Section 4.1 Hardware-Aware Optimization and Appendix G.5, Figure 8 (summary); Section 1 (verbatim, memory-bound framing))

## The repo's earlier statements, checked against the paper

- **partly wrong**: our description of the paper (Identity is right, but the abstract does not support the record's statements that Sequoia takes a measured verify-time curve t(N) as given or that tree sizing alone is not new. The abstract says a hardware-aware tree optimizer selects tree size and depth for a given platform, and it also claims a DP tree-structure algorithm and a new sampling/verification method. Those statements would need the full text to check.)
- **confirmed**: Sequoia uses hardware-aware tree sizing from a measured cost curve. (Per summary of Section 4.1 and Appendix G.5, Sequoia picks size and depth with a hardware-aware optimizer using measured t(n) and c. The paper's own title in the arXiv record omits 'Hardware-aware' (see limits).)
- **not in the paper**: Tree sizing alone is not new. (The paper makes no claim about prior tree-sizing work in the parts I read verbatim. Appendix C (Related Work) was not read verbatim.)
- **contradicted**: Picks the best tree per size from a measured verify-time curve. (The per-size DP (Section 3.1.1, Algorithm 1) maximizes expected accepted tokens from acceptance probabilities P[b] and does not use verify time. The measured cost curve enters only in the separate search over (n,d) (summary of Section 4.1).)
- **contradicted**: Takes that curve as given. (Per the summary of Appendix G.5, the paper measures t(n) and c for each model and hardware pair (Figure 8), so it does not take the curve as given.)
- **confirmed**: Oct 28 draft: treats t(N) as an input. (The optimizer formula G(n,d)/(t(n)+d·c) takes t(n) as an input (summary of Section 4.1). The paper also measures that input rather than assuming it, as noted above.)
- **not in the paper**: Memory: 'measure t(n) an...' (The memory note is truncated in the brief, so I cannot check the full claim. The paper does measure t(n) (summary of Appendix G.5).)
- **corrected by the second reader**: the first reader's summary of the method (Keep the description, except for the claim that 'tree sized so that verification time stays near flat'. The page shows the optimizer trades expected accepted tokens against measured verification time t(n) and draft cost (Section 4.1, reached only via the model-extracted summary). Per that summary, t(n) rises once the token count is large, so verification cost is not described as flat. Other points: Algorithm 1 (DP) and Algorithm 2 (sampling without replacement with uniform fallback once the draft support is exhausted, lines 10-16) are on the verbatim page. CUDA graphs are named in Section 1 (verbatim) as the implementation basis, with launch-overhead purpose coming only from the summary. The page title is 'Sequoia: Scalable and Robust Speculative Decoding', without 'Hardware-aware'.)

## What it means for us

["Sequoia still uses one target verification pass per round over a tree of n nodes, and its own cost model charges measured t(n), which is flat for small n and grows past a hardware-dependent point. It does not reduce the number of target weight passes or per-token target work, and it does not quantize the target, so the paper gives no direct evidence for a 4-bit target with about 64 free rows.", "Its verification is lossless by its own proof, which uses sampling without replacement from the draft, and its gains are reported as speedups and tokens per step on A100 and L40 with precision not stated. Drafting enters its objective as a d·c term per depth, and its on-device drafter is 68M parameters, so drafting cost is small there.", "The paper's tree-construction DP needs an acceptance-rate vector measured per model pair, temperature and domain, and the hardware optimizer needs a measured t(n) per device; neither is a fixed input from the paper that the group can reuse without measurement. The paper's headline 4.04x is over incremental decoding and its SpecInfer comparisons are 1.17x and up to 1.65x, not over the group's specific baseline."]

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: Sequoia [15]; Sequoia
- As recorded (venue, year): 'NeurIPS 2024' (index, readable, Oct 28 draft, references.bib) vs 'arXiv:2402.12374, 2024; revised 2025' (ISCA intro); NeurIPS 2024 (memory note of 2026-10-04)
- Repo says: CLAIMS: 'hardware-aware tree sizing from a measured cost curve. Tree sizing alone is not new.' Index: 'Picks the best tree per size from a measured verify-time curve.' 'Takes that curve as given.' Oct 28 draft: treats t(N) as an input. Memory: 'measure t(n) and draft cost c on the device, maximize G(n,d)/(t(n)+d*c)'.
- Repo says: 'already has a hardware-aware tree optimizer: measure t(n) and draft cost c on the device, maximize G(n,d)/(t(n)+d*c)' (memory 10-04). 'Hardware-aware tree optimization already exists in Sequoia' (docs 09-07). Code note: tree_search.py is a ~60-line CPU dynamic program; inputs acceptance_rate_vector, one scalar draft_time, a target_time list; runtime engine is Llama-2-only; 'No license file at all ... re-derive the DP from the paper, do not vendor the file'; last code commit 2024-08-13.
- Numbers the repo attributes to it (unverified): none from the paper's results; memory note records code facts (tree_search.py about 60 lines, no license file, last code commit 2024-08-13)
- Numbers the repo attributes to it (unverified): Objective '(d * draft_time + target_time[i]) / E[accepted]' (memory sequoia note). No speedup numbers quoted.
- How the repo got this: Memory: '2026-11-03 source read of Sequoia tree_search.py', 'Verified 2026-11-03 by two readers plus two refuters (47/47 claims confirmed)' (code, not the paper). Memory: 'Web search on 2026-10-04'. No statement that the paper was read in full.
- How the repo got this: Paper: 'Web search on 2026-10-04'; no full-read statement. Code: '2026-11-03 source read of Sequoia tree_search.py'; 'Verified 2026-11-03 by two readers plus two refuters (47/47 claims confirmed)'.

## Cited in

- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/MEMORY.md
- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/first-author-tradeoff-project.md
- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/sd-prior-art-free-rows-2026-10-04.md
- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/sequoia-eagle-harness-reuse-2026-11-03.md
- CLAIMS.md
- deliverables/dse_framing_20261027/formal_intro_latex/main.tex
- deliverables/dse_framing_20261027/formal_intro_latex/references.bib
- deliverables/dse_framing_20261027/formal_intro_review_2026-11-03.md
- deliverables/dse_framing_20261027/isca_isscc_introduction_v2.md
- deliverables/dse_framing_20261027/paper_draft_intro_methods_2026-10-28.md
- deliverables/dse_framing_20261027/paper_intro_methods_readable_2026-10-29.md
- deliverables/dse_framing_20261027/related_work_index_2026-10-29.md
- deliverables/dse_framing_20261027/research_question_and_introduction.md
- deliverables/dse_framing_20261027/study_scope.md
- deliverables/research_map_20261027/report_index.json (mirror of other files)
- docs/repo_review_throughput_2026-09-07.md
- research2/specmquant_20260929/briefing/batch1_efficiency_analysis.md
- research2/specmquant_20260929/briefing/roofline_progress_summary.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2402.12374 (lab/fetch.py); nothing was read.
- 2026-11-30: full text read at https://arxiv.org/html/2402.12374v3; a second reader confirmed 6 of 12 numbers; sections seen: The HTML page loaded (HTTP 200, 133,721 characters, arXiv v3 dated 05 Jul 2025). The fetch returned verbatim text for only the first 39,956 characters, and the page was cut off in the middle of Algorithm 2 in Section 3.2.1. Verbatim headings seen, in order: Abstract; 1 Introduction; 2 Background (2.1 Tree construction; 2.2 Tree sampling and verification, with SpecInfer, SpecTr, and Naive sampling and top-k sampling); 3 Sequoia; 3.1 Tree construction (3.1.1 Algorithm, with Sequoia Dynamic Programing Algorithm and Algorithm 1; 3.1.2 Theoretical Results; 3.1.3 Empirical Validation); 3.2 Tree sampling and verification (3.2.1 Algorithm, Algorithm 2 partly shown). The table of contents, which I saw verbatim, also lists 3.2.2, 3.2.3, 4 Evaluation (4.1 End-to-end Results, including Hardware-Aware Optimization and Main Results; 4.2 Ablations, 4.2.1 and 4.2.2), 5 Conclusion, Appendix B Limitations, Appendix F, and Appendix G (G.1 to G.5). Everything after the cut (Section 3.2.2 onward, Section 4, Appendices B and G) was read only through a model-extracted summary, not verbatim. So the experiments, the limitations, and every numeric value except those in the abstract and introduction come from that summary. The tree-construction method is verbatim; the hardware-aware optimizer and the t(n) measurements are summary-only.
- 2026-12-11: arXiv returned this title for 2402.12374 (lab/fetch.py); nothing was read.
