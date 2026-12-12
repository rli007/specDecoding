---
key: graft
title: Draft Less, Retrieve More: Hybrid Tree Construction for Speculative Decoding
authors: Yuhao Shen, Tianyu Liu, Xinyi Hu et al.
year: 2026
id: arXiv:2605.20104
url: https://arxiv.org/abs/2605.20104
identity: verified 2026-12-11
depth: read
checked: 2026-12-11
bears_on: rows, drafters
one_line: Graft is a training-free, lossless method that combines pruning a draft tree with retrieving tokens to fill the gaps that pruning opens.
---

## What it does

Graft is a training-free, lossless hybrid tree builder on top of an EAGLE-3 tree drafter. The drafter's cumulative path confidence is checked at a few calibrated depths (Section 3.1, Eqs. 5-7); when confidence is low, the draft tree is pruned and its slots are released. The released slots are then filled with retrieved candidates (Section 3.2): a GPU-resident successor matrix (top-k next tokens per vocabulary token) is read by row-column gathers from the root token, with a fixed, rank-weighted template chosen by the pruning stage. Draft nodes and retrieved nodes are flattened into one tree with total size K_max (Eq. 11), and the target verifies it in one tree-attention pass (Section 3.3). The speed gain comes from spending less on autoregressive drafting while keeping the same verification size. The matrix is refreshed from target distributions over all verified nodes, including rejected ones (Eq. 12), and the paper states retrieved tokens are only proposals that the standard speculative rule accepts.

## Setup

Targets: Vicuna-13B, LLaMA-3.1-8B, Qwen3-8B/32B/235B (short context); LLaMA-3.1-8B and Qwen3-4B/8B/14B (long context) (Section 4.1, verbatim). Drafters: EAGLE-3 2K for short context; EAGLE3-64K (YaRN-adapted, following SpecPV) for long context (Sections 3.3, 4.1). Precision/quantization: not stated in the verbatim text I read. The later summary says bfloat16 with no quantization (Appendix C.2), which I could not verify. Hardware: 8 NVIDIA H20 GPUs, greedy decoding unless noted (Section 4.1). Serving stack: HuggingFace transformers for short and long context, with PyTorch SDPA attention in long-context runs and chunked prefill for long prompts; SGLang for the batch 1-16 high-concurrency sanity check (Section 4.1; Section 3.3; Section 4.4). Baselines: standard SD; Lookahead, PLD, SAMD, TR; Medusa, EAGLE-3; DDD, ECHO; long context adds MagicDec, TokenSwift, TriForce, EAGLE3-64K (Section 4.1). Datasets: HumanEval, GSM8K, CNN/DM, Alpaca, MT-Bench (short); QMSum, GovReport, MultiNews, LCC, RepoBench-P from LongBench (long); ShareGPT for warm-up (Sections 4.1, 4.3).

## Numbers

- 5.41×: Graft speedup on HumanEval, Vicuna-13B, greedy, vs vanilla decoding (peak cell in the table) (Table 1 (Section 4.2 text repeats the 1.83× to 5.41× range))
- Graft 4.20× vs ECHO 4.07× vs EAGLE3-2K 3.91×: average speedup, Vicuna-13B, short context (ECHO is the strongest tree baseline in the table) (Table 1, Avg. Speedup column)
- Graft 3.97× vs ECHO 3.86× vs EAGLE3-2K 3.73×: average speedup, LLaMA-3.1-8B, short context (Table 1)
- Graft 2.43× vs ECHO 2.27× vs EAGLE3 2.10×: average speedup, Qwen3-8B, short context (Table 1)
- Graft 2.49× vs ECHO 2.31× vs EAGLE3 2.12×: average speedup, Qwen3-32B, short context (Table 1)
- Graft 2.09× vs ECHO 1.92× vs EAGLE3-2K 1.71×: average speedup, Qwen3-235B, short context. The text gives 21.8% over EAGLE-3; the table ratio 2.09/1.71 is about 22.2% (Table 1; Section 4.2 text)
- ECHO-relative gains 3.2%, 2.9%, 7.0%, 7.8%, 8.9%; MAT up 4.5%, 4.0%, 5.4%, 7.7%, 8.3%: average speedup and MAT gain of Graft over ECHO, for Vicuna-13B, LLaMA-3.1-8B, Qwen3-8B, Qwen3-32B, Qwen3-235B (Section 4.2, item (2) Retrieval over Pruning Alone)
- Graft 3.22× vs EAGLE3-64K 2.92× (+10.3%); MagicDec 0.74×, TokenSwift 1.67×, TriForce 1.81×: average decoding speedup, LLaMA-3.1-8B, long context (QMSum, GovReport, MultiNews, LCC, RepoBench-P) (Table 2; Section 4.2 item (3))
- Graft 2.17× vs EAGLE3-64K 1.86× (+16.6%); Qwen3-8B 1.85× vs 1.54× (+20.2%): average decoding speedup over EAGLE3-64K, Qwen3-14B and Qwen3-8B, long context (Table 2 (Section 4.2 text gives the percentages))
- LLaMA3.1-8B: full 3.97× vs 3.74× (w/o retrieval) vs 3.62× (w/o prune); Qwen3-8B: full 2.43× vs 2.20× vs 1.95×: component ablation, average speedup, same total candidate budget (Section 4.3, Component Analysis (text; Figure 5 plot))
- 0.37 MB at 5 warm-up rounds (default); HumanEval speedup 2.37× at 0 rounds to 2.51× at 5; 2.32 MB at 50 rounds: adjacency-matrix storage and speedup vs warm-up rounds, Qwen3-32B (Table 4; Section 4.3, Warm-up Start)
- Graft 3.43× vs ECHO 3.32× vs EAGLE3 3.17×: average speedup, LLaMA-3.1-8B, stochastic decoding T=1, five benchmarks (Table 5; Section 4.4 Temperature sampling)

## Limits the paper states

- Stated in the paper (verbatim, Section 4.2 and 4.3): the gain depends on the prompts or history containing useful local transition structure; retrieval is only as good as the recent successor statistics it has.
- Stated in the paper (verbatim, Section 4.4 High-Batch Scalability, cut off): batched serving favors fixed CUDA graphs and batch-aligned verification, which makes the dynamic-depth benefit hard to realize directly.
- Stated in the paper (summary only, not verbatim): the SGLang high-concurrency implementation does not yet optimize retrieval kernels or scheduling, and the DFlash block-drafter extension is preliminary, with confidence-guided block pruning needing more design work.
- Stated in the paper (verbatim, Section 4.1): baselines were reproduced with official configs and only on the model families their public code supports, so not every baseline runs on every target; the long-context results use a YaRN-adapted EAGLE3-64K draft because public tree-drafter checkpoints are mostly trained near 2K context.
- Not measured in what I read: the paper does not quantify how verification cost grows with the number of rows beyond saying the tree-attention mask shape is unchanged at fixed K_max; its runtime-overhead analysis (Appendix E) was not read verbatim.
- Not stated: quantized targets, 4-bit or other low-bit weights, and any measurement on memory-bandwidth-bound edge or accelerator hardware. All runs are on 8 H20 GPUs.
- Internal arithmetic note (my calculation from printed table values): the text's 5.9% over EAGLE-3 on LLaMA-3.1-8B does not match the table averages (3.97 vs 3.73, about 6.4%). Also 21.8% on Qwen3-235B vs about 22.2% from Table 1. Neither changes the paper's conclusion, but the averaging method is not described in the text I read.

## Answers to our questions

- 1. Does a second source (LM, retriever, n-gram, second drafter) add candidates to the same tree? How are the two merged, which slots/nodes each gets, how ranked, and under what budget? Yes, but the second source is not a model. It is a GPU-resident successor matrix (top-k next tokens for each vocabulary token), read by row-column gathers from the root token. After the pruning checkpoint is decided, the retained EAGLE-3 draft nodes and the retrieved nodes are merged into one tree of size K_max (Eq. 11). The stage fixes the split: at the earliest pruning stage, 8 draft nodes and 52 retrieval slots; at the middle stage, 24 and 36; at the deepest stage, 40 and 20. Ranking: draft candidates are scored by cumulative path log-probability (Eq. 5-6). Retrieved candidates are not scored against draft candidates. Within the retrieval template, higher-ranked successors get more children and deeper chains, and lower-ranked successors keep limited width. Total budget: K_max = 60 in the implementation (Section 3.2). Note: the stage-to-split mapping and the 60 total are verbatim in Section 3.2. (Section 3.2 (Lightweight parallel retrieval; Stage-adaptive retrieval templates; Eq. 9-11); Section 3.1 (Eqs. 5-8); Section 4.3 (Effect of Retrieval Depth and Width))
- 2. Does any helper model (other than drafter and target) read the draft before the target, and does it re-rank, prune, extend or replace candidates? Whole tree in one pass with tree attention, or token by token? No helper model is described. The only neural drafter is EAGLE-3, which runs as usual. Pruning uses the drafter's own path confidence against calibrated thresholds (Eq. 6-7). The retrieval component is a table lookup, not a model: each retrieved node is set from its parent's matrix row, indexed by the template rank (Eq. 10). It does not re-rank or replace drafter candidates; it fills the slots the pruning frees. The hybrid tree is flattened and verified in one parallel tree-attention pass (Section 3.3). Retrieved nodes are verified by the target like any draft node; no token-by-token step is added. (Section 3.1 (Eqs. 5-7); Section 3.2 (GPU-resident adjacency matrix; Eq. 10); Section 3.3 (Hybrid-tree verification))
- 3. Is the output exactly the target's (lossless)? Under which acceptance rule? Does any intermediate model ever accept tokens without the target checking them? Lossless is claimed (abstract and Section 3.3). The paper says the acceptance rule is unchanged and is the standard speculative decoding rule, under which every output token must be accepted by the target; retrieved tokens are described as proposals, not committed outputs. The main experiments use greedy decoding; Table 5 tests T=1 stochastic decoding. The verbatim text does not name the acceptance rule by its method (greedy vs speculative sampling) beyond the 'standard speculative decoding rule'. The later summary says speculative sampling with resampling from the target (Appendix B.4), which I could not read verbatim. No intermediate model accepts tokens. The matrix is updated from target distributions over verified nodes, including rejected ones (Eq. 12). That is a state update, not an acceptance step. (Section 3.3 (Hybrid-tree verification; Warm-up and online update; Eq. 12); Section 4.1 (Metrics); Section 4.4 (Temperature sampling, Table 5); abstract for 'lossless')
- 4. How many target passes per round, how many tree nodes/rows does each pass verify, and how does the paper say verification cost grows with rows? One target pass per round: the whole hybrid tree is sent in one parallel verification pass (Section 3.3). Each pass verifies K_max = 60 nodes in the implementation (Section 3.2, which says 'a 60-node verification budget'), split between retained draft nodes and retrieved nodes by pruning stage. The paper says the tree-attention interface and mask shape are unchanged because the node count is fixed, and that pruning does not inflate target-side verification cost (Section 3.1 and 3.3). It does not give a cost-per-row curve in the text I read. The runtime-overhead appendix (Appendix E) was not read verbatim. (Section 3.1 (after Eq. 8); Section 3.2 (stage budget paragraph); Section 3.3 (Hybrid-tree verification))
- 5. Size, precision and attention context of every extra model; time each adds per round vs the target pass. No extra neural model. The 'extra' structure is the adjacency matrix: |V| x k token IDs stored on GPU, with k described as small in practice (Eq. 9). Warm-up storage for Qwen3-32B is 0.13 MB at 1 round, 0.37 MB at 5 rounds (default), and 2.32 MB at 50 rounds (Table 4). It has no attention context. Long-context verification uses SDPA and chunked prefill for long prompts (Section 3.3). Lookup cost: the paper says a template's total lookup work is O(N_s) and is bounded by O(B_s d_s), and that nodes at the same depth are gathered in parallel, so the critical path scales with depth (Section 3.2). Time per round for the lookup, and its ratio to a target pass, is not quantified in the text I read; Appendix E was not read verbatim. The EAGLE-3 drafter's size and precision are not stated in the text I read. (Section 3.2 (GPU-resident adjacency matrix, Eq. 9; Lightweight parallel retrieval); Table 4 (Section 4.3, Warm-up Start); Section 3.3 (Long-context adaptation))
- 6. Target and draft models; target precision (quantized?); hardware (GPU, CPU, edge, memory-bandwidth bound?); baselines (which tree method); headline gain over the strongest tree baseline. Targets: Vicuna-13B, LLaMA-3.1-8B, Qwen3-8B/32B/235B (short); LLaMA-3.1-8B, Qwen3-4B/8B/14B (long). Drafters: EAGLE-3 2K (short), EAGLE3-64K (long). Precision: not stated in the verbatim text; the summary says bfloat16 without quantization, which I could not verify. So the target is not stated as quantized. Hardware: 8 NVIDIA H20 GPUs; no edge or CPU runs. The paper frames the problem as VRAM-bandwidth and compute overhead from wide trees but gives no bandwidth-bound measurement. Strongest tree baseline: ECHO (dynamic-depth pruning, Table 1), with DDD and EAGLE-3 also reported. Headline: average speedup over ECHO +2.9% to +8.9% across the five short-context model groups (Section 4.2; Table 1). Over EAGLE-3-2K, up to 21.8% on Qwen3-235B (Section 4.2). Long context: 3.22x average on LLaMA-3.1-8B, +10.3% over EAGLE3-64K (Table 2). (Section 4.1 (Datasets and models; Baselines and implementation); Table 1; Table 2; Section 4.2 (Main Results))

## The repo's earlier statements, checked against the paper

- **confirmed**: Graft (retrieval): batch1 note: 'specifically combines pruning and retrieval'. (Abstract says Graft 'couples pruning and retrieval as mutually reinforcing operations'. The exact wording of our note is not in the paper; the substance matches.)
- **confirmed**: Memory: fills 'a fixed 60-node verify budget with retrieved candidates that need no drafter pass'. (Section 3.2 verbatim: 60-node verification budget in the implementation, and the retrieved nodes come from a table lookup rather than a drafter model. The EAGLE-3 drafter still runs for the retained draft nodes, and the split changes by pruning stage (8/52, 24/36, 40/20).)
- **not tested**: Oct 28 draft and diagnosis only name it ('PEARL, SSD, Mirror-SD, PARD, Graft own the territory'). (This is about our own work's positioning, not a claim about the paper.)
- **confirmed**: With Token Recycling: 'fill a fixed 60-node verify budget with retrieved candidates that need no drafter pass (<2 MB table)' (memory). (60-node budget and no-drafter retrieval are verbatim (Section 3.2). Table 4 gives 0.37 MB at the default 5 warm-up rounds and 1.45 MB at 25 rounds, but 2.32 MB at 50 rounds, so '<2 MB' holds only up to about 25 rounds. The table is for Qwen3-32B. Token Recycling is cited as the template's inspiration (Section 3.2), not as a method the paper's 60-node budget is taken from.)
- **confirmed**: 'specifically combines pruning and retrieval' (batch1). (Same as the first item: abstract says Graft couples pruning and retrieval as mutually reinforcing operations.)
- **confirmed**: '5.9% average improvement over EAGLE-3 on Llama-3.1-8B in its short-context setup' (batch1 no (Section 4.2 (verbatim) states 5.9% on LLaMA3.1-8B over EAGLE-3 in the short-context setting. The text is cut off in our note after '(batch1 no', so the parenthetical could not be checked. Table 1 averages (3.97 vs 3.73) give about 6.4% by my arithmetic, so the paper's 5.9% is from a different averaging, which the text does not describe.)

## What it means for us

The method keeps one target pass per round over a fixed K_max = 60 row tree, and retrieved candidates add no target pass and no drafter pass, so the gain is aimed at more accepted tokens per pass at the same row count. Drafting work is reduced by pruning (8 to 40 retained EAGLE-3 nodes per stage), and the second source is a GPU table gather over a |V| x k token-ID matrix rather than a second model. The paper does not quantize its target and gives no 4-bit results; the only precision statement (bfloat16, in the later summary) is unverified, so what survives 4-bit quantization is untested by this paper.

For card H39: the second source of candidates is a successor table, not a model. It is close to our word-pair evidence (`counts` and the tiny judge), but used to add tokens into freed slots, not to rank the drafter's.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: Graft [outside assigned sources]; Graft (retrieval)
- As recorded (venue, year): not recorded
- Repo says: batch1 note: 'specifically combines pruning and retrieval'. Memory: fills 'a fixed 60-node verify budget with retrieved candidates that need no drafter pass'. Oct 28 draft and diagnosis only name it ('PEARL, SSD, Mirror-SD, PARD, Graft own the territory').
- Repo says: With Token Recycling: 'fill a fixed 60-node verify budget with retrieved candidates that need no drafter pass (<2 MB table)' (memory). 'specifically combines pruning and retrieval' (batch1).
- Numbers the repo attributes to it (unverified): '5.9% average improvement over EAGLE-3 on Llama-3.1-8B in its short-context setup' (batch1 note); '+5.9% speed, +0.09 accepted tokens' (memory); '+6%' (roofline summary)
- Numbers the repo attributes to it (unverified): '+5.9% speed, +0.09 accepted tokens on Llama-3.1-8B' (memory 10-04); '5.9% average improvement over EAGLE-3 on Llama-3.1-8B in its short-context setup' (batch1); '+6% over EAGLE-3 on Llama-3.1-8B | Reported' (roofline_progress_summary).
- How the repo got this: Memory: 'Web search on 2026-10-04'. No full-read statement.
- How the repo got this: 'Web search on 2026-10-04'; no full-read statement.

## Cited in

- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/MEMORY.md
- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/sd-frontier-survey-2026-10-08.md
- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/sd-prior-art-free-rows-2026-10-04.md
- deliverables/dse_framing_20261027/diagnosis_2026-10-28.md
- deliverables/dse_framing_20261027/paper_draft_intro_methods_2026-10-28.md
- research2/specmquant_20260929/briefing/batch1_efficiency_analysis.md
- research2/specmquant_20260929/briefing/roofline_progress_summary.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2605.20104 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: full text read at https://arxiv.org/html/2605.20104v1; a second reader confirmed 12 of 12 numbers; sections seen: Read verbatim, in order: Abstract; 1 Introduction; 2 Preliminary Study (2.1 The Dynamic-Tree Frontier; 2.2 Retrieval as Budget Compensation); 3 Graft (3.1 Dynamic-Depth Pruning for Budget Release; 3.2 Retrieval-Grafted Tree Construction, with GPU-resident adjacency matrix, Lightweight parallel retrieval, Stage-adaptive retrieval templates; 3.3 Hybrid Verification and Online Update, with Hybrid-tree verification, Warm-up and online update, Long-context adaptation); 4 Experiments (4.1 Experimental Setting, with Datasets and models, Baselines and implementation, Metrics; 4.2 Main Results, Short-context case, Long-context case; 4.3 Ablation Studies, Component Analysis, Context length scaling, Warm-up Start, Effect of Retrieval Depth and Width; 4.4 Discussions, Temperature sampling, High-Batch Scalability, cut off mid-sentence). Verbatim text covers characters 0 to about 79,912 of 189,500. Cut-off point: inside 4.4 High-Batch Scalability. Everything after that (rest of 4.4, 4.5 Future Works, 5 Related Works, 6 Conclusion, references, Appendices A to G, including the Appendix B.4 acceptance rule, Appendix C.2 precision, Appendix E runtime overhead and Table 7) was seen only as a model-extracted summary, not verbatim, and the final roughly 9,600 characters were not read at all. Second fetch was the same URL at offset 39956.
- 2026-12-11: arXiv returned this title for 2605.20104 (lab/fetch.py); nothing was read.
