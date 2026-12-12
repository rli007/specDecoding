---
key: length-inflation-study
title: Acceptance Is Not Speed: Length Inflation in Training-Free Lossy Speculative Decoding
authors: Chiatzen Wang, Bill Xu, Haochen Gu et al.
year: 2026
id: arXiv:2610.23818
url: https://arxiv.org/abs/2610.23818
identity: verified 2026-12-11
depth: read
checked: 2026-11-30
bears_on: acceptance
one_line: It shows that relaxed speculative-decoding verification inflates completion length, so tokens accepted per round alone misstate real decoding speed.
---

## What it does

Corrected by the second reader: The description overstates the rule structure. Section 2.2 (verbatim) says a relaxed method replaces the target distribution "at up to three points" (acceptance, residual, bonus), not at all three for every rule. Footnote 3 (verbatim) says that on the second sampler path, CACTUS and spec_casc_tok modify only the acceptance test. Suggested wording: each rule replaces the target distribution at up to three points (acceptance test, residual sampling, bonus position) with a relaxed distribution controlled by a rule-specific alpha. The rest of the summary checks out: five rules, Eq. 5 and the gain-versus-inflation condition in Section 2.2, lossless baseline on the same cases, and the low-probability-token mechanism (abstract and introduction, verbatim). Section 3.7 itself was not read verbatim. (The first reader had written: The paper is an empirical study, not a new method. It measures five training-free lossy (relaxed) verification rules for speculative decoding: CACTUS, mentored decoding, reducible fuzzy speculative decoding, and two speculative cascade rules. Each rule replaces the target distribution at the acceptance test, residual sampling, and bonus position with a relaxed distribution controlled by a rule-specific parameter alpha (Section 2.2, verbatim). Because the relaxed rule admits more drafter tokens, a round commits more tokens, which cuts verifier rounds. The paper's point is that completions get longer under relaxation, so the saving in rounds shrinks or disappears. Its model (Eq. 5, Section 2.2) says a relaxed rule saves decoding time only if its acceptance gain exceeds its length inflation. Strict (lossless) speculative decoding is the baseline and uses the same pair and cases. The summary reports that relaxed rules admit low-probability target tokens, which lengthens reasoning traces (Section 3.7, summary only).)

## Setup

Targets (verbatim, Section 1 and 3.1): GPT-OSS-20B, Qwen3-8B, Llama-3.1-8B-Instruct, and DeepSeek-R1-Distill-Llama-8B, in 12 target-drafter pairs. Drafters: EAGLE-3 heads (including a GPT-OSS-20B head from nebius and a Qwen3-8B head from RedHatAI), EAGLE-1 (Llama), P-EAGLE and DSpark (Qwen3-8B), and standalone Qwen3-0.6B, Qwen3-1.7B and Llama-3.2-1B-Instruct. Precision or quantization: not stated in the verbatim text, and I did not see any quantized-target result. Hardware (verbatim, Section 3.1): a single NVIDIA H100. The summary also names H100 PCIe and SXM servers (Appendix C), which I did not read verbatim. Serving stack (verbatim): vLLM 0.26.0, with rules implemented as patches to its rejection sampler. Decoding (verbatim): draft length N_draft = 6, sampled drafts, temperature 1.0, top-p 1.0, seed 0, with bundled sampler defaults overridden. Baselines: lossless (strict) speculative decoding on the same pair and cases. Datasets (verbatim): GSM8K, AIME24, HumanEval, LiveCodeBench, MT-Bench (LLM-judged), and LongBench-v2, in 360 cells (5 rules x 12 pairs x 6 datasets). SPEED-Bench is in Appendix E (summary only).

## Numbers

- 1.34x as many tokens per round, 1.54x longer completions: Abstract: relaxed verification at each rule's most relaxed evaluated setting, averaged over the study, versus lossless verification on identical prompts (the 1.54x matches the mean length ratio in Section 3.3) (Abstract; Section 3.3 (mean lambda 1.54 over 360 cells))
- median lambda 1.08, mean 1.54; 248 of 360 cells lengthen: Completion length ratio lambda, relaxed vs lossless, over all 360 cells; 172 cells have a 95% interval above 1 and 67 below 1 (Section 3.3 (verbatim))
- median lambda 1.07 at gentlest setting vs 1.22 at loosest: Completion length ratio on the seven pairs run with the matched protocol; more rounds than lossless in 97 cells at gentlest vs 94 at loosest (Section 3.3 (verbatim, first paragraph after Table 1 region; the paragraph begins 'The inflation persists'))
- median R/R* 0.93, mean 1.10; 114 cells need more rounds than lossless (67 significantly): Verifier rounds for relaxed vs lossless, 360 cells (Section 3.4 (verbatim))
- Spearman rho 0.78 with lambda; -0.12 with acceptance gain: Round ratio correlates with length inflation, not with acceptance gain (Section 3.4 (verbatim))
- Qwen3-8B + EAGLE-3 (RedHatAI), HumanEval: mentored 1.08 (.85), cactus 1.14 (.75), casc-opt 1.72 (.49), r-fuzzy 1.65 (.16), casc-tok 1.08 (.85): Length ratio lambda with accuracy in parentheses, at each rule's most relaxed setting; no lossless accuracy shown in this table excerpt (Table 1, Section 3.3 (verbatim))
- GPT-OSS-20B + EAGLE-3 (nebius), AIME24: cactus 1.78 (.60), casc-opt 2.48 (.37), r-fuzzy 2.13 (.50): Length ratio lambda with accuracy in parentheses, most relaxed setting (Table 1, Section 3.3 (verbatim))
- GPT-OSS-20B + EAGLE-3 (nebius), GSM8K: cactus 1.61 (.91), r-fuzzy 1.70 (.87), casc-tok 0.96 (.97): Length ratio lambda with accuracy in parentheses; the casc-tok rule is the only one under 1 here (Table 1, Section 3.3 (verbatim))
- Qwen3-8B + EAGLE-3 (RedHatAI), GSM8K: mentored 1.03 (.77), casc-tok 0.99 (.79); the interval includes 1 for the marked cells: Length ratio lambda with accuracy in parentheses on the Qwen3-8B pair, primary setting (temperature 1.0) (Table 1, Section 3.3 (verbatim))
- Setup: 6 draft tokens per round, within 10% of the fastest lossless draft length; 360 cells: Experimental design, Qwen3-8B and GPT-OSS-20B primary pairs run on one H100 with vLLM 0.26.0 (Section 3.1 (verbatim))

## Not confirmed

A second reading could not find these on the page. Do not quote them.

- 198 of 300 graded cells lose accuracy (two or more points below lossless); per-rule mean losses 0.19 CACTUS, 0.14 casc-opt, 0.21 r-fuzzy, 0.03 mentored, 0.005 casc-tok: Accuracy cost of relaxation on graded datasets (Section 3.5 (summary only, not read verbatim))
- Llama-3.1-8B-Instruct + EAGLE-3, cactus: lambda 4.10 on AIME24 with accuracy 0.00; lambda 13.23 on HumanEval: Largest length inflation reported in the summary for Llama-3.1-8B-Instruct, cactus rule (Table D1 and Section 3.6 (summary only, not read verbatim))
- Closing the reasoning trace at the budget raises correct answers from 126 to 439 over 1,132 runs: Forced-answer experiment on reasoning traces, relaxed runs (Section 4, Table 4 (summary only, not read verbatim))

## Limits the paper states

- Stated in the verbatim text (Section 3.2): matching on mean accepted length is approximate, since the five methods never share a reachable mean accepted length. Section 3.2 also says the four standalone-drafter pairs and the P-EAGLE pair run each rule only at its loosest alpha.
- Stated in the verbatim text (Section 2.2 and 3.2): alpha has a different meaning in each method, so values cannot be compared across methods.
- Stated in the verbatim text (Section 3.1, Metrics): each case is run once per arm, and a run that ends at its generation budget is counted as cut off.
- Stated in the summary of the Limitations section, which I did not read verbatim: matching is best-effort; budget censoring means relaxed runs hit the budget more often, so length inflation may be understated; single run per case except primary-pair seeds, with wide intervals on AIME24 (30 cases) and MT-Bench (80); timing is noisy and server-dependent; one serving stack and one sampler for the main results; rules are the authors' reimplementations, not the original code; some rules were not swept; and the mechanism is not fully explained.
- Summary only: lossless sampling at higher temperature also inflates length, so the effect is not specific to relaxation.
- The paper proposes no new method and reports no quantized (4-bit) target results in the text I read. Its evidence covers only the five training-free rules named above.

## Answers to our questions

- 1. Passes over the target weights per round; is target work per accepted token reduced? One target verification pass per round. The target scores the whole draft block plus the position after it in a single forward pass (Section 2.1). The cost model assumes one verification pass costs about one autoregressive target step under memory-bound conditions (Section 2.1). Target work per accepted token is not reduced. Relaxation changes only the acceptance and residual distributions (Section 2.2). The text I read describes no skipped layers, sparsity, lower precision, or partial or periodic verification. Quantization is not stated. (Sections 2.1, 2.2 (verbatim))
- 2. How many candidate tokens (tree nodes or rows) does one verification pass check, and how are they chosen? A linear draft block of N_draft = 6 tokens, sampled from the drafter, plus one bonus position. Trees are not mentioned in the verbatim text. The summary also reports no tree. (Sections 2.1 and 3.1 (verbatim))
- 3. Is the output identical to the target's own output (lossless), or approximate? If approximate, how is quality measured and how much is lost? Strict speculative decoding is lossless and preserves the target distribution (Sections 1 and 2.1). The five relaxed rules are approximate. Quality is pass rate on GSM8K, AIME24, HumanEval, LiveCodeBench, and LongBench-v2, and MT-Bench judge score. A cell loses accuracy when it is two or more points below its lossless reference (Section 3.1, verbatim). The size of the loss is reported only in the summary of Section 3.5: 198 of 300 graded cells lose accuracy, and mean losses per rule range from 0.005 (casc-tok) to 0.21 (r-fuzzy). (Sections 1, 2.1, 3.1 (verbatim); Section 3.5 (summary only))
- 4. What is the drafter (size, passes per round, extra parameters), and how much does drafting cost relative to the target? Dedicated drafters are EAGLE-3, EAGLE-1, P-EAGLE, and DSpark heads. The EAGLE-3 head of Llama-3.1-8B-Instruct is a single transformer layer that drafts from low, middle, and high target features (footnote 1, verbatim). Standalone drafters are Qwen3-0.6B, Qwen3-1.7B, and Llama-3.2-1B-Instruct. Each round costs N_draft drafter steps plus one verification pass (Section 2.2, verbatim). Drafter cost relative to the target is given as a symbol c_rel = C_drafter / C_AR (Section 2.1), not as a measured value in the text I read. Drafter parameter counts are not stated in the verbatim text. (Sections 1 (footnote 1), 2.1, 2.2, 3.1 (verbatim))
- 5. Which target models, quantization formats and hardware were measured? Any result on Llama-3.1-8B or a 4-bit target? Targets: GPT-OSS-20B, Qwen3-8B, Llama-3.1-8B-Instruct, and DeepSeek-R1-Distill-Llama-8B (Section 1, Section 3.1). Hardware: a single NVIDIA H100 (Section 3.1, verbatim). Quantization formats: not stated in the text I read. Llama-3.1-8B-Instruct is measured, with EAGLE-3, EAGLE-1, and Llama-3.2-1B-Instruct drafters (Section 3.1; Table D1 values are in the summary only). No 4-bit target result appears in the text I read. (Sections 1, 3.1 (verbatim); Appendix D (summary only))
- 6. What is the headline gain over its strongest baseline, and which baseline is that? The paper proposes no method, so there is no headline speedup over a best baseline. Its headline is that relaxed rules accept 1.34x as many tokens per round but produce 1.54x longer completions at each rule's most relaxed setting (Abstract). The baseline throughout is lossless speculative decoding on the same pair and cases. The summary says the only rule that keeps accuracy, spec_casc_tok, saves about 14 percent of rounds on average (Section 3.6, summary only). (Abstract (verbatim); Section 3.6 (summary only))
- 7. Does verification cost grow with the number of tokens verified at once, or is verification one flat cost? The cost model treats verification as one flat cost per round, C_verify, which is set roughly equal to one target decoding step under memory-bound conditions (Section 2.1, verbatim). The paper compares rounds and length, not wall-clock per-token verification cost, in the text I read verbatim. The summary says that in Section 3.4 the paper finds per-round time rises with committed tokens on one server (about 2.5 to 3.2 ms per token) and is nearly flat on another (at most 0.08 ms per token). I did not read that passage verbatim. (Sections 2.1, 2.2 (verbatim); Section 3.4 (summary only))

## The repo's earlier statements, checked against the paper

- **confirmed**: A 12-model-pair study found that the most relaxed tested settings averaged 1.34x as many accepted tokens per round and 1.54x longer completions. (The Abstract states that at each rule's most relaxed evaluated setting, relaxed verification on average accepts 1.34x as many tokens per round and produces 1.54x longer completions. Section 3.3 gives the mean completion-length ratio of 1.54 over 360 cells. Two wording points: the paper studies twelve target-drafter pairs, not twelve models, and the averages are over the most relaxed setting only, not all settings. The verbatim text does not show the derivation of the 1.34 figure; the summary says it is a ratio involving the bonus token (ell-bar + 1), consistent with Eq. 5 in Section 2.2.)
- **corrected by the second reader**: the first reader's summary of the method (The description overstates the rule structure. Section 2.2 (verbatim) says a relaxed method replaces the target distribution "at up to three points" (acceptance, residual, bonus), not at all three for every rule. Footnote 3 (verbatim) says that on the second sampler path, CACTUS and spec_casc_tok modify only the acceptance test. Suggested wording: each rule replaces the target distribution at up to three points (acceptance test, residual sampling, bonus position) with a relaxed distribution controlled by a rule-specific alpha. The rest of the summary checks out: five rules, Eq. 5 and the gain-versus-inflation condition in Section 2.2, lossless baseline on the same cases, and the low-probability-token mechanism (abstract and introduction, verbatim). Section 3.7 itself was not read verbatim.)

## What it means for us

The paper's central result is that a relaxed acceptance rule's gain in accepted tokens per round can be offset by longer completions, so rounds and completion length must be reported alongside accepted length. Its model saves decoding time only if the acceptance gain exceeds the length inflation (Eq. 5, Section 2.2). Its verification is one linear block of six draft tokens with flat per-round cost in the formulas, not a tree, and it reports no quantized-target or 4-bit results in the text I read, so it does not address your tree-row cost or 4-bit verification directly. The 2.5 to 3.2 ms-per-token round-cost observation is from the summary only and would need checking against the full Section 3.4 before use.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: Length-inflation study
- As recorded (venue, year): not recorded
- Repo says: 'A 12-model-pair study found that the most relaxed tested settings averaged 1.34x as many accepted tokens per round and 1.54x longer completions.' Consequence: record time to a completed answer, completion length and task success.
- Numbers the repo attributes to it (unverified): 12 model pairs; 1.34x accepted tokens per round; 1.54x longer completions (Nov 30 table)
- How the repo got this: no per-paper statement (Nov 30 update header only)

## Cited in

- deliverables/dse_framing_20261027/related_work_index_2026-10-29.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2610.23818 (lab/fetch.py); nothing was read.
- 2026-11-30: full text read at https://arxiv.org/html/2610.23818v1; a second reader confirmed 10 of 13 numbers; sections seen: The fetch returned HTTP 200 with 151,808 characters. The first 39,956 characters are verbatim page text. The rest (39,956 to 139,956) is a model-extracted summary, and the final 11,852 characters were not read at all. Verbatim headings, in order: Abstract; 1 Introduction; 2 Relaxed Speculative Decoding (2.1 Strict speculative decoding, 2.2 Relaxed speculative decoding, 2.3 Training-free methods); 3 Experimental Evaluation (3.1 Setup, 3.2 Matching on mean accepted length, 3.3 Completion length, 3.4 Verifier rounds and time). The verbatim text is cut off mid-sentence in 3.4 at character 39,956. The page's table of contents, which is verbatim, also lists 3.5 Accuracy retention, 3.6 Analysis, 3.7 Why completions get longer, 4 What the Extra Length Buys, 5 Conclusion, Limitations, References, and Appendices A to F. Headings after 3.4 and their contents come only from the summary. The summary says the page starts mid-3.4 and that Section 2 is only partly visible; both statements are wrong, since the verbatim text includes all of Section 2. Appendix F is listed in the table of contents, but the summary says it is not included. I found no instructions addressed to an AI reader in the text.
- 2026-12-11: arXiv returned this title for 2610.23818 (lab/fetch.py); nothing was read.
