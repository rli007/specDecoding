---
key: approximate-sd
title: Approximate Speculative Decoding
authors: Yuannuo Feng, Zegang Peng, Yuxin Xie et al.
year: 2026
id: arXiv:2608.03447
url: https://arxiv.org/abs/2608.03447
identity: verified 2026-12-11
depth: read
checked: 2026-11-30
bears_on: acceptance
one_line: It proposes a training-free speculative-decoding verifier that accepts budgeted mismatches under a request-level regret budget.
---

## What it does

ASD is a training-free verifier change that runs after the ordinary teacher-forced target verification pass over a linear draft block, and it needs no new drafter or fine-tuning. Strict greedy verification stops at the first draft token that differs from the target argmax. ASD instead accepts a mismatch only if it passes three checks: a local regret gate r_i/q_i <= g, a per-block exception cap M, and a persistent request-level regret budget B that is tracked across rounds (Section "Budgeted Prefix Verification", Eqs. 7-14). After an accepted mismatch, the later draft tokens that are already target-greedy under the new prefix are committed without another target forward pass (Proposition 1, Section "Decoding Procedure and Cache Semantics"). The speed gain comes from committing more tokens per target pass, which is the rise in mean accepted length tau. With B = 0 the method reduces exactly to strict greedy verification. The verifier adds O(K) arithmetic and no forward pass (Section "Vectorized implementation").

## Setup

Targets: Qwen3-8B and Qwen3-14B, with matched drafters DSpark-8B-block7 and DSpark-14B-block7. Transfer tests: EAGLE3 with Llama-3.1-8B and Qwen2.5-7B, and Medusa with Llama-3.1-8B (Section "Models and runtime"). Decoding is greedy, with an unchanged target and prompt template. Hardware: one NVIDIA L20 GPU (46,068 MiB) for the main runs, running Linux 5.4, Python 3.12.13, PyTorch 2.8.0+cu128, Transformers 4.55.2 and vLLM 0.11.0. DeepSeek-V4-Flash (284B) with DSpark was run on eight H20 GPUs in an FP4-to-FP8 compatibility setting (Abstract; Figure 7 caption). The Introduction says 285B, a small inconsistency. Precision: no quantization format is stated for the Qwen and Llama runs. Baselines: target-only decoding, strict speculative decoding with matched settings, and for one ablation MARS-style and Fuzzy-style local verifier controls. Datasets: GSM8K, MATH-500, HumanEval, MBPP, MMLU, MT-Bench and Alpaca (Section "Tasks and evaluation protocol"). Hyperparameters were tuned on disjoint GSM8K slices.

## Numbers

- B=8, g=0.25, M=2: Frozen ASD configuration for the Qwen3-14B + DSpark-14B main results (request budget, regret gate, block cap) (Table 1 caption; Section Main Results)
- GSM8K: strict 5.58 -> ASD 6.30 (speedup vs target-only 1.00); ASD vs strict +10.08%: Speedup over target-only, Qwen3-14B + DSpark-14B, fixed-work TPS vs matched strict SD (Table 1)
- MATH-500: strict 6.88 -> ASD 7.32; ASD vs strict +11.73%: Speedup over target-only, Qwen3-14B + DSpark-14B, fixed-work TPS vs strict SD (Table 1)
- +7.78% mean over seven tasks (range 3.64%-11.73%): Fixed-work TPS gain of ASD over matched strict SD, Qwen3-14B + DSpark-14B, averaged over seven tasks (Section Main Results (also Abstract))
- tau 3.85 -> 4.20 averaged over tasks: Mean accepted tokens per round, strict vs ASD, Qwen3-14B + DSpark-14B (Section Main Results)
- +15.26% (strict 4.74 -> ASD 5.34 speedup; tau 3.36 -> 3.88): Fixed-work TPS gain over strict SD, Llama-3.1-8B + EAGLE3, GSM8K; the paper's largest cross-family gain (Table 2; Section Main Results)
- +6.72% (tau 2.03 -> 2.17; accuracy change -1.52 pp): Fixed-work TPS gain over strict SD, Llama-3.1-8B + Medusa, GSM8K; the largest accuracy drop in the paper (Table 2)
- Qwen3-8B + DSpark-8B: GSM8K +4.88%, MMLU +3.05%: Fixed-work TPS gain over strict SD, Qwen3-8B target (Table 2)
- Range 3.05%-15.26%, mean 7.52% over ten cells: Fixed-work TPS gain over strict SD across DSpark, EAGLE3 and Medusa cells (Section Main Results (Table 2 cells))
- HumanEval -0.61 pp; MT-Bench -0.64 pp: Natural-EOS accuracy change vs strict SD, Qwen3-14B + DSpark-14B (the two observed reductions) (Table 1 (Delta Acc.); Section Main Results)
- GSM8K +6.5%, MATH-500 +9.7% for ASD; MARS-style +5.3% / +6.0%, Fuzzy-style +5.1% / +7.3%: Budget-matched comparison of ASD against audited local verifier controls, same maximum-realized-regret criterion (Figure 6(c); Section Budget-matched verifier controls and latency)
- +0.083 ms per output token (Alpaca), +0.045 ms (GSM8K) verifier logic; target verification -1.479 ms and -1.509 ms: Synchronized latency profile of ASD vs strict verification, per output token (Figure 6(d); Section Budget-matched verifier controls and latency)
- GSM8K fixed-work gain by request budget B: 4 -> 4.96%, 8 -> 6.53%, 12 -> 6.98%, 16 -> 6.64%: One-at-a-time budget sweep, GSM8K, with the other controls fixed at the frozen values (Table 3; Figure 6(a))
- +10%-16% verifier-side acceptance (A/P) on GSM8K and MATH-500: Accepted draft tokens per proposal, DeepSeek-V4-Flash + DSpark, FP4-to-FP8 compatibility setting, vs strict verification (Abstract; Figure 7 (summary also cites 10.08%-11.48% on GSM8K-Confirm))

## Limits the paper states

- The paper says ASD is not output-preserving. Accepting a non-greedy token changes the decoding trajectory, and the method 'cannot be treated as a lossless optimization' (Introduction).
- The ledger bounds accumulated local regret but does not guarantee identical outputs, semantic preservation or task correctness. It is not a complete-sequence likelihood-ratio bound (Section Ledger update and recovery).
- Token mismatch is described as only an imperfect proxy for task quality. The regret quantity is an accounting measure, not a calibrated error probability (Introduction; Section Budgeted Prefix Verification).
- Natural-EOS accuracy audits show small reductions on some tasks, and GSM8K and MATH-500 show hash divergence above 95% even though accuracy did not fall. The paper calls the result 'not an output-preserving speedup' (Section Main Results).
- The gate and budget were chosen on disjoint GSM8K slices and then frozen. Figure 4 is described as a preliminary frontier, 'not a holdout result' (Section Verifier-side Opportunity).
- The paper says the proxy q_i = K - i + 1 is 'not an optimality claim' (Section Budgeted Prefix Verification).
- (summary) The DeepSeek-V4-Flash runs are compatibility-path runs that add Q/DQ operations on H20 hardware, which the paper says characterize task accuracy and verifier-side acceptance only. The summary also says results require task-level quality auditing. These come from the untrusted summary of the unread tail.

## Answers to our questions

- Q1: passes over target weights per round; does it reduce target work per accepted token? One standard teacher-forced target verification pass per round, the same as strict SD. ASD adds no target forward passes (Section Models and runtime; Proposition 1; Section Suffix reuse). It reduces target work per emitted token only indirectly, by committing more tokens per pass (tau 3.85 -> 4.20, Section Main Results). No layer skipping, sparsity, lower precision, or partial or periodic verification is described. (Section Models and runtime; Section Suffix reuse under the realized prefix; Section Main Results)
- Q2: how many candidate tokens does one verification pass check, and how are they chosen? One linear draft block of K tokens, proposed by the drafter. ASD does not choose candidates and does not use a tree. The paper says it is complementary to tree-based methods because it changes only the verifier's commitment decision. The draft horizon K is swept in Figure 6(b), but the values are not in the verbatim text, and the main-run K is not stated apart from the drafter names 'block7'. (Section Related Work (Speculative decoding and proposal mechanisms); Figure 6(b); Section Models and runtime)
- Q3: lossless or approximate; how is quality measured; how much is lost? Approximate. The method is described as a deliberate speed-behavior trade-off, not output identity. Quality is checked with a natural-EOS accuracy audit plus a hash-divergence audit. Reported accuracy changes are small: HumanEval -0.61 pp and MT-Bench -0.64 pp on Qwen3-14B, and -1.52 pp on Medusa with Llama-3.1-8B GSM8K. GSM8K and MATH-500 hash divergence is above 95%. (Introduction; Related Work (Exact and efficient verification); Section Main Results; Table 1; Table 2)
- Q4: drafter size, passes per round, extra parameters, drafting cost relative to target Drafter size is not stated; the names DSpark-8B-block7 and DSpark-14B-block7 are the only description. Drafting passes and drafting cost relative to target are not stated. ASD itself adds no parameters or training, and its verifier overhead is O(K) arithmetic with no forward pass. Measured verifier logic is 0.045-0.083 ms per output token, against target-verification savings of 1.479-1.509 ms per token. (Section Models and runtime; Section Vectorized implementation; Figure 6(d))
- Q5: target models, quantization formats, hardware; any Llama-3.1-8B or 4-bit result? Targets: Qwen3-8B, Qwen3-14B, Llama-3.1-8B (EAGLE3 and Medusa), Qwen2.5-7B, and DeepSeek-V4-Flash (284B, with DSpark). Hardware: one NVIDIA L20 for the main runs and eight H20 for DeepSeek-V4-Flash. Llama-3.1-8B results exist: +15.26% (EAGLE3, GSM8K) and +6.72% (Medusa, GSM8K). Quantization is not stated for the Qwen and Llama runs. The DeepSeek setting is 'FP4-to-FP8 compatibility'. No 4-bit Llama-3.1-8B or Qwen target result is reported. (Section Models and runtime; Table 2; Abstract; Figure 7 caption)
- Q6: headline gain over strongest baseline; which baseline? The headline is up to 15.26% fixed-workload TPS over matched strict speculative decoding (EAGLE3 with Llama-3.1-8B, GSM8K). The average is 7.78% over seven Qwen3-14B + DSpark-14B tasks. The baseline is strict verification (strict SD). The closest alternative verifier is the MARS-style or Fuzzy-style local control, which ASD beats in the budget-matched comparison: GSM8K +6.5% vs +5.3% and +5.1%. (Abstract; Table 2; Section Main Results; Figure 6(c))
- Q7: does the paper say how verification cost grows with tokens verified, or treat it as a flat cost? Not stated. The paper gives O(K) arithmetic for the ASD verifier and per-token latency at its operating point. It does not give a cost curve against the number of verified tokens. The draft-horizon sweep (Figure 6(b)) shows gain rising with K, with no numeric cost. Target verification is treated as one pass per round. (Section Vectorized implementation; Figure 6(b); Figure 6(d))

## The repo's earlier statements, checked against the paper

- **confirmed**: Approximate Speculative Decoding budgets the cost of accepting mismatches across a request. (Each request keeps a persistent state (B, s): B is the total regret budget and s is the regret already spent by accepted exceptions in earlier rounds (Section Budgeted Prefix Verification, Eq. 9, and Section Ledger update and recovery). The paper calls this a 'persistent request-level regret budget.' The budget is in summed logit regret, not in mismatch count. The per-block exception cap M is separate and applies within one block.)

## What it means for us

ASD is a verifier-only change: it reuses a single standard target pass and does not add target passes or a drafter. It increases accepted tokens per pass on linear draft blocks (tau 3.85 -> 4.20 averaged, Qwen3-14B), but it is not a tree method and the paper does not test multi-row trees or the cost of more rows per pass. The paper has no 4-bit or quantized Qwen/Llama target result, and its acceptance rule is approximate, so output changes (hash divergence above 95% on two tasks) would have to be audited before any use.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: Approximate Speculative Decoding
- As recorded (venue, year): not recorded
- Repo says: 'Approximate Speculative Decoding budgets the cost of accepting mismatches across a request.'
- How the repo got this: no per-paper statement (Nov 30 update header only)

## Cited in

- deliverables/dse_framing_20261027/related_work_index_2026-10-29.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2608.03447 (lab/fetch.py); nothing was read.
- 2026-11-30: full text read at https://arxiv.org/html/2608.03447v3; a second reader confirmed 14 of 14 numbers; sections seen: HTTP 200, text/html, 55,205 characters. Verbatim text was cut at character 39,956, mid-word in the "Large-model acceptance ablation" subsection. Headings seen verbatim, in order: Abstract; Introduction; Related Work; Approximate Speculative Decoding (Verifier-side Opportunity; Budgeted Prefix Verification; Decoding Procedure and Cache Semantics, with suffix reuse, ledger update and recovery, vectorized implementation); Experiments (Experimental Setup, with Models and runtime and Tasks and evaluation protocol; Main Results; Analysis and Discussion, with budget control, budget-matched verifier controls and latency, the regret gate, and the large-model acceptance ablation, cut partway). The Conclusion and References were not read verbatim. About 15,249 characters after the cut came only as a model-extracted summary, which is untrusted. That summary says the page is a fragment with no Abstract, Method or Experiments, which conflicts with the verbatim text I read, so I did not rely on that note. Items from the summary are marked (summary). Method and experiments were both read verbatim, so read is true.
- 2026-12-11: arXiv returned this title for 2608.03447 (lab/fetch.py); nothing was read.
