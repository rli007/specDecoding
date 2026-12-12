---
key: layerskip
title: LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding
authors: Mostafa Elhoushi, Akshat Shrivastava, Diana Liskovich et al.
year: 2024
id: arXiv:2404.16710
url: https://arxiv.org/abs/2404.16710
identity: verified 2026-12-11
depth: read
checked: 2026-11-30
bears_on: verification, drafters
one_line: It trains LLMs with layer dropout and early-exit loss so that early layers can be used for self-speculative decoding.
---

## What it does

LayerSkip trains one model with layer dropout (drop rates rise with depth, from 0 at layer 0 to 1.0 at the last layer, scaled by a maximum rate p_max) plus an early-exit loss that trains a single shared LM head to read every layer's output (Section 4.1, Eq. 1-6; no extra heads). At inference, self-drafting runs only the first E layers auto-regressively to propose d tokens (Section 4.3.1). Self-verification then runs the remaining L-E layers once over the drafted tokens and keeps the matching prefix plus the next verified token (Section 4.3.2). Cache reuse keeps one KV cache for the first E layers and saves the exit-layer query so verification continues from layer E without recomputing those layers (Section 4.3.3). The speedup comes from cheaper draft tokens (E of L layers) and one parallel verification pass, but the paper reports measured tokens/s and speedups only, with no cost model.

## Setup

Target and draft are the same model. The draft is the first E layers of a LayerSkip-trained model, and the target is all L layers. Models: Llama2 7B and 13B (continual pretraining, Table 3); a custom 1.5B Llama-like model and Llama2 7B pretrained from scratch on 26B tokens (Table 4); Llama1 7B finetuned on code (Table 5); a 1.5B model finetuned on TOPv2 (Table 6). Llama3 8B and Llama3.2 1B appear only in the early-exit evaluation (Table 2), not in self-speculative results. Precision and quantization: not stated; all experiments used greedy decoding with at most 512 new tokens (Section 6.2). Hardware: NVIDIA H100 (Tables 3, 4, TOPv2), NVIDIA A100 (Table 5), CPU (Table 7 KV-reuse ablation). Serving stack: HuggingFace ("Our implementation leverages HuggingFace", Section 6.2). Baselines: autoregressive decoding of the non-LayerSkip model, and Draft and Verify (Zhang et al., 2023) on CNN/DM and XSUM only. Datasets: CNN/DM (one-shot), XSUM (zero-shot), HumanEval, TOPv2, plus Wikipedia, Books, The Stack, and common-sense, reading, MMLU, QA, math and code benchmarks (Tables 1-2).

## Numbers

- 1.86x: Self-speculative speedup vs autoregressive, Llama2 7B continually pretrained with LayerSkip, CNN/DM one-shot; E=8, d=12; ROUGE-2 0.078 vs 0.079 autoregressive; token acceptance 68.9% (Table 3)
- 1.81x vs 1.56x: Llama2 13B, CNN/DM one-shot: self-speculative (E=15, d=12, token acceptance 74.5%) vs Draft and Verify (1.56x in the table; the Section 6.2 text says 1.5x) (Table 3; Section 6.2 (Continual Pretraining))
- 1.34x vs 1.48x: Llama2 13B, XSUM zero-shot: self-speculative (E=15, d=4) vs Draft and Verify; LayerSkip is slower here (Table 3)
- 1.83x: Llama2 7B continually pretrained, HumanEval; E=8, d=6; ROUGE-2 0.042 vs 0.041 autoregressive (ROUGE-2 is the metric, not pass rate) (Table 3)
- 2.16x: Llama2 7B pretrained from scratch on 26B tokens, CNN/DM; E=8; token acceptance 77.8%; no Draft and Verify comparison; the Conclusion instead says up to 1.86x (Table 4; Section 6.2 (Pretraining from Scratch); Section 9)
- 1.82x: Llama1 7B finetuned on code, HumanEval; E=6; ROUGE-2 0.0513 equal to autoregressive; token acceptance 45%. Section 6.2 says 12 speculations, but the table has no d column (Table 5; Section 6.2 (Finetuning on Code Data))
- 2.0x; 76.0% acceptance; EM 82.9% vs 85.9%: Llama 1.5B finetuned on TOPv2, self-speculative at E=6 vs autoregressive; the EM drop is 3 points. At E=12 the speedup is 1.64x with 97.6% acceptance (the text says 97.2%) (Table 6; Section 6.2 (Finetuning on Task-Specific Dataset))
- 10 ms vs 36 ms per token: Early-exit-only (draft-only) time per token at E=6 vs autoregressive, Llama 1.5B TOPv2 model (24 layers) (Table 6)
- 232.4 vs 62.7 tokens/s: Early-exit-only (draft-only) throughput at E=8 vs autoregressive, Llama2 7B CNN/DM (Table 3 (Early Exit rows))
- 165 vs 185 ms/token; 104 vs 110 ms/token: KV and exit-query reuse on CPU, with reuse vs without: CNN/DM E=12 (165 vs 185) and TOPv2 E=12 (104 vs 110). The text says reuse saves 9-20 ms per token, but the TOPv2 E=12 gap is 6 ms (Table 7; Section 7 (KV Cache in Self-Speculation))
- 0.0554 (baseline) vs 4.07 (LayerSkip); last layer 25.1 vs 23.2: NaturalQuestions, Llama2 7B continually pretrained, middle-layer exit (Layer 16). The text says the baseline drops to 0%, but the table prints 0.0554 (Table 1; Section 6.1)
- MMLU 66.5 vs 60.5; HumanEval 37.8 vs 28.7: Llama3 8B last-layer accuracy, baseline vs LayerSkip continual pretraining; the paper calls this a larger last-layer drop (Table 2; Section 6.1)

## Limits the paper states

- The paper says self-speculative decoding 'requires finetuning a model or pretraining it with our recipe', unlike Draft and Verify, which does not change weights (Section 8).
- Hyperparameters p_max, e_scale and R need tuning to avoid a last-layer accuracy drop (Section 8).
- Pretraining from scratch with layer dropout needs a higher learning rate, which the paper calls tricky to tune (Section 8).
- Llama3 8B and Llama3.2 1B show a larger last-layer accuracy drop under continual pretraining, which the paper ties to higher perplexity of early layers (Section 6.1, Table 2).
- TOPv2 final-layer accuracy regresses by 3% with LayerSkip (Section 6.1).
- Classification tasks were dropped for the from-scratch models because results were near random (Section 6.1).
- All experiments used greedy decoding with at most 512 new tokens (Section 6.2). Sampling is not evaluated.
- Future work: raise early-exit accuracy for better speedups, and choose an exit layer per token as in Schuster et al. to raise acceptance (Section 9).
- The paper does not claim lossless output for self-speculative decoding.

## Answers to our questions

- 1. Passes over target weights per round; does it reduce target work per accepted token? Each round runs d sequential draft steps through the first E layers, then one verification pass over the remaining L-E layers (Section 4.3.1, 4.3.2). Verification 'only requires computing the remaining layers'. The paper does not quantify weight passes or target work per accepted token. There is no skipping of target layers in verification, no sparsity, and no lower precision. Reduction comes from measured tokens/s and speedups (Table 3, 4, 5, 6). (Sections 4.3.1, 4.3.2; Tables 3-6)
- 2. Candidates verified per pass; how chosen? One linear chain of d drafted tokens (the 'number of speculations'), not a tree. d is a fixed setting per experiment: 12, 12, 4, 6 in Table 3; 8 in Table 6 latency runs; the Section 6.2 text says 12 for Table 5, which the table does not show. No tree or dynamic choice is described in the text read. (Section 4.3.1; Table 3 (d column); Section 6.2)
- 3. Lossless or approximate; how is quality measured? Not claimed lossless. The paper says it 'has no drop in accuracy' only for standard speculative decoding (Section 1). Quality is EM and ROUGE-2, with no exact-match check against autoregressive output. ROUGE-2 is nearly equal (Table 3: 0.078 vs 0.079 and 0.098 vs 0.098; Table 5: 0.0513 vs 0.0513). On TOPv2, EM is 82.9% vs 85.9% autoregressive (Table 6), so the output differs. (Section 1; Section 6.2; Tables 3, 5, 6)
- 4. Drafter: size, passes, extra parameters, drafting cost vs target? No separate drafter. The draft is the first E layers of the same model (E=8 of 32 for Llama2 7B; E=15 of 40 for Llama2 13B; E=6 for Llama1 7B and the 24-layer TOPv2 model). The LM head is shared, and no extra heads or parameters are added. A draft pass costs E/L of a full pass in layers. Measured draft-only throughput is 232.4 vs 62.7 tokens/s (Table 3) and 10 vs 36 ms per token (Table 6). No ratio is given. (Sections 2.1, 4.1.2, 4.3.1; Tables 3, 6)
- 5. Target models, quantization, hardware; any Llama-3.1-8B or 4-bit result? Self-speculative results: Llama2 7B and 13B, Llama1 7B, and custom 1.5B and 7B Llama-like models trained with the recipe. Hardware: H100 and A100 GPUs, with CPU for the KV-reuse ablation (Table 7). No quantization is stated. No Llama-3.1-8B result appears. Llama3 8B and Llama3.2 1B appear only in early-exit accuracy under continual pretraining (Table 2), with no self-speculative speedup reported. (Section 5; Section 6.2; Tables 2, 3, 7)
- 6. Headline gain over strongest baseline; which baseline? The strongest baseline is Draft and Verify. The like-for-like CNN/DM comparison on Llama2 13B is 1.81x vs 1.56x (table; text says 1.5x). On XSUM, LayerSkip is slower, 1.34x vs 1.48x. The headline 2.16x (Table 4) is vs autoregressive, with no Draft and Verify comparison. The Conclusion cites 1.86x. (Table 3; Table 4; Section 6.2; Section 9)
- 7. Does the paper model verification cost vs number of tokens verified at once, or treat it as flat? Not stated. Verification is described as a single forward pass over the remaining layers, with no per-token cost curve. Time per token is measured for several E values (Table 6: E=6, 12, 18), but the number of tokens verified is not varied as a cost variable. (Section 4.3.2; Table 6)
- Checkpoint: does early-exit predictiveness come from training? (OUR EARLIER STATEMENT) Yes. Layer dropout and the early-exit loss are applied during training, and the paper says they improve early-exit accuracy without auxiliary modules. (Abstract; Section 4.1; Section 9)
- Checkpoint: does activation reuse need costing or a suitable checkpoint? (OUR EARLIER STATEMENT) A suitable checkpoint is needed: the model must be finetuned or pretrained with the recipe (Section 8). The paper gives no analytic costing of activation reuse. It measures KV and exit-query reuse on CPU only (Table 7). (Section 8; Section 7 and Table 7)

## The repo's earlier statements, checked against the paper

- **confirmed**: README: 'LayerSkip also changes model training to make earlier exits predictive.' (The paper says training with layer dropout and an early-exit loss improves early-exit accuracy: 'combining layer dropout, early exit loss with curriculum, improves accuracy of early exit during inference' (Section 9; Abstract). It says 'accuracy', not 'predictive'.)
- **confirmed**: batch1 note: 'reuses early-layer computation and uses training for early exits. It needs a suitable checkpoint and costed activation reuse.' (Early-layer reuse via a single KV cache and exit-query cache (Section 4.3.3) and training for early exits (Section 4). A suitable checkpoint is required: the model must be finetuned or pretrained with the recipe (Section 8). The 'costed' part is not in the paper: reuse is measured on CPU only (Table 7), with no analytic cost model.)

## What it means for us

LayerSkip's draft is the target's own first E layers, so each draft token costs E/L of a full target pass, and the paper's measured draft-only throughput is about 232 vs 63 tokens/s at E=8 for Llama2 7B (Table 3). Verification is one pass over the remaining L-E layers and checks a single chain of d tokens (d=4 to 12 in the tables), not a tree, so it does not test the 64-row tree regime. The output is approximate, measured by ROUGE-2 and exact match, with a 3-point EM drop on TOPv2 (Table 6). It requires weights trained with the LayerSkip recipe, and there is no quantized or Llama-3.1-8B self-speculative result.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: LayerSkip
- As recorded (venue, year): not recorded
- Repo says: README: 'LayerSkip also changes model training to make earlier exits predictive.' batch1 note: 'reuses early-layer computation and uses training for early exits. It needs a suitable checkpoint and costed activation reuse.'
- Repo says: 'reuses early-layer computation and uses training for early exits. It needs a suitable checkpoint and costed activation reuse.'
- How the repo got this: no statement

## Cited in

- deliverables/research_map_20261027/report_index.json (mirror)
- research/layer_contribution_20261130/README.md
- research2/specmquant_20260929/briefing/batch1_efficiency_analysis.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2404.16710 (lab/fetch.py); nothing was read.
- 2026-11-30: full text read at https://arxiv.org/html/2404.16710v4 (read in two WebFetch calls, the second with offset 39956); a second reader confirmed 12 of 12 numbers; sections seen: Verbatim text covered the Abstract, 1 Introduction, 2 Motivation (2.1, 2.2), 3 Related Work, 4 Proposed Solution (4.1 with 4.1.1 and 4.1.2; 4.2; 4.3 with 4.3.1, 4.3.2, 4.3.3), 5 Experiments, 6 Results (6.1 and 6.2, with Tables 1 to 6), 7 Ablation Studies (Table 7), 8 Limitations, 9 Conclusion, Acknowledgements, and the start of References. The verbatim text stops at character 79,912 of 102,896, partway through the reference list (Schuster et al.). Appendix A.1.1 (Table 10, model architectures) and A.4 (self-speculation pseudo code) were only seen in a model-written summary, not verbatim. Appendix A.1.2, A.2 and A.3 were not seen. The method and all main experiments were read verbatim. The second fetch's summary wrongly said Sections 1 to 5 were missing; they were present in the first fetch.
- 2026-12-11: arXiv returned this title for 2404.16710 (lab/fetch.py); nothing was read.
