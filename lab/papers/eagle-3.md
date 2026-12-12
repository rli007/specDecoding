---
key: eagle-3
title: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test
authors: Yuhui Li, Fangyun Wei, Chao Zhang et al.
year: 2025
id: arXiv:2503.01840
url: https://arxiv.org/abs/2503.01840
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: drafters, rows
one_line: EAGLE-3 is a speculative decoding drafter that predicts tokens directly and fuses multi-layer target features to speed up LLM inference.
---

## What it does

EAGLE-3 abandons feature prediction in favor of direct token prediction and replaces top-layer features with multi-layer feature fusion via training-time test. The abstract says experiments cover chat and reasoning models on five tasks. It reports speedup gains over EAGLE-2 and a throughput gain in the SGLang framework.

## Setup

Not recorded.

## Numbers

- up to 6.5x: speedup ratio (abstract; hardware not specified) (abstract claim)
- about 1.4x: improvement over EAGLE-2 (abstract) (abstract claim)
- 1.38x: throughput improvement in SGLang at batch size 64 (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: EAGLE-3 [9]; EAGLE-3
- As recorded (venue, year): 'NeurIPS 2025' (index, readable draft, references.bib) vs 'arXiv:2503.01840, 2025' (Oct 28 draft, ISCA intro); 2025 (notebook)
- Repo says: 'Drafter reads the target's internal state. Up to 6.5x on GPUs.' 'The drafter we use to measure tokens per round.' Notebook: 'Multi-layer feature fusion and training-time simulation improve token drafting'. Method name is used throughout the repo (files not enumerated).
- Repo says: 'Multi-layer feature fusion and training-time simulation improve token drafting' (notebook). 'EAGLE-3 already combines multiple target feature streams with token prediction' (statement). Official defaults 'depth=5, top_k=10, total_token=60' (scripts/sglang_tree_harness.py). 'EAGLE `depth=d` drafts d+1 tokens' (memory vllm-harness-sweep).
- Numbers the repo attributes to it (unverified): 'Up to 6.5x on GPUs' (index; docs notebook 'reports up to 6.5x acceleration')
- Numbers the repo attributes to it (unverified): 'reports up to 6.5x acceleration' (notebook). Drafter size: '425M' (memory 10-08); '9 linears, 424,673,280 elems' (memory 10-14).
- How the repo got this: no statement
- How the repo got this: Paper: no statement. Code: official repo pinned and run on Modal; drafter replayed on CPU ('cnets.py @ cb7e084').

## Cited in

- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/eagle3-offline-tree-replay-2026-10-14.md
- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/sd-frontier-survey-2026-10-08.md
- deliverables/dse_framing_20261027/formal_intro_latex/main.tex
- deliverables/dse_framing_20261027/formal_intro_latex/references.bib
- deliverables/dse_framing_20261027/formal_intro_review_2026-11-03.md
- deliverables/dse_framing_20261027/isca_isscc_introduction_v2.md
- deliverables/dse_framing_20261027/paper_draft_intro_methods_2026-10-28.md
- deliverables/dse_framing_20261027/paper_intro_methods_readable_2026-10-29.md
- deliverables/dse_framing_20261027/related_work_index_2026-10-29.md
- deliverables/dse_framing_20261027/research_question_and_introduction.md
- deliverables/research_map_20261027/report_index.json (mirror)
- docs/eagle1_sphinx_results.md
- docs/eagle3_search_results_2026-09-07.md
- docs/sd_quant_hardware_research_notebook_2026-09-23.md
- docs/sd_quant_hardware_research_statement_2026-09-23.md
- method name appears in 74 .md/.py/.sh files of the assigned sources (not enumerated)
- scripts/run_eagle3_search_on_modal.py
- scripts/run_followups_on_modal.py
- scripts/sglang_tree_harness.py
- scripts/vllm_harness.py
- tools/report_eagle3_search.py
- tools/run_official_eagle_mtbench.py
- tools/sd_targets.py

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2503.01840 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2503.01840 (lab/fetch.py); nothing was read.
