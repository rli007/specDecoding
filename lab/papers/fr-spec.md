---
key: fr-spec
title: FR-Spec: Accelerating Large-Vocabulary Language Models via Frequency-Ranked Speculative Sampling
authors: Weilin Zhao, Tengyu Pan, Xu Han et al.
year: 2025
id: arXiv:2502.14856
url: https://arxiv.org/abs/2502.14856
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: drafters
one_line: Speeds up speculative sampling for large-vocabulary LLMs by restricting draft candidates to a frequency-ranked token subset.
---

## What it does

FR-Spec constrains the draft search to a frequency-prioritized token subset, which compresses the vocabulary space the draft works over. The abstract says this cuts LM Head computation while keeping the final output distribution equivalent. It reports an average speedup over EAGLE-2 across multiple datasets.

## Setup

Not recorded.

## Numbers

- 75%: reduction in LM Head computation overhead (abstract) (abstract claim)
- 1.12x: average speedup over EAGLE-2 across multiple datasets (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: FR-Spec
- As recorded (venue, year): not recorded
- Repo says: README: 'frequent-token drafting vocabulary (FR-Spec style)'; 'A real corpus frequency table (FR-Spec) was not tried.' part6: 'Compresses the draft vocabulary using token-frequency ranking to reduce draft output-projection work while retaining target verification.'
- Repo says: 'Compresses the draft vocabulary using token-frequency ranking to reduce draft output-projection work while retaining target verification' (Part 6). Memory lists 'EAGLE-3 + FR-Spec 32k head' as a way to cut draft passes. tools/dflash_tree_policies.py has an 'FR-Spec-style drafting vocabulary' cap.
- Numbers the repo attributes to it (unverified): none from the paper
- Numbers the repo attributes to it (unverified): none from the paper. Repo's own result for an FR-Spec-style cap: '32k id-capped draft vocab loses 11-14% acceptance (dropped)' (memory dflash-tree-replay-data-2026-11-12.md).
- How the repo got this: part6_related_work.md: 'The linked primary pages were checked'. README: no statement.
- How the repo got this: File-level: 'The linked primary pages were checked' (Part 6). No full-read statement.

## Cited in

- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/sd-quant-hw-directions-2026-09-23.md
- deliverables/research_map_20261027/report_index.json (mirror)
- research/dflash_ddtree_opt_20261112/README.md
- research/outline_20261116/research_presentation_40min/research/dflash_ddtree_opt_20261112/README.md
- research/specmquant_20260929/research_notes.md
- research/specmquant_20260929/research_notes.md (outside assigned sources)
- research2/specmquant_20260929/briefing/briefing.html
- research2/specmquant_20260929/briefing/briefing.md
- research2/specmquant_20260929/briefing/part6_related_work.html
- research2/specmquant_20260929/briefing/part6_related_work.md
- tools/dflash_tree_policies.py

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2502.14856 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2502.14856 (lab/fetch.py); nothing was read.
