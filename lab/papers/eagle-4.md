---
key: eagle-4
title: GitHub - eagle-hq/EAGLE-4: Official Inference Code of EAGLE-4
authors: EAGLE-4 Team (per the BibTeX block; no individual names shown)
year: 2026
id: none recorded (https://github.com/eagle-hq/EAGLE-4 ('Preprint hosted in the authors' repository'; 'No arXiv identifier at the time of…)
url: https://github.com/eagle-hq/EAGLE-4
identity: verified 2026-11-30
depth: abstract
checked: 2026-11-30
bears_on: rows, drafters, tooling
one_line: EAGLE-4 is a speculative decoding system whose eagle-harness package sets draft-tree size from measured costs for SGLang, vLLM and TokenSpeed.
---


## What it does

The repository is the official inference code for EAGLE-4, shipping eagle-harness, which decides how far to speculate from measured costs on SGLang, vLLM and TokenSpeed. The README states that output matches what the target model would generate on its own. The README reports speedups on four B300 GPUs for Qwen3.8-27B, measured at temperature 0 on the SPEED-Bench client.

## Setup

Not recorded.

## Numbers

- up to 3.4x: faster generation on Qwen3.8-27B (README opening text; the repo has no abstract) (abstract claim)
- 3.42x / 2.09x / 1.39x: SGLang speedup at 1 / 8 / 64 concurrent requests on 4x B300 (README table) (abstract claim)

## The repo's earlier statements, checked against the paper

- **partly wrong**: our description of the paper (The repository is the EAGLE-4 project, with eagle-harness as its package. Several record claims do not appear on the page: coverage of Nemotron-3.5 and Gemma-4-E2B, the absence of a Llama-3.1-8B drafter, the Oct 20 repo-PDF date, and the harness thresholds fitted to a GPU table. The page offers a PDF (EAGLE4_Paper.pdf) and no HTML full text. The license is source-available, not OSI open source, and the page says so.)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: EAGLE-4 (and eagle-harness); EAGLE-4 / eagle-harness
- As recorded (venue, year): 2026, repository-hosted preprint, 'Accessed Nov. 3, 2026' (author field 'EAGLE-4 Team'); not recorded
- Repo says: Review: tree sizers that consume a measured t(N) 'now also include EAGLE-4 (repo PDF, Oct 20; also sizes the verify count)'; 'EAGLE-4 covers Qwen3.8-27B, Nemotron-3.5, Gemma-4-E2B' (no Llama-3.1-8B drafter). Memory: harness thresholds 'were fitted to GPU tables'; 'Eagle 4 Source-Available License' restricts porting.
- Repo says: 'Pure-Python core'; 'A hand-written table IS accepted'; decision rules 'consume RATIOS and all thresholds (2.5, 0.9, 0.04, size-class verify thresholds) were fitted to GPU tables'; 'No Llama-3.1-8B drafter; training code not released (external TorchSpec bundle)'; license 'Eagle 4 Source-Available License' ... 'Cite; emit tables in their format for a comparison run; do not port code.'
- Numbers the repo attributes to it (unverified): memory note: harness validation windows (cost ratio in [5,100], t(8)/t(1) in [0.85,4.0]) and thresholds 2.5, 0.9, 0.04
- Numbers the repo attributes to it (unverified): Validity windows: 'target/draft cost ratio in [5,100] and t(8)/t(1) in [0.85,4.0]'.
- How the repo got this: Review: '(repo PDF, Oct 20 ...)'. Memory: '2026-11-03 source read of ... EAGLE-4 eagle-harness', 'Verified 2026-11-03 by two readers plus two refuters (47/47 claims confirmed)' (code read).
- How the repo got this: '2026-11-03 source read'; 'Verified 2026-11-03 by two readers plus two refuters (47/47 claims confirmed)'.

## Cited in

- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/MEMORY.md
- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/eagle-dflash-model-pairs-2026-11-28.md
- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/sequoia-eagle-harness-reuse-2026-11-03.md
- deliverables/dse_framing_20261027/formal_intro_latex/main.tex
- deliverables/dse_framing_20261027/formal_intro_latex/references.bib
- deliverables/dse_framing_20261027/formal_intro_review_2026-11-03.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-11-30: abstract page opened; title and identifier confirmed
