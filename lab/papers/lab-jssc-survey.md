---
key: lab-jssc-survey
title: Benchmarking Edge LLM Inference Accelerators: Methodology and Survey
id: none recorded (no arXiv id or DOI recorded; local PDF '~/Downloads/Benchmarking_LLM_Accelerators (1).pdf' (review, memory note); unpub…)
identity: unverified
depth: listed
checked: 2026-11-30
bears_on: hardware, quantization, background
one_line: Unverified; the repo says: Index: 'Survey of 84 transformer/LLM chips (35 support LLMs), plus one-knob studies on a Voyager design.' 'Our lab's. 4-bit decode hits a vector-unit limit there. One-token decode only.' Re…
---

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: Yu et al. [1] (lab JSSC survey); Lab JSSC survey (unpublished)
- As recorded (venue, year): 'IEEE Journal of Solid-State Circuits, manuscript, 2026' (index, readable draft); '@unpublished ... unpublished manuscript, 2026' (review; entry commented out in references.bib); 2026, unpublished JSSC manuscript; authors 'Yu, Conti, Whatmough, Park, Rao, Raina'
- Repo says: Index: 'Survey of 84 transformer/LLM chips (35 support LLMs), plus one-knob studies on a Voyager design.' 'Our lab's. 4-bit decode hits a vector-unit limit there. One-token decode only.' Review: its reference chip is not Sphinx (MXINT8, 64-lane BF16 vector unit); 'It is unpublished; citing it is the mentor's call.'
- Repo says: Reference accelerator 'is NOT Sphinx (MXINT8 matrix unit 64x64, 64-lane BF16 vector unit, 512 KB L1 + 2 MB L2, 64 GB/s ...)'; N=1 decode bound by the vector unit at 4-bit; 'SD appears only as a reporting rule (p.4)'; 'cite it only with the mentor's consent'.
- Numbers the repo attributes to it (unverified): 84 chips / 35 LLM chips (index); W8A8 to W4A8 cuts DRAM traffic 1.94x but latency only 1.06x; 64 to 256 GB/s buys 6.4% (review, memory note); W16A16->W8A8 decode 1.90x, traffic 2.00x (memory note)
- Numbers the repo attributes to it (unverified): 'W16A16->W8A8 decode 1.90x (traffic 2.00x); W8A8->W4A8 traffic 1.94x but latency 1.06x'; '64->256 GB/s cuts decode only 6.4%' (memory).
- How the repo got this: Review: 'one full read of the lab survey (~/Downloads/Benchmarking_LLM_Accelerators (1).pdf, 28 pp.)'. Memory note: 'text extract was made with a scratchpad venv + pypdf'.
- How the repo got this: '28 pages; text extract was made with a scratchpad venv + pypdf'; sections and pages cited (Sec. IV.E p.9, IV.F p.10, V.B p.11).

## Cited in

- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/MEMORY.md
- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/lab-jssc-survey-2026.md
- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/paper-foundation-plan-2026-10-28.md
- deliverables/dse_framing_20261027/formal_intro_latex/references.bib
- deliverables/dse_framing_20261027/formal_intro_review_2026-11-03.md
- deliverables/dse_framing_20261027/paper_intro_methods_readable_2026-10-29.md
- deliverables/dse_framing_20261027/related_work_index_2026-10-29.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
