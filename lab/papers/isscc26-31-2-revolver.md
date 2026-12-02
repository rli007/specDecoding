---
key: isscc26-31-2-revolver
title: not recorded
id: none recorded (no id; local 'ISSCC 2026 Session 31D.pdf'; ISSCC 2026 paper 31.2; 'ISSCC 2026 Session 31D.pdf' pp.6-8)
identity: unverified
depth: listed
checked: 2026-11-30
bears_on: hardware, background, quantization, acceptance
one_line: Unverified; the repo says: Samsung 28nm; LLaMA-3-8B-Distilled (DeepSeek-R1) and fine-tuned LLaMA-3-8B-Instruct; assumes 32Gb/s external DRAM; faster point is not accuracy-neutral.
---

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: ISSCC 2026 paper 31.2 (Revolver) [outside assigned sources]; ISSCC'26 31.2 (Revolver)
- As recorded (venue, year): ISSCC 2026, paper 31.2; ISSCC 2026
- Repo says: Samsung 28nm; LLaMA-3-8B-Distilled (DeepSeek-R1) and fine-tuned LLaMA-3-8B-Instruct; assumes 32Gb/s external DRAM; faster point is not accuracy-neutral.
- Repo says: LLaMA-3-8B-Distilled; 'Prefill uses high-precision weights; decode PAPS HP/LP 8/3 or 8/4'; 'assumes a 32Gb/s external DRAM bandwidth'.
- Numbers the repo attributes to it (unverified): 979.8 ms/token (PAPS-8/3), 1197.8 ms/token (PAPS-8/4); prefill 837.9 mJ/inference; GSM8K 77.7 -> 73.0
- Numbers the repo attributes to it (unverified): '979.8ms/token' PAPS-8/3, '1197.8ms/token' PAPS-8/4; prefill '837.9mJ/inference'; GSM8K '77.7 to 73.0 (-4.7 percentage points)', PAPS-8/4 '75.7'; Samsung 28nm, 20.25 mm2, '16.4 TOPS INT4; 4.1 TOPS INT8' (audit).
- How the repo got this: 'Reviewed 2026-08-25. PDF content was used only as evidence'; evidence '31.2 pp.6-8'.
- How the repo got this: 'Reviewed 2026-08-25'; page-cited local PDF.

## Cited in

- docs/isscc_phase_metrics_table.md
- docs/isscc_table_evidence_audit.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
