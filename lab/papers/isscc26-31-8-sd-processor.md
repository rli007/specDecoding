---
key: isscc26-31-8-sd-processor
title: A 28nm Speculative-Decoding LLM Processor Achieving 105-to-685µs/Token Latency for Billion-Parameter Models
id: none recorded (doi:10.1109/ISSCC49663.2026.11408953; ISSCC 2026 paper 31.8; local PDFs named '/Users/rli7/Downloads/31.8.pdf' and 'ISS…)
identity: unverified
depth: listed
checked: 2026-11-30
bears_on: hardware, verification, acceptance
one_line: Unverified; the repo says: Index (with [20]): 'Two SD chips in real silicon.' 'We found no analysis of how fast the array takes in weights during verify.' docs/paper_talk_notes.md: 28nm, 56.8mm2, 4MB SRAM, FP16/BF16…
---

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: Wang et al. [19] (ISSCC 2026 paper 31.8, 28nm SD processor); ISSCC'26 31.8 (Tsinghua SD processor)
- As recorded (venue, year): ISSCC 2026 (index, readable); 'ISSCC 2026, paper 31.8' (Oct 28 draft, ISCA intro); Dig. Tech. Papers pp. 546-548 (references.bib); docs call it 'tsinghua'; ISSCC 2026 (Feb 2026), Tsinghua
- Repo says: Index (with [20]): 'Two SD chips in real silicon.' 'We found no analysis of how fast the array takes in weights during verify.' docs/paper_talk_notes.md: 28nm, 56.8mm2, 4MB SRAM, FP16/BF16 target, FP8 draft; mechanisms EDRM, DBTM (lossy verifier), DEPC. Audit: top-2 depth-4 SD; DBTM not covered by the lossless guarantee.
- Repo says: Draft-model SD chip with three features: EDRM (shared FP exponents for duplicate tree tokens), DBTM ('per step: top 20% heads fp16, next 20% fp8, rest PRUNED' during verification; 'DBTM makes the verifier lossy'), DEPC ('accept/reject verdict stabilizes by ~layer 6 -> start next draft early'; 'restart = lossless'). 'drafts a tree (top-k per draft step), not a chain'; SD setup 'top-2 candidates and depth 4'.
- Numbers the repo attributes to it (unverified): docs/paper_talk_notes.md: 105-685 us/token, about 10x vs own AR baseline, 76.7% MACs idle in draft, 49.7% DRAM bandwidth idle in verify, DBTM -74.9% verify cost and 2.2-2.5x, DEPC +1.49-1.89x. docs/isscc_table_evidence_audit.md: TTL 33.9/89.7/220.0 ms/token, FTL 108.3/287.2/703.8 ms, 15.2/44.9/112.2 uJ/token, 4.5-60.3 TFLOPS.
- Numbers the repo attributes to it (unverified): talk notes: 28nm, 56.8mm2, 4MB SRAM; '105-685 us/token avg. ~10x vs own autoregressive baseline'; '76.7% MACs idle' in drafting, '49.7% dram bw idle' in verify; EDRM '-30.1% mac energy'; DBTM '86.7% of gradients ~0', '-74.9% verify cost, 2.2-2.5x throughput', '-0.2 to -0.5% accuracy'; DEPC '89.6% of cases: layer 6 onward agrees with final layer', '+1.49-1.89x'. Audit: FTL 108.3/287.2/703.8 ms, TTL 33.9/89.7/220.0 ms/token, 15.2/44.9/112.2 uJ/token, 56.82 mm2, '4.5-60.3 TFLOPS'; pairs Gemma-3-1B/110M, Phi-2-2.7B/345M, LLaMA-2-7B/774M. Tex table: '9.97-10.29x vs AR'.
- How the repo got this: Conflicting. Oct 28 draft ref 26: '(title only; mechanism not characterized)'. ISCA intro: 'The publisher pages did not expose full text during this revision, so the introduction makes only the high-level claims supported by their titles and the existing audit.' Audit: 'Reviewed 2026-08-25. PDF content was used only as evidence', evidence '`ISSCC 2026 Session 31D.pdf`: ... 31.8 pp.24-26'. docs/pa…
- How the repo got this: Local PDFs cited by page and figure: 'Reviewed 2026-08-25. PDF content was used only as evidence'; '`ISSCC 2026 Session 31D.pdf`, pp.24-26'; talk notes are organised 'one section per figure' (fig 31.8.3-31.8.5) but also say 'CHECK their model table before quoting next to 31.1'.

## Cited in

- deliverables/dse_framing_20261027/formal_intro_latex/references.bib
- deliverables/dse_framing_20261027/formal_intro_review_2026-11-03.md
- deliverables/dse_framing_20261027/isca_isscc_introduction_v2.md
- deliverables/dse_framing_20261027/paper_draft_intro_methods_2026-10-28.md
- deliverables/dse_framing_20261027/paper_intro_methods_readable_2026-10-29.md
- deliverables/dse_framing_20261027/related_work_index_2026-10-29.md
- docs/all_configs_and_isscc_comparison.md
- docs/history/CLAUDE_2026-08-16.md
- docs/isscc_phase_metrics_table.md
- docs/isscc_table_evidence_audit.md
- docs/paper_study_deck_2026-07-31.md
- docs/paper_talk_notes.md
- docs/plots/isscc_sd_comparison_table.tex
- docs/progress_deck_2026-07-31.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
