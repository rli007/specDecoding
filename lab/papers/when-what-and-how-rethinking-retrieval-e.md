---
key: when-what-and-how-rethinking-retrieval-e
title: When, What, and How: Rethinking Retrieval-Enhanced Speculative Decoding
authors: Min Fang, Zhihui Fu, Qibin Zhao et al.
year: 2025
id: arXiv:2511.01282
url: https://arxiv.org/abs/2511.01282
identity: verified 2026-12-11
depth: abstract
checked: 2026-12-11
bears_on: rows
one_line: A speculative decoding framework that decides when to retrieve, which retrieved candidates to verify, and uses relaxed verification for retrieved drafts.
---

## What it does

ReSpec is a retrieval-enhanced speculative decoding framework that uses an entropy-guided trigger to start retrieval only when uncertainty is low, and feedback-driven selection to organize several candidates for parallel verification. It applies strict checks to model-generated drafts and a relaxed verification strategy to retrieved drafts. The abstract reports outperforming EAGLE-2 and SAM-Decoding on Spec-Bench while maintaining output quality.

## Setup

Not recorded.

## Numbers

- over 33%: speedup over EAGLE-2 on Spec-Bench (abstract: 'outperforming EAGLE-2 and SAM-Decoding by over 33% and 25%') (abstract claim)
- over 25%: speedup over SAM-Decoding on Spec-Bench (abstract claim)

## The repo's earlier statements, checked against the paper

- **partly wrong**: our description of the paper (Same work and the record's components match (entropy-guided trigger, feedback-driven candidate selection for parallel verification, relaxed verification for retrieved drafts). But the record says ReSpec 'fails the lossless requirement'. The abstract does not say that: it describes strict checks for model drafts and relaxed verification for retrieved drafts 'achieving a better balance between accuracy and efficiency', and says the method maintains output quality. The 'fails the lossless requirement' wording is the record's own judgment, not the page's claim.)

## What it means for us

Not assessed yet.

## Source log

- 2026-12-11: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2511.01282 (lab/fetch.py); nothing was read.
