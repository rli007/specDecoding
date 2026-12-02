---
key: shortname
title: Full title exactly as it appears on the page that was opened
authors: First Author et al.
year: 2026
id: arXiv:0000.00000
url: https://arxiv.org/abs/0000.00000
identity: unverified
depth: listed
checked: YYYY-MM-DD
bears_on: rows | verification | acceptance | drafters | quantization | hardware | exactness | background
stance: baseline | competitor | building block | background
one_line: What it does, in one plain sentence.
---

<!--
Rules for this record (delete this comment once filled).

identity  `verified YYYY-MM-DD` only after the page at `url` was opened in that session and its title
          matches `title`. Otherwise `unverified`. Never fill a title, id or number from memory.
depth     listed      named somewhere; nothing opened
          abstract    abstract page opened
          read        full text read; every number below carries its table, figure or section
          reproduced  we ran it; link the research folder
What each depth may be used for is printed at the top of lab/LITERATURE.md.
-->

## What it does

Two to five sentences: the method, and the mechanism that makes it faster or cheaper.

## Setup

Models, hardware, serving stack, baseline, workload. Precision of the target and the drafter.

## Numbers

One line each: the number, its unit and basis, and where it is in the paper (Table 2, Section 4.1).
Write "abstract claim" for a number seen only in the abstract.

## What it means for us

Does it change the number of passes over the target's weights, the rows per pass, the drafting cost or the
acceptance rule? Would it survive on a memory-bound systolic accelerator at 4-bit? What does it leave open?

## Source log

- YYYY-MM-DD: what was opened (URL), by which session, and how far it was read.
