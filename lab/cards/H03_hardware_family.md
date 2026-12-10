---
id: H03
title: Which array width and weight port keep the stack balanced at each bandwidth?
idea: Try other array sizes and memory speeds
proposed_by: owner
so_far: A double-width array helps at 64 GB/s, barely at 32
cost: Free
thread: hardware
serves: hardware-family
status: framed
rank: 4
updated: 2026-12-01
owner:
ceiling: At NF4 and 64 GB/s the baseline decoder goes from 26.6 tokens/s on the 64x64 array to about 39.7 on a 64x128 array (verify/plain 1.09), with the drafter cost borrowed from the 64x64 compile. At 32 GB/s the same change gives about 2%.
prediction: The saved compiles will show one rule: speculation keeps its multiplier whenever the array can take in what memory delivers, whether by a wider array or a wider weight port. On tokens/s per unit of array area the wider port wins at 64 GB/s. My estimate.
kill_if: The saved notes show the wider arrays were compiled under an area rule that makes them incomparable with the 64x64 array. Then record that and close.
next: Free. Price the DFlash decoder on every compiled array width through lab/price.py and add the CLAIMS.md row (the notes are already summarised in the research log). No run.
prior_art: sequoia, spectra-tombesi, dynacore, liztail, sisa, tpu-v1
---

## Mechanism

The balance rule (CLAIMS.md A2) says verification costs about a plain step when memory delivers no more
weights per cycle than the array loads. Above balance there are two ways back: a wider weight port (the 2x
feed already in CLAIMS.md A3) or a wider array. Both are compiled on `db08440`; only the first is in CLAIMS.md.
This card moves the verify term at 64 GB/s and above, not on the reference system.

## Ceiling

From `python lab/price.py --table` and the 16-prompt acceptance (4.4247 tokens/round at 24 rows):
NF4, 64 GB/s, 64x64: 2.05x, 26.4 tokens/s at 24 rows. With a 256-byte weight port: 3.00x, 38.7. With a 64x128
array: 3.04x, 39.7 (24 rows priced between the 16- and 32-row compiles; drafter cost borrowed, so the tier
is "borrowed"). The owner's decision of 2026-11-30 makes the hardware family the primary scope, and the
next-steps list asks for other array sizes. The compiles exist; the claim does not.

## Prior art

Hardware-aware tree sizing is published (the first key). The others are accelerator papers the
repo lists as reshaping an array for small-batch weight delivery or switching array and vector modes. None
is opened yet. What is left for us would be the precision x bandwidth x array map for speculative decoding.

## Plan

1. Free: read the array-width notes and the three dated notes in the fig2 folder; find the area assumption.
2. Free: one table per bandwidth through `lab/price.py`: plain, verify at 24/40/64 rows, best decoder,
   tokens/s and tokens/s per array area. Compile the DFlash drafter on the wide arrays only if the owner
   wants the borrowed cost removed (a compile needs approval).
3. Add a CLAIMS.md row and correct the CLAUDE.md line that says only bandwidth, precision and a 2x feed were swept.

## Log

- 2026-11-30: framed. Ceiling numbers are from `lab/price.py`; the notes are not read yet.
- 2026-12-01: the array-width notes are now read and summarised in the research log (two entries on wider
  arrays, in `lab/LOG_1_current.md` and `lab/LOG_2_settled.md`). They agree with the ceiling above: a wider
  array removes the verification penalty at 64 GB/s and gives about two percent at 32 GB/s, a faster feed
  adds nothing on top, and the equal-area rule is an assumption, not a synthesized design. What is left for
  this card: price the DFlash decoder on those arrays through `lab/price.py` and add the CLAIMS.md row.
- 2026-12-08: recorded from the 2026-12-01 idea panel ("match tile fill to memory; cap trees at 64/f"). Both critics: dead on the reference system (balanced, nothing to gain); above balance it is the existing 2x-feed row of CLAIMS.md A3, and the tree-size cap never binds.
- 2026-12-09: [H31](H31_balance_rule_across_hardware.md) compiled square 32x32 and 128x128 arrays with their own drafter costs; `lab/price.py` now prices other array heights. This card's free step (64x128, drafter borrowed) is unchanged.
