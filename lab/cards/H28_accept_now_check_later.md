---
id: H28
title: Accept now, check later: patch a rejected word, keep the draft after it, and verify that path in spare rows next round
idea: Accept near-misses now, check them next round
proposed_by: both
so_far: +9.2% at best, under its 10% bar
cost: None left
kind: hypothesis
thread: 2 make rows pay
serves: lossless-gain
status: closed
rank: 2
updated: 2026-12-09
owner:
ceiling: Not bounded yet; the first rung is the bound. The looser target is what typical acceptance commits, +12% to +26% tokens per round (CLAIMS.md A12, EAGLE-3), since this tries to get the same tokens without changing the output.
prediction: Written before any run. (a) Bound, saved NF4 DFlash lists, 80 prompts: if the target's text after the rejected draft token were always the same as after its own token, a fresh 24-row tree plus a patched path with its own 24-row tree gives +15% to +25% tokens per round and +5% to +12% tokens/s over DDTree at 24 rows. I give 50% that the bound on tokens/s exceeds +10%. (b) Loose acceptance itself, estimated on the 32 prompts with saved target scores, gives +12% to +20% tokens per round at a probability ratio of 0.3 and its best tree stays at 32 rows or fewer.
kill_if: The bound (a) is under +10% tokens/s over DDTree at 24 rows, after charging its rows and the second draft block. Then even perfect luck does not pay and the card closes with no GPU run.
next: Nothing.
prior_art: carryover-drafting, adaptivespec, approximate-sd, revisiting-lossy-verification-in-specula
blocked_on:
outcome: no gain
result: (a) At the bound +16.03% tokens per round (predicted +15% to +25%) and +9.23% tokens/s, under the +10% kill line; +1.93% if the two texts agree half the time. (b) Loose acceptance at ratio 0.3 is estimated at +4.74% at 24 rows (predicted +12% to +20%; the estimate understates it), and 24 rows or fewer stay best, as predicted.
learned: Loose acceptance and extra rows catch the same near misses, so one replaces the other. Reaching 64 rows needs better guesses, not a looser judge.
evidence: research/accept_then_check_20261209
claims:
---

## Mechanism

The owner asked whether typical acceptance could keep its speed and win its accuracy back, using the spare rows.
Loose acceptance keeps a drafted token d where the target wanted t. This card treats that as a guess instead of a
decision. The round commits t, as strict decoding does. The next round verifies two things in one weight stream:
a fresh tree after t, and a patched path: t, then the tokens the target already confirmed after d, then a new
drafted block after those. If the text after t is the text after d, the patched path is accepted and the round
catches up with loose acceptance. If not, the fresh tree stands. The output is the strict one either way.

Tokens per round rises; verify ms rises by the extra rows and draft ms by a second block in the same drafter pass.
It relies on rows being cheap, so it should fade at long context, where they are not.

## Ceiling

Rung 1 of the Plan.

## Prior art

`adaptivespec`, `approximate-sd` (read) keep d for good. FLy (abstract only, not in the ledger)
accepts d for a window and rolls back if a second mismatch follows; it changes the output. `carryover-drafting`
(read) gives rejected rows' states to the drafter. Ouroboros (abstract only, not in the ledger) reuses discarded
drafts as phrases and must be read before any novelty claim. Search of 2026-12-09, not a survey.

## Plan

1. Bound and loose-acceptance estimate from saved data (free).
2. One recorded GPU run: how often the target's text after d equals its text after t (owner's yes).

## Log

- 2026-12-09: framed and claimed from the owner's question about typical acceptance.
- 2026-12-09: run and closed. The named 24+24 bound is +9.23% tokens/s, under the kill line. Smaller trees chosen
  after the run reach +10.9% at the same bound; that does not reopen it.

<!-- checks
+9.23% = research/accept_then_check_20261209/replay.csv :: where arm=patch, rows=24+24, setting=1.0 -> gain_tok_s_pct
+10.9% = research/accept_then_check_20261209/replay.csv :: where arm=patch, rows=16+16, setting=1.0 -> gain_tok_s_pct
-->
