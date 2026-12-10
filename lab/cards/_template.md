---
id: H00
title: What changes, and what should improve (one line)
idea: The main idea in plain words, under 80 characters
proposed_by: owner | claude | both
so_far: What we know, in plain words (say "Untested" if nothing)
cost: What the next step costs (Free | About $3 | Not priced | None left)
kind: hypothesis
thread: 1 row price | 2 make rows pay | 3 cheaper verification | hardware | exactness | infrastructure
serves: lossless-gain | lossy-curve | exactness | evaluation | hardware-family | cost-model | second-model | gpu
status: idea
rank: 99
updated: YYYY-MM-DD
owner:
ceiling:
prediction:
kill_if:
next:
prior_art:
blocked_on:
outcome:
result:
learned:
evidence:
claims:
---

<!--
How to fill this in (delete this comment when the card is framed).

kind     hypothesis      an idea that a run can confirm or kill: needs everything below
         question        something only a person can answer: needs `blocked_on` (the question) and
                         `changes` (which claims move with the answer), and nothing else
         infrastructure  something to build: needs `done_when` and `next`, and the Plan and Log sections
serves   which need of the goal this card answers; QUEUE.md lists the needs that have no card

status   idea     one line, nothing else required
         framed   every field down to prior_art is filled and the five sections below are written;
                  nothing has been run; waiting for the owner
         running  a session has claimed the card and is working on it; `owner` names the session and date.
                  Runs still need the owner's yes. Release the card (back to framed, owner cleared) if you stop.
         parked   blocked on something outside the repo; say what in `blocked_on`
         closed   `outcome` is one of: gain, no gain, infeasible, superseded, answered, built; `result`
                  gives the number beside the prediction; `learned` says in one sentence what we now
                  believe differently; `evidence` lists the research folders; `claims` lists the
                  CLAIMS.md rows that were edited
idea, proposed_by, so_far, cost   the row of the "Ideas at a glance" table in lab/LOG.md. Plain words, no jargon; keep
         so_far and cost true after every run. proposed_by is who had the idea: owner, claude, or both when the
         owner set the question and Claude proposed the method.
rank     lower runs first. Rank by (ceiling after pricing) x (chance it works) / (cost of the next test).
ceiling  the most this could give if it worked perfectly, with its source (an oracle, CLAIMS.md section F,
         or arithmetic shown below). If you cannot bound it, that is the first test.
prediction  a number with its basis, written BEFORE any run: for example
         "+6% tokens per round at 24 rows, NF4, 80 prompts, out of fold". Never edit it afterwards.
kill_if  the result that ends this card, also written before any run.
next     the single next action, its cost, and whether it needs the owner's approval.
prior_art  keys of records in lab/papers/, closest first. The closest ones must be opened, not just named.
-->

## Mechanism

What changes, in two or three sentences. Which term of
`speedup = tokens per round x plain ms / (verify ms + draft ms)` moves, and why.
Name the binding resource on the reference system (NF4 at 32 GB/s: memory traffic) and say whether this idea relieves it.

For shared-row proposals, name the operator and resident weight tile, when each row's input becomes available,
and the later pass or bytes the result can eliminate. Give the same-width ordinary tree as a control. State
where the advantage should change with bandwidth, prefix length or array feed, and which costs still need measuring.

## Ceiling

The arithmetic or oracle behind `ceiling`, with file paths. Price it: tokens per round are not a speedup until
the added rows, passes and drafting are charged.

## Prior art

For each key in `prior_art`: what it does, on what setup, its headline number with the table or section it comes
from, and what is left for us. A number taken from an abstract is marked "abstract claim".

## Plan

The ladder, cheapest rung first. Stop at the first rung that fails `kill_if`.

1. Arithmetic or oracle bound from saved data (free).
2. Offline replay with a held-out split (seconds to minutes, CPU).
3. Small live pilot (Modal, dollars).
4. Full measurement and a lossless or quality check.

For each rung that needs a run: the command, the cost, the prompt split, and what the baseline is scored on.

## Log

Dated entries, newest last. Each run: what was approved, what ran, the result beside the prediction, and the decision.
