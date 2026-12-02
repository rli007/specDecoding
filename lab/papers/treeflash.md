---
key: treeflash
title: TreeFlash: Parallel AR-Approximation for Faster Speculative Decoding
authors: Peer Rheinboldt, Frédéric Berdoz, Roger Wattenhofer
year: 2026
id: arXiv:2606.03819
url: https://arxiv.org/abs/2606.03819
identity: verified 2026-11-30
depth: abstract
checked: 2026-11-30
bears_on: rows
one_line: Adds a small previous-token-conditioned MLP to a one-pass block drafter so its tree drafts better approximate autoregressive distributions.
---

## What it does

One-shot block drafters predict each draft token from the prefix only, so their distribution diverges from the verifier's autoregressive distribution as draft depth grows, and tree drafting makes this worse. TreeFlash adds an MLP conditioned on the drafter's hidden state and the previous token, in a two-stage approximation that keeps O(1) decoding time. The abstract claims state-of-the-art results across tasks and models.

## Setup

Not recorded.

## Numbers

- 12%: higher block efficiency than marginal tree drafting (abstract claim)
- 9%: higher speedup than marginal tree drafting (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: TreeFlash
- As recorded (venue, year): not recorded
- Repo says: 'a search summary of TreeFlash quotes +4% over DDTree' (README); CLAIMS A12 repeats it.
- Numbers the repo attributes to it (unverified): '+4% over DDTree' (README, CLAIMS A12)
- How the repo got this: README: 'a search summary of TreeFlash ...'; 'None of those papers was read in full.'

## Cited in

- CLAIMS.md
- research/make_rows_pay_20261130/README.md

## Source log

- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-01: arXiv returned this title for 2606.03819 (lab/fetch.py); nothing was read.
- 2026-12-01: merged with the stub that the repo had under this name; one record per paper.
