---
paths:
  - "CLAIMS.md"
  - "lab/cards/*.md"
  - "lab/PROTOCOL.md"
---

You are editing a ledger. Before you save:

- Every headline number you add or change needs a line in a `<!-- checks -->` block naming the cell it comes from (syntax at the top of `lab/check.py`). Never type a number from memory or from another document's prose.
- Each number carries its basis: model, precision, GB/s, prompt set, evidence tier.
- Re-read the file just before you edit it; another session may have changed it. Change only the rows you own.
- A card's `prediction` and `kill_if` are never edited after its first run.
- Afterwards run `python3 lab/check.py --write` and fix what it reports.
