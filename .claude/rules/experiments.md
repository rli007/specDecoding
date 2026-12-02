---
paths:
  - "research/**/*.py"
  - "research/**/README.md"
---

You are writing an experiment or its write-up.

- No run (replay, compile, Modal, anything that loads a model) without the owner's yes in this conversation. One yes covers one run.
- Price through `lab/price.py`; do not write the speedup formula again. Charge every added pass, row and scorer in `extra_ms`.
- Score the baseline on the same prompts in the same script, and report the paired difference with a bootstrap interval over prompts.
- The script writes the result files (CSV or JSON). The README quotes them and ties each headline number to its cell with a `<!-- checks -->` block.
- A README states Question, Answer, Basis, Limits and Reproduce. A new folder belongs to a card in `lab/cards/`.
- Decoders call the model for raw forward passes only, never `generate()`.
- If a run fails, record that it failed. Never fill in a number.
