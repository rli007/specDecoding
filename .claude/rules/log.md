---
paths:
  - "lab/LOG_*.md"
  - "lab/LOG_checks.txt"
---

You are editing the research log. It exists so that nobody has to open a folder to learn its conclusion.

- One entry per result: a heading `### Title (YYYY-MM-DD, positive|negative|mixed|infrastructure)`, then the lines **Asked**, **Did** (with basis and evidence tier), **Found**, **Takeaway**, **Where**, and **Reopen if** for a negative or mixed result.
- Keep an entry short; the README named under Where holds the detail. The takeaway says what to believe or do differently. It does not repeat the numbers.
- Tie numbers to file cells in `lab/LOG_checks.txt`: a line `[the entry's exact title]`, then one check line per number (syntax at the top of `lab/check.py`; test one with `python3 lab/check.py --try 'LINE'`). If you rename an entry, rename its block there too.
- Part 1 is what today's work stands on and the leads still open. When an entry stops driving work, move it to part 2. Part 3 is for earlier cost bases; quote no number from it.
- Every research folder, report, document, experiment family and closed card needs an entry; the checker fails otherwise. Run `python3 lab/check.py --write` when you are done.
