---
name: survey
description: Literature survey that cannot cite an unread paper. Opens each paper on its own page, reads the closest ones in full, has a second reader confirm every number, and writes the results into the ledger by script. Use before framing or comparing against prior work, when a paper is still at depth "listed", or when asked for related work or a literature review.
argument-hint: [topic or record keys, e.g. "verification" or "ddtree dspark"]
---

# Survey the literature

Topic or keys: $ARGUMENTS

The ledger is `lab/LITERATURE.md` (an index) over `lab/papers/<key>.md` (one record per paper). Depth says how far a paper was read and what it may be used for; the table is at the top of the index.

Rules: no title, author, id or number is ever typed from memory. Agents read pages; `lab/ingest.py` writes the records. A paper counts as `read` only when one agent read the full text and a second, independent agent found the numbers on the page.

## Steps

1. **Scope.** Decide which records to open and which to read in full:
   - `python3 lab/ingest.py --seeds --topics <topic>` lists the records on a topic that are still below `read`.
   - Read in full (`deep`) the papers a card will be compared against. Everything else is confirmed on its abstract page only.
2. **Questions.** Write three to seven questions you need each fully read paper to answer (how many target passes per round, lossless or not, which baseline, which models and precision, how verification cost grows with rows).
3. **Run the workflow** with the Workflow tool, named `lit-survey` (script: `.claude/workflows/lit-survey.js`), with args:
   `{ "date": "<today>", "topics": ["<topic>"] or "keys": [...], "deep": ["<key>", ...], "questions": [...], "discover": [{"tag": "<topic>", "angle": "<one sentence describing what to search for>"}] }`
   Leave `discover` out when you only want to verify known records. To add a paper the owner names, pass it directly: `"papers": [{"key": "<short-name>", "id": "arXiv:<id>", "hint": "<what it is said to do>", "bears_on": "<topic>", "discovered": true, "deep": true}]`. After ingesting, run `python3 lab/fetch.py` so arXiv confirms the new ids. Discovery searches use generic technical terms only: never a person, lab, chip or project name.
4. **Ingest.** When the workflow finishes, its notification names an output file. Run
   `python3 lab/ingest.py --from-result <that file>` and then `python3 lab/check.py --write`.
   Rejected readings, wrong ids and pages that did not open are printed. A wrong id means the repo cited a paper that is not at that address: fix the record by hand only after you have opened the right page.
5. **Read what came back.** Open the records that reached `read`. For each one fill "What it means for us" by hand: does it change the passes over the target's weights, the rows per pass, the drafting cost or the acceptance rule; would it survive a 4-bit target on a memory-bound array; what does it leave for us?
6. **Report** to the owner: which papers are now read, which earlier statements in the repo the papers contradict (each record lists them), which cards this affects, and what is still unread.

A statement like "nobody has done X" needs a survey with discovery on, and it still carries its search date.
