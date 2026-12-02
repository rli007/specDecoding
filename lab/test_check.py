#!/usr/bin/env python3
"""Tests for lab/check.py: build a small fake repo, plant one fault at a time, and require the checker to catch it.

    python lab/test_check.py

Standard library only.  Nothing in the real repo is read or written.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check  # noqa: E402
import ingest  # noqa: E402

check.LEGACY = {'study_20261101'}          # in the fake repo, the one folder that predates the loop

CLAIMS = """# Claims

## A1. Speed

The tree reaches 3.36x at 4.425 tokens per round; 86% of the ideal is kept, from a 77.61 ms pass.
The table says 4.71 tokens per round. See [numbers](research/study_20261101/numbers.csv) and `research/study_20261101/README.md`.
Prior work: DDTree (arXiv 2604.12989).

<!-- checks
3.36x = research/study_20261101/numbers.csv :: where method=tree, chosen=True -> speedup
3.36x = research/study_20261101/numbers.csv :: where basis="NF4, 32 GB/s", method=tree, chosen=True -> speedup
tpr: 4.425 = research/study_20261101/numbers.csv :: where method=tree, chosen=True -> tokens_per_round
plain: _ = research/study_20261101/numbers.csv :: where method=tree, chosen=True -> plain_ms
round: _ = research/study_20261101/numbers.csv :: where method=tree, chosen=True -> round_ms
3.36x = calc :: tpr * plain / round
86% = research/study_20261101/summary.json :: stack[basis=nf4_bw32].kept * 100
77.61 = research/study_20261101/summary.json :: latency.total_ms
4.71 = research/study_20261101/README.md :: "| tree, 64 rows | 4.71"     # prose source
-->
"""

NUMBERS = """basis,method,chosen,speedup,tokens_per_round,plain_ms,round_ms
"NF4, 32 GB/s",tree,True,3.3603,4.4251,147.93,194.80
"NF4, 32 GB/s",tree,False,3.10,4.2,147.93,200.0
"NF4, 32 GB/s",chain,True,2.67,3.4,147.93,188.0
"""

SUMMARY = '{"latency": {"total_ms": 77.6142}, "stack": [{"basis": "nf4_bw32", "kept": 0.8626}, {"basis": "nf4_bw64", "kept": 0.54}]}'

OLD_README = "# Old study\n\n| tree, 64 rows | 4.71 |\n"

CARD = """---
id: H01
title: Fork-aware scorer
thread: 2 rows
serves: lossless-gain
status: framed
rank: 1
updated: 2026-12-01
ceiling: +34% tokens per round (oracle)
prediction: +5% tokens per round at 64 rows
kill_if: under +3% after pricing
next: offline replay on saved lists (needs approval)
prior_art: ddtree
---

## Mechanism
text
## Ceiling
text
## Prior art
text
## Plan
text
## Log
- 2026-12-01 framed
"""

PAPER = """---
key: ddtree
title: Trees from one block-drafter pass
id: arXiv:2604.12989
url: https://arxiv.org/abs/2604.12989
identity: verified 2026-12-01
depth: abstract
bears_on: rows
one_line: Builds a draft tree from one block pass.
---

## Source log
- 2026-12-01 opened the abstract page; title matched.
"""

LOG = """# Current

### The tree beats the chain (2026-11-01, positive)

- **Asked:** q
- **Did:** d
- **Found:** f
- **Takeaway:** trees pay
- **Where:** `research/study_20261101`

### Fork-aware scoring, first look (2026-12-02, mixed)

- **Asked:** q
- **Did:** d
- **Found:** f
- **Takeaway:** small
- **Where:** `research/fork_20261202`
"""

NEW_README = """# New study

**Question.** q
**Answer.** a
**Basis.** b

## Limits
l
## Reproduce
r

The study says 3.36x.

<!-- checks
3.36x = research/study_20261101/numbers.csv :: where method=tree, chosen=True -> speedup
-->
"""


def reindex(root):
    cards, papers = check.records(root/'lab'/'cards'), check.records(root/'lab'/'papers')
    check.write_indexes(root, cards, papers)


def build(root):
    files = {
        'CLAIMS.md': CLAIMS, 'CLAUDE.md': '# rules\n',
        'research/study_20261101/numbers.csv': NUMBERS, 'research/study_20261101/summary.json': SUMMARY,
        'research/study_20261101/README.md': OLD_README,
        'research/fork_20261202/README.md': NEW_README,
        'lab/cards/H01_fork_scorer.md': CARD.replace('## Log', '## Log\n- evidence so far: research/fork_20261202'),
        'lab/papers/ddtree.md': PAPER, 'lab/PROTOCOL.md': '# protocol\n', 'lab/LOG_1_current.md': LOG,
        'lab/LOG_2_settled.md': '# Settled\n', 'lab/LOG_3_history.md': '# History\n', 'lab/LOG_4_data_and_documents.md': '# Data\n',
    }
    for name, text in files.items():
        path = root/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    check.write_indexes(root, check.records(root/'lab'/'cards'), check.records(root/'lab'/'papers'))


def edit(root, name, old, new):
    path = root/name
    text = path.read_text()
    assert old in text, f'test bug: {old!r} not in {name}'
    path.write_text(text.replace(old, new, 1))


def errors_after(change, reindex=False):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        build(root)
        change(root)
        if reindex:
            check.write_indexes(root, check.records(root/'lab'/'cards'), check.records(root/'lab'/'papers'))
        return check.run(root)[0].errors


CASES = [
    # (name, change, text an error must contain, regenerate the indexes after the change?)
    ('the document states a different number than the file',
     lambda r: edit(r, 'CLAIMS.md', 'reaches 3.36x', 'reaches 3.63x') or edit(r, 'CLAIMS.md', '3.36x = research', '3.63x = research'),
     'document says 3.63x', False),
    ('the evidence file changes under the document',
     lambda r: edit(r, 'research/study_20261101/numbers.csv', '3.3603', '3.1203'), 'document says 3.36x', False),
    ('the text is edited but the check is not',
     lambda r: edit(r, 'CLAIMS.md', 'reaches 3.36x at', 'reaches 3.41x at'), 'does not appear in the text', False),
    ('a number hides inside a longer one (86 inside 186)',
     lambda r: edit(r, 'CLAIMS.md', 'tokens per round; 86% of', 'tokens per round; 186% of'), 'does not appear in the text', False),
    ('a failed run wrote NaN where the number should be',
     lambda r: edit(r, 'research/study_20261101/summary.json', '77.6142', 'NaN'), 'document says 77.61', False),
    ('a number is quoted from a paper that was not read in full',
     lambda r: edit(r, 'CLAIMS.md', '4.71 = research/study_20261101/README.md', '4.71 = lab/papers/ddtree.md :: "4.71"\n4.71 = research/study_20261101/README.md'), 'may be quoted only at depth `read`', False),
    ('a new README has no checks block',
     lambda r: edit(r, 'research/fork_20261202/README.md', '<!-- checks', '<!-- notes'), 'needs a `<!-- checks -->` block', False),
    ('a derived number no longer follows from its inputs',
     lambda r: edit(r, 'research/study_20261101/numbers.csv', '194.80', '250.00'), 'calc', False),
    ('a rescaled JSON cell disagrees',
     lambda r: edit(r, 'research/study_20261101/summary.json', '0.8626', '0.7926'), 'document says 86%', False),
    ('a quoted table row disappears from the source',
     lambda r: edit(r, 'research/study_20261101/README.md', '4.71', '4.17'), 'does not contain', False),
    ('a selector matches two rows',
     lambda r: edit(r, 'CLAIMS.md', 'where method=tree, chosen=True -> speedup', 'where method=tree -> speedup'), '2 rows match', False),
    ('calc uses a name that was never bound',
     lambda r: edit(r, 'CLAIMS.md', 'tpr * plain / round', 'tpr * plain / verify'), 'not a named check', False),
    ('a cited path does not exist',
     lambda r: edit(r, 'CLAIMS.md', '`research/study_20261101/README.md`', '`research/study_20261101/MISSING.md`'), 'cited path does not exist', False),
    ('a framed card has no prediction',
     lambda r: edit(r, 'lab/cards/H01_fork_scorer.md', 'prediction: +5% tokens per round at 64 rows\n', ''), 'needs `prediction`', True),
    ('a framed card has no kill rule',
     lambda r: edit(r, 'lab/cards/H01_fork_scorer.md', 'kill_if: under +3% after pricing\n', ''), 'needs `kill_if`', True),
    ('a card cites prior art that has no record',
     lambda r: edit(r, 'lab/cards/H01_fork_scorer.md', 'prior_art: ddtree', 'prior_art: treeflash'), 'no record in lab/papers', True),
    ('a card relies on a paper nobody opened',
     lambda r: edit(r, 'lab/papers/ddtree.md', 'depth: abstract', 'depth: listed'), 'none of the prior art', True),
    ('a card closes as a gain against an unread paper',
     lambda r: edit(r, 'lab/cards/H01_fork_scorer.md', 'status: framed',
                    'status: closed\noutcome: gain\nresult: +6%\nlearned: x\nevidence: research/fork_20261202'), 'read it in full first', True),
    ('a card closes without saying what was learned',
     lambda r: edit(r, 'lab/cards/H01_fork_scorer.md', 'status: framed',
                    'status: closed\noutcome: no gain\nresult: +1%\nevidence: research/fork_20261202'), 'needs `learned`', True),
    ('a card serves no stated need',
     lambda r: edit(r, 'lab/cards/H01_fork_scorer.md', 'serves: lossless-gain', 'serves: fun'), 'is not one of', True),
    ('a question card has no question',
     lambda r: edit(r, 'lab/cards/H01_fork_scorer.md', 'status: framed', 'kind: question\nstatus: parked'), 'needs `blocked_on`', True),
    ('a new status document appears',
     lambda r: (r/'lab'/'STATUS.md').write_text('# where we are\n'), 'a new document in lab/', False),
    ('a new top-level summary appears',
     lambda r: (r/'SUMMARY.md').write_text('# summary\n'), 'a new top-level document', False),
    ('a retired number comes back',
     lambda r: edit(r, 'lab/cards/H01_fork_scorer.md', '- 2026-12-01 framed', '- 2026-12-01 framed; EAGLE-3 reached 3.74x'), 'retired number', True),
    ('an experiment folder has no entry in the research log',
     lambda r: edit(r, 'lab/LOG_1_current.md', '`research/fork_20261202`', '`somewhere else`'), 'has no entry in the research log', True),
    ('a log entry has no takeaway',
     lambda r: edit(r, 'lab/LOG_1_current.md', '- **Takeaway:** small\n', ''), 'has no `- **Takeaway:**` line', True),
    ('a log entry heading is malformed',
     lambda r: edit(r, 'lab/LOG_1_current.md', '(2026-12-02, mixed)', '(December, sort of)'), 'an entry heading must read', True),
    ('the log index is stale',
     lambda r: edit(r, 'lab/LOG_1_current.md', 'trees pay', 'trees pay well'), 'lab/LOG.md', False),
    ('a log entry states a number its file does not hold',
     lambda r: (r/'lab'/'LOG_checks.txt').write_text('[The tree beats the chain]\n9.99x = research/study_20261101/numbers.csv :: where method=tree, chosen=True -> speedup\n'), 'document says 9.99x', False),
    ('check lines point at a log entry that no longer exists',
     lambda r: (r/'lab'/'LOG_checks.txt').write_text('[An entry that was renamed]\n3.36x = research/study_20261101/numbers.csv :: where method=tree, chosen=True -> speedup\n'), 'not in the log', False),
    ('a card closes without a log entry',
     lambda r: edit(r, 'lab/cards/H01_fork_scorer.md', 'status: framed',
                    'status: closed\noutcome: no gain\nresult: +1%\nlearned: x\nevidence: research/fork_20261202'), 'closed card `H01` has no entry', True),
    ('a backdated folder tries to skip the rules',
     lambda r: [(r/'research'/'sneaky_20261101').mkdir(), (r/'research'/'sneaky_20261101'/'README.md').write_text('# x\n')], 'missing `Question`', False),
    ('a paper claims to be read without recording numbers',
     lambda r: edit(r, 'lab/papers/ddtree.md', 'depth: abstract', 'depth: read'), '`## Numbers`', True),
    ('a paper is marked read at the abstract without a verified identity',
     lambda r: edit(r, 'lab/papers/ddtree.md', 'identity: verified 2026-12-01', 'identity: unverified'), 'verified identity', True),
    ('an arXiv id is cited with no record',
     lambda r: edit(r, 'CLAIMS.md', 'arXiv 2604.12989', 'arXiv 2611.12356'), 'has no record in lab/papers', False),
    ('a new research folder belongs to no card',
     lambda r: edit(r, 'lab/cards/H01_fork_scorer.md', 'research/fork_20261202', 'elsewhere'), 'no card in lab/cards', True),
    ('a new README omits its limits',
     lambda r: edit(r, 'research/fork_20261202/README.md', '## Limits', '## Notes'), 'missing `Limits`', False),
    ('the queue is stale',
     lambda r: edit(r, 'lab/cards/H01_fork_scorer.md', 'rank: 1', 'rank: 2'), 'lab/QUEUE.md', False),
    ('the literature index is stale',
     lambda r: edit(r, 'lab/papers/ddtree.md', 'Builds a draft tree', 'Builds one draft tree'), 'lab/LITERATURE.md', False),
]


def reading_file(folder, reading, tamper=False):
    import json
    payload = json.dumps(reading)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/f'{reading.get("key", "x")}.json'
    path.write_text(json.dumps({'checksum': ingest.checksum(payload), 'reading': payload.replace('2.3x', '3.2x') if tamper else payload}))
    return path


READING = {'key': 'treeflash', 'title': 'A tree paper', 'id': 'arXiv:2609.00001', 'id_on_page': '2609.00001', 'url': 'https://arxiv.org/abs/2609.00001',
           'opened': True, 'title_matches': True, 'depth': 'read', 'date': '2026-12-01', 'bears_on': 'rows',
           'one_line': 'Trees.', 'second_reading': True, 'discovered': True,
           'numbers': [{'value': '2.3x', 'what': 'speedup over chain', 'where': 'Table 2', 'confirmed': True},
                       {'value': '9.9x', 'what': 'not on the page', 'where': 'Table 9', 'confirmed': False}]}


def ingest_failures():
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        papers = Path(tmp)/'papers'
        papers.mkdir()
        inbox = papers/'_inbox'
        # 1. a good reading becomes a record that the checker accepts at depth `read`
        message = ingest.ingest(reading_file(inbox, READING), papers=papers)
        text = (papers/'treeflash.md').read_text() if (papers/'treeflash.md').exists() else ''
        if 'depth: read' not in text or '2.3x' not in text or 'identity: verified 2026-12-01' not in text:
            out.append(('a confirmed full reading is recorded at depth read', [message]))
        if '9.9x' in text.split('## Not confirmed')[0]:
            out.append(('an unconfirmed number is kept out of the Numbers section', [text]))
        # 2. a reading altered on its way to disk is rejected
        message = ingest.ingest(reading_file(inbox, READING, tamper=True), papers=papers)
        if not message.startswith('REJECTED') or 'checksum' not in message:
            out.append(('an altered reading is rejected', [message]))
        # 3. a shallower reading never replaces a deeper record
        message = ingest.ingest(reading_file(inbox, {**READING, 'depth': 'abstract', 'numbers': []}), papers=papers)
        if not message.startswith('kept') or 'depth: read' not in (papers/'treeflash.md').read_text():
            out.append(('a record is never downgraded', [message]))
        # 4. full text without an independent second reading stays at abstract, numbers withheld
        ingest.ingest(reading_file(inbox, {**READING, 'key': 'solo', 'id': 'arXiv:2609.00002', 'id_on_page': '2609.00002', 'second_reading': False,
                                           'numbers': [{'value': '2.3x', 'what': 'speedup', 'where': 'Table 2'}]}), papers=papers)
        text = (papers/'solo.md').read_text()
        if 'depth: abstract' not in text or '2.3x' in text.split('## Not confirmed')[0]:
            out.append(('an unchecked full reading stays at abstract', [text]))
        # 6. a reading whose key matches no record (a mistyped key) cannot create one
        message = ingest.ingest(reading_file(inbox, {**READING, 'key': 'treeflahs', 'discovered': False}), papers=papers)
        if not message.startswith('REJECTED') or 'no record' not in message:
            out.append(('a reading for an unknown key is rejected', [message]))
        # 7. the page showed a different arXiv id than the record holds, although the reading names the record's id
        message = ingest.ingest(reading_file(inbox, {**READING, 'id_on_page': '2609.99999'}), papers=papers)
        if not message.startswith('REJECTED') or 'record holds' not in message:
            out.append(('a page showing another paper id is rejected', [message]))
        # 8. the reader reports a title that is not the one confirmed for this id
        path = papers/'treeflash.md'
        path.write_text(path.read_text().replace('title: A tree paper', 'title: Scalable verification on arrays'))
        message = ingest.ingest(reading_file(inbox, {**READING, 'title': 'A completely different thing about cats'}), papers=papers)
        if not message.startswith('REJECTED') or 'confirmed by arXiv' not in message:
            out.append(('a reading with the wrong title is rejected', [message]))
        # 9. a second record for a paper the ledger already holds is refused
        message = ingest.ingest(reading_file(inbox, {**READING, 'key': 'treeflash-long-title-slug'}), papers=papers)
        if not message.startswith('REJECTED') or 'already recorded' not in message:
            out.append(('a duplicate record for the same arXiv id is refused', [message]))
        # 10. a full reading whose summary the second reader corrected carries the correction up front
        ingest.ingest(reading_file(inbox, {**READING, 'key': 'fixed', 'id': 'arXiv:2609.00004', 'id_on_page': '2609.00004', 'what_it_does': 'Wrong summary.',
                                           'repo_claims': [{'claim': 'the first reader\'s summary of the method', 'verdict': 'corrected by the second reader', 'note': 'It is a tree, not a chain.'}]}), papers=papers)
        text = (papers/'fixed.md').read_text() if (papers/'fixed.md').exists() else ''
        if 'Corrected by the second reader: It is a tree, not a chain.' not in text.split('## Setup')[0]:
            out.append(('a corrected summary leads the record', [text[:300]]))
        # 5. a page whose title did not match cannot be verified
        message = ingest.ingest(reading_file(inbox, {**READING, 'key': 'wrongid', 'id': 'arXiv:2609.00003', 'id_on_page': '2609.00003', 'title_matches': False}), papers=papers)
        if not message.startswith('REJECTED'):
            out.append(('a title mismatch is rejected above depth listed', [message]))
    return out


def gain_failures():
    import contextlib, io, json, random
    import gain
    out = []
    rng = random.Random(1)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'per_prompt.csv'
        rows = ['prompt_id,arm,tokens,rounds']
        for i in range(24):
            rounds = rng.randint(30, 40)
            rows += [f'{i},base,{rounds*4.4:.1f},{rounds}', f'{i},better,{rounds*4.4*1.10 + rng.uniform(-3, 3):.1f},{rounds}', f'{i},same,{rounds*4.4 + rng.uniform(-6, 6):.1f},{rounds}']
        path.write_text('\n'.join(rows) + '\n')
        def run(*extra):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                gain.main([str(path), '--baseline', 'base', '--rows', '24', '--json', *extra])
            return json.loads(buf.getvalue())
        r = run('--method', 'better')
        if not (9 < r['gain_pct'] < 11 and r['interval_excludes_zero'] and r['goes_in_claims'] and not r['clears_headline_bar']):
            out.append(('a 10% gain is measured, recorded, and not called a headline', [json.dumps(r)]))
        r = run('--method', 'same')
        if r['interval_excludes_zero'] or r['goes_in_claims']:
            out.append(('noise is not called a gain', [json.dumps(r)]))
        r = run('--method', 'better', '--extra-ms', '20')
        if r['gain_pct'] > 1:
            out.append(('added work per round is charged', [json.dumps(r)]))
        path.write_text('\n'.join(rows[:-1]) + '\n')                       # one prompt now lacks an arm
        try:
            run('--method', 'same')
            out.append(('unpaired prompts are refused', ['no error raised']))
        except SystemExit as exc:
            if 'same prompts' not in str(exc):
                out.append(('unpaired prompts are refused', [str(exc)]))
    return out


def main():
    clean = errors_after(lambda root: None)
    failures = ingest_failures() + gain_failures()
    if clean:
        failures.append(('a clean repo passes', clean))
    for name, change, expect, reindex in CASES:
        found = errors_after(change, reindex)
        if not any(expect in e for e in found):
            failures.append((name, found))
    for name, found in failures:
        print(f'FAIL  {name}')
        for e in found or ['(no errors reported)']:
            print(f'        {e}')
    total = len(CASES) + 1 + 10 + 4
    print(f'{"FAILED" if failures else "ok"}: {total - len(failures)} of {total} tests pass (checker, ingest and gain)')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
