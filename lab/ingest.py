#!/usr/bin/env python3
"""Turn verified paper readings into records in lab/papers/.  Standard library only.

Agents read papers; this script writes the records, so no model retypes a title, an id or a number on its
way into the ledger.  Readings come from the survey workflow (.claude/workflows/lit-survey.js).

    python lab/ingest.py --from-result FILE   ingest the readings in a finished workflow's result file
    python lab/ingest.py                      ingest checksummed reading files from lab/papers/_inbox/
    python lab/ingest.py --verify FILE        only check one inbox file (exit 1 if bad)
    python lab/ingest.py --seeds [--topics rows,verification] [--keys a,b] [--below read]
                                              print the papers the survey should open, as JSON

Rules the script enforces:
  - A reading must be for the paper on record: its arXiv id has to match the id already in the record.
  - `identity: verified` is written only when the page was opened and it is the paper the repo describes.
  - Depth follows what was opened: `abstract` for the abstract page; `read` only when the full text was
    read AND a second, independent reading confirmed the numbers that are kept.
  - Numbers the second reading could not find on the page are dropped and listed under "Not confirmed".
  - A record is never downgraded, and the notes under "What it means for us", "What the repo recorded
    before verification" and "Cited in" are kept.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPERS = ROOT/'lab'/'papers'
DEPTHS = ('listed', 'abstract', 'read', 'reproduced')
REQUIRED = ('key', 'title', 'id', 'url', 'opened', 'title_matches', 'depth', 'date', 'bears_on', 'one_line')
ARXIV = re.compile(r'(?<![\d.])((?:0[7-9]|[12]\d)(?:0[1-9]|1[0-2])\.\d{4,5})(?:v\d+)?(?![\d.])')
KEPT_SECTIONS = ('What the repo recorded before verification', 'Cited in')


def checksum(text):
    """FNV-1a over UTF-16 code units; the survey workflow can compute the same value in JavaScript."""
    h = 0x811c9dc5
    data = text.encode('utf-16-le')
    for i in range(0, len(data), 2):
        h ^= data[i] | (data[i + 1] << 8)
        h = (h * 0x01000193) & 0xffffffff
    return f'{h:08x}'


def problems_in(reading):
    problems = [f'missing `{k}`' for k in REQUIRED if reading.get(k) in (None, '')]
    if reading.get('depth') not in DEPTHS:
        problems.append(f'depth `{reading.get("depth")}` is not one of {", ".join(DEPTHS)}')
    if not re.fullmatch(r'[a-z0-9][a-z0-9_-]*', str(reading.get('key', ''))):
        problems.append(f'key `{reading.get("key")}` must be lower-case letters, digits, - or _')
    if reading.get('depth') in ('abstract', 'read') and not (reading.get('opened') and reading.get('title_matches')):
        problems.append('depth above `listed` needs opened=true and title_matches=true')
    if not re.fullmatch(r'\d{4}-\d{2}-\d{2}', str(reading.get('date', ''))):
        problems.append(f'date `{reading.get("date")}` must be YYYY-MM-DD')
    return problems


def load(path):
    """(reading, problems) for an inbox file {"checksum": "...", "reading": "<json text>"}."""
    try:
        wrapper = json.loads(Path(path).read_text())
        payload, claimed = wrapper['reading'], wrapper['checksum']
    except (json.JSONDecodeError, KeyError, TypeError, OSError) as exc:
        return None, [f'not a reading file: {exc}']
    if checksum(payload) != claimed:
        return None, [f'checksum mismatch (file says {claimed}, content gives {checksum(payload)}): the reading was altered on the way to disk']
    try:
        reading = json.loads(payload)
    except json.JSONDecodeError as exc:
        return None, [f'reading is not JSON: {exc}']
    return reading, problems_in(reading)


def one_line(text):
    return re.sub(r'\s+', ' ', str(text or '')).strip()


def front(fields):
    return '---\n' + '\n'.join(f'{k}: {one_line(v)}' for k, v in fields.items() if v not in (None, '')) + '\n---\n'


def existing(path):
    """(fields, body) of a record already on disk, or ({}, '')."""
    if not path.exists():
        return {}, ''
    text = path.read_text()
    lines = text.split('\n')
    if lines[0].strip() != '---':
        return {}, text
    fields = {}
    for i, line in enumerate(lines[1:], 1):
        if line.strip() == '---':
            return fields, '\n'.join(lines[i + 1:])
        if ':' in line:
            k, v = line.split(':', 1)
            fields[k.strip()] = v.strip()
    return {}, text


def section(body, name):
    m = re.search(rf'^##\s+{re.escape(name)}\s*\n(.*?)(?=^##\s|\Z)', body, re.M | re.S | re.I)
    return m.group(1).strip() if m else ''


def bullets(items):
    return '\n'.join(f'- {one_line(i)}' for i in items if one_line(i)) or '- none recorded'


def render(reading, old_fields, old_body):
    verified = bool(reading.get('opened') and reading.get('title_matches'))
    depth = reading['depth'] if verified else 'listed'
    full_text = depth == 'read'
    kept = [n for n in reading.get('numbers', []) if n.get('confirmed', not full_text)]
    dropped = [n for n in reading.get('numbers', []) if not n.get('confirmed', not full_text)]
    if full_text and not reading.get('second_reading'):
        depth = 'abstract'                         # full text without an independent check stays at abstract
    by_api = old_fields.get('identity', '').startswith('verified')             # arXiv's own title and authors win over a reader's
    fields = {
        'key': reading['key'], 'title': old_fields['title'] if by_api and old_fields.get('title') else reading['title'],
        'authors': (old_fields.get('authors') if by_api else None) or reading.get('authors'),
        'year': (old_fields.get('year') if by_api else None) or reading.get('year'),
        'id': old_fields.get('id') or reading['id'], 'url': reading['url'],
        'identity': f'verified {reading["date"]}' if verified else 'unverified',
        'depth': depth, 'checked': reading['date'], 'bears_on': old_fields.get('bears_on') or reading['bears_on'],
        'stance': reading.get('stance') or old_fields.get('stance'), 'one_line': reading['one_line'],
    }
    number_lines = [f'{one_line(n.get("value"))}: {one_line(n.get("what"))} ({one_line(n.get("where")) or "location not given"})' for n in kept]
    log = [line for line in section(old_body, 'Source log').split('\n') if line.strip().startswith('-')]
    log.append(f'- {reading["date"]}: {one_line(reading.get("source_note")) or "opened " + reading["url"]}')
    what = one_line(reading.get('what_it_does'))
    fixes = [c.get('note') for c in reading.get('repo_claims', []) if c.get('verdict') == 'corrected by the second reader' and c.get('note')]
    if fixes and not what.startswith('Corrected by the second reader'):
        what = f'Corrected by the second reader: {one_line(fixes[0])} (The first reader had written: {what})'
    ours = section(old_body, 'What it means for us')
    if not ours or ours == 'Not assessed yet.':
        ours = one_line(reading.get('means_for_us')) or 'Not assessed yet.'
    parts = [
        front(fields),
        '## What it does\n\n' + (what or 'Not recorded.'),
        '## Setup\n\n' + (one_line(reading.get('setup')) or 'Not recorded.'),
        '## Numbers\n\n' + (bullets(number_lines) if number_lines else
                             '- none recorded' + ('' if depth == 'read' else ' (open the full text before quoting a number)')),
    ]
    if dropped:
        parts.append('## Not confirmed\n\nA second reading could not find these on the page. Do not quote them.\n\n'
                     + bullets(f'{n.get("value")}: {n.get("what")} ({n.get("where") or "no location"})' for n in dropped))
    if reading.get('limits'):
        parts.append('## Limits the paper states\n\n' + bullets(reading['limits']))
    if reading.get('answers'):
        parts.append('## Answers to our questions\n\n' + bullets(
            f'{a.get("question")} {a.get("answer")} ({a.get("where") or "location not given"})' for a in reading['answers']))
    if reading.get('repo_claims'):
        parts.append('## The repo\'s earlier statements, checked against the paper\n\n' + bullets(
            f'**{a.get("verdict")}**: {a.get("claim")}' + (f' ({a.get("note")})' if a.get('note') else '') for a in reading['repo_claims']))
    parts.append('## What it means for us\n\n' + ours)
    for name in KEPT_SECTIONS:
        if section(old_body, name):
            parts.append(f'## {name}\n\n' + section(old_body, name))
    parts.append('## Source log\n\n' + '\n'.join(dict.fromkeys(log)))
    return '\n\n'.join(parts) + '\n', depth


def same_title(a, b):
    """True when two titles are the same paper's title up to case, punctuation and a dropped subtitle."""
    wa, wb = (set(re.findall(r'[a-z0-9]+', t.lower())) for t in (a, b))
    if not wa or not wb:
        return True                    # nothing to compare against
    return len(wa & wb) / len(wa | wb) >= 0.6 or wa <= wb or wb <= wa


def write_record(reading, papers=PAPERS):
    if not reading.get('id') and str(reading.get('url', '')).startswith('http'):
        reading = {**reading, 'id': f'none recorded ({reading["url"]})'}          # a page with no arXiv id, such as a proceedings entry
    problems = problems_in(reading)
    if problems:
        return f'REJECTED {reading.get("key", "?")}: ' + '; '.join(problems)
    target = papers/f'{reading["key"]}.md'
    old_fields, old_body = existing(target)
    if not old_fields and not reading.get('discovered'):
        return f'REJECTED {reading["key"]}: there is no record with this key (only a newly discovered paper may create one)'
    claimed = set(ARXIV.findall(str(reading.get('id', ''))))
    if not old_fields and claimed:
        for other in sorted(papers.glob('*.md')):
            if not other.name.startswith('_') and claimed & set(ARXIV.findall(existing(other)[0].get('id', ''))):
                return f'REJECTED {reading["key"]}: arXiv:{", ".join(sorted(claimed))} is already recorded as `{other.stem}`; read it under that key'
    on_record = set(ARXIV.findall(old_fields.get('id', '')))
    on_page = set(ARXIV.findall(str(reading.get('id_on_page', ''))))          # what the opened page showed, not what we asked for
    if on_record and claimed and not (on_record & claimed):
        return f'REJECTED {reading["key"]}: the reading names arXiv:{", ".join(sorted(claimed))} but the record holds arXiv:{", ".join(sorted(on_record))}'
    if on_record and 'arxiv.org' in str(reading.get('url', '')) and not on_page:
        return f'REJECTED {reading["key"]}: the reader opened an arXiv page but did not report the identifier it showed'
    if on_record and on_page and not (on_record & on_page):
        return (f'REJECTED {reading["key"]}: the page showed arXiv:{", ".join(sorted(on_page))} but the record holds '
                f'arXiv:{", ".join(sorted(on_record))}; fix the record by hand if its id was wrong')
    if old_fields.get('identity', '').startswith('verified') and not same_title(old_fields.get('title', ''), reading.get('title', '')):
        return (f'REJECTED {reading["key"]}: the reader reported the title "{one_line(reading.get("title"))[:90]}" but the record, '
                f'confirmed by arXiv, says "{old_fields.get("title", "")[:90]}"')
    text, depth = render(reading, old_fields, old_body)
    old_depth = old_fields.get('depth') if old_fields else None
    if old_depth in DEPTHS and DEPTHS.index(old_depth) > DEPTHS.index(depth):
        return f'kept     {target.name}: already at depth `{old_depth}`; the new reading is `{depth}`'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)
    return f'wrote    {target.name}: depth `{depth}`' + (f' (was `{old_depth}`)' if old_depth and old_depth != depth else '')


def ingest(path, keep=False, papers=PAPERS):
    """Ingest one checksummed inbox file."""
    reading, problems = load(path)
    if problems:
        return f'REJECTED {Path(path).name}: ' + '; '.join(problems)
    message = write_record(reading, papers)
    if not keep and not message.startswith('REJECTED'):
        Path(path).unlink()
    return message


def readings_in(result_file):
    """The list of readings inside a workflow result file (the task output or a saved copy of it)."""
    raw = Path(result_file).read_text()
    data = json.JSONDecoder().raw_decode(raw[raw.find('{'):])[0]
    for holder in (data.get('result'), data):
        if isinstance(holder, dict) and isinstance(holder.get('readings'), list):
            return holder['readings'], holder
    raise SystemExit(f'no `readings` list found in {result_file}')


def seeds(topics, keys, below, papers=PAPERS):
    out = []
    for path in sorted(papers.glob('*.md')):
        if path.name.startswith('_'):
            continue
        fields, body = existing(path)
        tags = [t.strip() for t in fields.get('bears_on', '').split(',') if t.strip()]
        if keys and fields.get('key') not in keys:
            continue
        if topics and not keys and not (set(tags) & topics):
            continue
        if DEPTHS.index(fields.get('depth', 'listed')) >= DEPTHS.index(below):
            continue
        if not fields.get('url', '').startswith('http'):
            print(f'cannot be opened: {fields.get("key")} has no url (add one to the record by hand)', file=sys.stderr)
            continue
        recorded = section(body, 'What the repo recorded before verification')
        name = re.search(r'^- Names used: (.*)$', recorded, re.M)
        lines = re.findall(r'^- (?:Repo says|Numbers the repo attributes to it \(unverified\)): (.*)$', recorded, re.M)
        says = ' || '.join(lines)
        if len(says) > 900:
            says = says[:900].rsplit('. ', 1)[0] + '. [cut]'
        out.append({'key': fields['key'], 'id': fields.get('id', ''), 'url': fields['url'],
                    'name': (name.group(1) if name else fields['key'])[:80], 'says': says,
                    'bears_on': fields.get('bears_on', ''), 'depth': fields.get('depth', 'listed')})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description='Turn verified paper readings into records in lab/papers/.')
    ap.add_argument('--from-result', metavar='FILE', help='a finished survey workflow\'s result file')
    ap.add_argument('--verify', metavar='FILE', help='check one inbox file and exit')
    ap.add_argument('--keep', action='store_true', help='leave inbox files in place')
    ap.add_argument('--seeds', action='store_true', help='print the papers a survey should open, as JSON')
    ap.add_argument('--topics', default='', help='with --seeds: comma-separated topics (rows, verification, acceptance, ...)')
    ap.add_argument('--keys', default='', help='with --seeds: comma-separated record keys')
    ap.add_argument('--below', default='read', choices=DEPTHS, help='with --seeds: only records below this depth')
    args = ap.parse_args(argv)
    if args.seeds:
        chosen = seeds({t.strip() for t in args.topics.split(',') if t.strip()}, {k.strip() for k in args.keys.split(',') if k.strip()}, args.below)
        print(json.dumps({'papers': chosen}))
        return 0
    if args.verify:
        _, problems = load(args.verify)
        print('ok' if not problems else 'BAD: ' + '; '.join(problems))
        return 1 if problems else 0
    if args.from_result:
        readings, holder = readings_in(args.from_result)
        results = [write_record(r) for r in readings]
        for name in ('wrong_ids', 'not_opened'):
            for item in holder.get(name, []) or []:
                results.append(f'{name:10s} {item.get("key")}: {one_line(item.get("note"))[:200]}')
    else:
        inbox = PAPERS/'_inbox'
        files = sorted(inbox.glob('*.json')) if inbox.is_dir() else []
        if not files:
            print('nothing to ingest in lab/papers/_inbox')
            return 0
        results = [ingest(p, args.keep) for p in files]
    print('\n'.join(results))
    print('now run: python lab/check.py --write')
    return 1 if any(r.startswith('REJECTED') for r in results) else 0


if __name__ == '__main__':
    sys.exit(main())
