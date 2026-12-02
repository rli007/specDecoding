#!/usr/bin/env python3
"""Confirm paper identities against the arXiv API.  Standard library only; no agent involved.

For every record in lab/papers/ that carries an arXiv id, this asks arXiv which paper that id is and writes
the title, authors and year it returns into the record, with `identity: verified <today>`.  An id arXiv
does not know is reported, and the record stays `unverified`.  Reading depth is not touched: knowing that
a paper exists is not having read it.

    python3 lab/fetch.py               every record with an arXiv id
    python3 lab/fetch.py --keys a,b    only these records
    python3 lab/fetch.py --dry-run     print what arXiv returns; change nothing

It sends arXiv nothing but the ids.  Records without an arXiv id (chips, blogs, proceedings pages) are left
for the survey workflow, which opens their pages.
"""
from __future__ import annotations

import argparse
import datetime
import sys
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ingest  # noqa: E402

API = 'https://export.arxiv.org/api/query?max_results={n}&id_list={ids}'
ATOM = {'a': 'http://www.w3.org/2005/Atom'}
ORDER = ('key', 'title', 'authors', 'year', 'id', 'url', 'identity', 'depth', 'checked', 'bears_on', 'stance', 'one_line')


class CitationMetadata(HTMLParser):
    def __init__(self):
        super().__init__()
        self.fields = {}

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        name = values.get('name') or ''
        if tag == 'meta' and name.startswith('citation_') and values.get('content'):
            self.fields.setdefault(name, []).append(values['content'])


def abstract_identity(arxiv):
    """The official abstract also provides a machine-readable identifier and citation."""
    with urllib.request.urlopen(f'https://arxiv.org/abs/{arxiv}', timeout=60) as response:
        parser = CitationMetadata()
        parser.feed(response.read().decode('utf-8'))
    fields = parser.fields
    if fields.get('citation_arxiv_id') != [arxiv]:
        raise ValueError(f'arXiv abstract did not confirm the requested id {arxiv}')
    names = [' '.join(reversed(name.split(', ', 1))) for name in fields['citation_author']]
    authors = ', '.join(names[:3]) + (' et al.' if len(names) > 3 else '')
    return fields['citation_title'][0], authors, fields['citation_date'][0][:4]


def ask(ids):
    """{id: (title, authors, year)} for the ids arXiv knows."""
    found = {}
    for i in range(0, len(ids), 40):
        batch = ids[i:i + 40]
        request = urllib.request.Request(API.format(n=len(batch), ids=','.join(batch)), headers={'User-Agent': 'literature-ledger/1.0'})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                feed = ET.fromstring(response.read())
        except urllib.error.HTTPError as exc:
            if exc.code != 403 or len(ids) != 1:
                raise
            time.sleep(3)
            found[ids[0]] = abstract_identity(ids[0])
            return found
        for entry in feed.findall('a:entry', ATOM):
            link = (entry.findtext('a:id', '', ATOM) or '').strip()
            match = ingest.ARXIV.search(link.rsplit('/abs/', 1)[-1])
            title = ' '.join((entry.findtext('a:title', '', ATOM) or '').split())
            if not match or not title or title.lower() == 'error':
                continue
            names = [' '.join((a.findtext('a:name', '', ATOM) or '').split()) for a in entry.findall('a:author', ATOM)]
            authors = ', '.join(names[:3]) + (' et al.' if len(names) > 3 else '')
            found[match.group(1)] = (title, authors, (entry.findtext('a:published', '', ATOM) or '')[:4])
        if i + 40 < len(ids):
            time.sleep(3)                       # arXiv asks automated clients to pause between requests
    return found


def log_line(body, line):
    """Append one line to the record's Source log, creating the section if it is missing."""
    marker = '## Source log'
    if marker not in body:
        return body.rstrip('\n') + f'\n\n{marker}\n\n{line}\n'
    return body.rstrip('\n') + f'\n{line}\n'


def main(argv=None):
    ap = argparse.ArgumentParser(description='Confirm paper identities against the arXiv API.')
    ap.add_argument('--keys', default='')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args(argv)
    wanted = {k.strip() for k in args.keys.split(',') if k.strip()}
    today = datetime.date.today().isoformat()
    records = []
    for path in sorted(ingest.PAPERS.glob('*.md')):
        if path.name.startswith('_'):
            continue
        fields, body = ingest.existing(path)
        ids = ingest.ARXIV.findall(fields.get('id', ''))
        if ids and (not wanted or fields.get('key') in wanted):
            records.append((path, fields, body, ids[0]))
    known = ask(sorted({r[3] for r in records}))
    confirmed = missing = 0
    for path, fields, body, arxiv in records:
        if arxiv not in known:
            missing += 1
            print(f'NOT FOUND  {fields.get("key")}: arXiv has no paper with id {arxiv}')
            if not args.dry_run:
                fields['identity'] = 'unverified'
                body = log_line(body, f'- {today}: arXiv returned no paper for {arxiv} (lab/fetch.py). The id is wrong or the paper was withdrawn.')
        else:
            title, authors, year = known[arxiv]
            confirmed += 1
            if args.dry_run:
                print(f'{fields.get("key"):40s} {arxiv}  {title[:90]}')
                continue
            old = fields.get('title', '')
            if old and old != 'not recorded' and not ingest.same_title(old, title):
                missing += 1
                print(f'MISMATCH   {fields.get("key")}: the record says "{old[:70]}" but arXiv:{arxiv} is "{title[:70]}"')
                fields['identity'] = 'unverified'
                body = log_line(body, f'- {today}: arXiv says {arxiv} is "{title}", not the title on record. The id or the title is wrong; fix by hand (lab/fetch.py).')
                ordered = {k: fields[k] for k in ORDER if fields.get(k)}
                ordered.update({k: v for k, v in fields.items() if k not in ordered and v})
                path.write_text(ingest.front(ordered) + '\n' + body.lstrip('\n'))
                continue
            fields.update(title=title, authors=authors, year=year, identity=f'verified {today}')
            note = f'- {today}: arXiv returned this title for {arxiv} (lab/fetch.py); nothing was read.'
            if note not in body:
                body = log_line(body, note)
        if not args.dry_run:
            ordered = {k: fields[k] for k in ORDER if fields.get(k)}
            ordered.update({k: v for k, v in fields.items() if k not in ordered and v})
            path.write_text(ingest.front(ordered) + '\n' + body.lstrip('\n'))
    print(f'{confirmed} identities confirmed by arXiv, {missing} not found or mismatched, of {len(records)} records with an arXiv id')
    return 1 if missing else 0


if __name__ == '__main__':
    sys.exit(main())
