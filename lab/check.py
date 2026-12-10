#!/usr/bin/env python3
"""Mechanical checks for the research loop.  Standard library only, no model, about a second.

    python lab/check.py            verify everything (exit status 1 if anything is wrong)
    python lab/check.py --write    regenerate lab/QUEUE.md, lab/LITERATURE.md and lab/LOG.md from the records, then verify
    python lab/check.py --brief    short status: what is running, what is next

What is checked, and the failure each check exists to stop (lab/PROTOCOL.md has the reasoning):

  numbers   A `<!-- checks ... -->` block ties numbers written in a document to cells of the evidence
            files.  The check fails when the document and the file disagree.
  links     Every repo path a ledger cites must exist.
  cards     lab/cards/*.md: a hypothesis needs a ceiling, a prediction and a kill rule before it may run,
            and a result with evidence before it may close.  lab/QUEUE.md must match the cards.
  papers    lab/papers/*.md: every paper has a reading depth, and a verified identity before it may be
            relied on.  Every arXiv id cited in a ledger must have a record.  lab/LITERATURE.md must match.
  folders   Every research folder has a README.  Folders dated on or after START also state question,
            answer, basis, limits and a reproduce command, and belong to a card.
  size      Documents that are always loaded stay short.

Check-block syntax (one check per line inside the comment; `#` starts a note):

    <!-- checks
    3.36x = research/x/numbers.csv :: where basis="NF4, 32 GB/s", chosen=True -> speedup
    77.61 = research/x/runs/n1/summary.json :: latency.total_ms
    86%   = research/x/figure.csv :: where figure=C, basis=nf4_bw32 -> kept * 100
    4.71  = research/x/README.md :: "| DDTree, 64 rows | 4.71"
    tpr: 4.425 = research/x/numbers.csv :: where chosen=True -> tokens_per_round
    plain: _   = research/x/numbers.csv :: where chosen=True -> plain_ms
    3.36x = calc :: tpr * plain / (verify + draft)
    -->

  left of `=`   the value as written in the document (units and signs are ignored); `_` binds a name only
  `name:`       optional; names the file's value (full precision) for later `calc` lines in the same document
  source        a repo path, or `calc`
  selector      CSV: `where col=value, col="a value, with a comma" -> column` (exactly one row must match)
                JSON: a key path such as `a.b[0].c` or `rows[name=x].value`
                any text file: a quoted literal that must occur in the file and contain the value
                optional `* k` or `/ k` rescales the file's value; optional `~ tol` sets the tolerance
  The written value must also appear in the document text between the previous heading and the block.
"""
from __future__ import annotations

import argparse
import ast
import csv
import datetime
import json
import operator
import re
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
LEGACY = set('''dflash_cost_sweep_20261112 dflash_ddtree_opt_20261112 dflash_tree_replay_20261112 eagle3_depth_sweep_20261119
fig2_sphinx_calibrated_20261103 layer_contribution_20261130 make_rows_pay_20261130 method_comparison_20261112 outline_20261116
row_pilots_20261130 sd_sensitivity_20261128 specmquant_20260929 sphinx_quality_20261130 sphinx_vllm_methods_20261113
typical_quality_20261117'''.split())      # research folders from before the loop; every other folder follows the card rules
ROOT_DOCS = {'AGENTS.md', 'CLAIMS.md', 'CLAUDE.md', 'README.md', 'LESSON.md', 'NOTES_FOR_MENTOR.md', 'VOYAGER_BUG_REPORT.md'}
LOG_TIERS = (('LOG_1_current.md', 'Current and promising', 'Read it in full before working on a thread.'),
             ('LOG_2_settled.md', 'Settled on the current cost basis', 'Known and not driving work now: tuned-out knobs, dead ends with their reopen condition, tooling.'),
             ('LOG_3_history.md', 'History: earlier cost bases and models', 'Direction only. Quote no number from it.'))
LOG_DATA = 'LOG_4_data_and_documents.md'
LOG_INDEX = 'LOG.md'
LOG_CHECKS = 'LOG_checks.txt'      # [entry title] then check lines; keeps the reading files short
# PROMISING.md: the hand-kept short list of next ideas, added at the owner's request on 2026-12-08.
LAB_DOCS = {'PROTOCOL.md', 'QUEUE.md', 'LITERATURE.md', 'PROMISING.md', LOG_INDEX, LOG_DATA} | {name for name, _, _ in LOG_TIERS}
ENTRY = re.compile(r'^### (.+?) \((\d{4}-\d{2}(?:-\d{2})?), (positive|negative|mixed|infrastructure)\)[ \t]*$', re.M)
ENTRY_PARTS = ('Asked', 'Did', 'Found', 'Takeaway', 'Where')
LOG_1_LIMIT = 50000              # bytes; past this, move entries that no longer drive work to LOG_2
STALE_DAYS = 7                   # a running card not updated for this long is flagged
SIZE_LIMITS = {'CLAUDE.md': 200, 'lab/PROTOCOL.md': 220}

STATUSES = ('idea', 'framed', 'running', 'parked', 'closed')
OUTCOMES = ('gain', 'no gain', 'infeasible', 'superseded', 'answered', 'built')
KINDS = ('hypothesis', 'question', 'infrastructure')
IDEA_FIELDS = ('idea', 'proposed_by', 'so_far', 'cost')          # the plain-words row of the ideas table in lab/LOG.md
IDEA_FROM = {'owner': 'You', 'claude': 'Claude', 'both': 'Both'}
IDEA_OPEN = {'running': 'Being worked on', 'framed': 'Ready to try', 'parked': 'Waiting on something', 'idea': 'Rough idea'}
NEEDS = {      # what the goal in CLAUDE.md section 2 needs; every card says which one it serves
    'lossless-gain': 'A lossless method that beats the baseline by 20% on the balanced system',
    'lossy-curve': 'A lossy curve backed by a quality score',
    'exactness': 'A live decoder whose output equals the sequential quantized target',
    'evaluation': 'Prompts and a baseline that a result can be trusted on',
    'hardware-family': 'The same story across array sizes, weight ports and bandwidths',
    'cost-model': 'Cost-model questions only the compiler author can settle',
    'second-model': 'Evidence on a second target model',
    'gpu': 'A measured GPU speedup',
}
SUPERSEDED = [     # numbers CLAIMS.md section E retires; they must not reappear in current documents
    (r'EAGLE-3[^.\n]{0,40}3\.74x', 'EAGLE-3 3.74x is the August basis'), (r'Medusa[^.\n]{0,40}1\.87x', 'Medusa 1.87x is the August basis'),
    (r'EAGLE-3[^.\n]{0,40}28\.2 tok', '28.2 tok/s is the August basis'), (r'verify/decode 1\.99', 'verify/decode 1.99 is the September compiler'),
    (r'EAGLE-1[^.\n]{0,40}2\.63x', 'EAGLE-1 2.63x charged five drafter passes'), (r'1\.72x\s*/\s*1\.20x', 'chain SD 1.72x / 1.20x is the base model, not Instruct'),
]
DEPTHS = ('listed', 'abstract', 'read', 'reproduced')
CARD_ALWAYS = ('id', 'title', 'thread', 'serves', 'status', 'rank', 'updated')
CARD_FRAMED = ('ceiling', 'prediction', 'kill_if', 'next', 'prior_art')
CARD_SECTIONS = ('Mechanism', 'Ceiling', 'Prior art', 'Plan', 'Log')
PAPER_ALWAYS = ('key', 'title', 'id', 'depth', 'bears_on', 'one_line')
README_PARTS = ('Question', 'Answer', 'Basis', 'Limits', 'Reproduce')
LOCAL_ONLY = ('run_logs/', 'scratch/', 'voyager_out/')      # may be absent on another machine: warn, not fail

NUM = re.compile(r'[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?')
ARXIV = re.compile(r'(?<![\d.])((?:0[7-9]|[12]\d)(?:0[1-9]|1[0-2])\.\d{4,5})(?:v\d+)?(?![\d.])')
BLOCK = re.compile(r'<!--\s*checks\b(.*?)-->', re.S)
CHECK = re.compile(r'^(?:(?P<name>[A-Za-z_]\w*)\s*:\s*)?(?P<value>\S+)\s*=\s*(?P<source>.+?)\s*::\s*(?P<sel>.+?)\s*$')
MD_LINK = re.compile(r'\]\(([^)\s]+)\)')
TICK = re.compile(r'`((?:research2?|deliverables|tools|scripts|docs|decoders|lab|run_logs|\.claude)/[^`\s]*)`')
HEADING = re.compile(r'^#{1,6}\s', re.M)


class Lookup(Exception):
    """A check could not be evaluated (missing file, row, key, or a bad selector)."""


class Report:
    def __init__(self):
        self.errors, self.warnings, self.counts = [], [], {}

    def error(self, where, message):
        self.errors.append(f'{where}: {message}')

    def warn(self, where, message):
        self.warnings.append(f'{where}: {message}')

    def count(self, what, n=1):
        self.counts[what] = self.counts.get(what, 0) + n


# ---------------------------------------------------------------- small parsers

def front_matter(text):
    """(fields, body).  Fields are `key: value` lines between two `---` lines at the very top."""
    lines = text.split('\n')
    if not lines or lines[0].strip() != '---':
        return {}, text
    fields = {}
    for i, line in enumerate(lines[1:], 1):
        if line.strip() == '---':
            return fields, '\n'.join(lines[i + 1:])
        if ':' in line and not line.startswith((' ', '\t', '#')):
            key, value = line.split(':', 1)
            fields[key.strip()] = value.strip()
    return {}, text


def records(folder):
    """[(path, fields, body)] for every record in a folder; files starting with `_` are templates."""
    if not folder.is_dir():
        return []
    out = []
    for path in sorted(folder.glob('*.md')):
        if not path.name.startswith('_'):
            out.append((path, *front_matter(path.read_text())))
    return out


def listed(value):
    return [v.strip() for v in (value or '').split(',') if v.strip()]


def split_outside_quotes(text, separator=','):
    """Split on commas that are not inside double quotes, so `basis="NF4, 32 GB/s", chosen=True` gives two filters."""
    parts, current, quoted = [], '', False
    for ch in text:
        if ch == '"':
            quoted = not quoted
        if ch == separator and not quoted:
            parts.append(current)
            current = ''
        else:
            current += ch
    return [p.strip() for p in parts + [current] if p.strip()]


def as_date(value):
    try:
        return datetime.date.fromisoformat((value or '').strip()[:10])
    except ValueError:
        return None


def written(token):
    """(number, decimals shown, digits as written) for a value such as `3.36x`, `+34%`, `6,343`; None if no number."""
    m = NUM.search(token)
    if not m:
        return None
    digits = m.group(0).lstrip('+-')
    plain = m.group(0).replace(',', '')
    mantissa = plain.lower().split('e')[0]
    decimals = len(mantissa.split('.')[1]) if '.' in mantissa else 0
    return float(plain), decimals, digits


def cell_number(raw):
    """The number in a file cell, or None when the cell is not a single number (units such as x, %, ms allowed)."""
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    text = str(raw).strip()
    m = NUM.search(text)
    if not m or re.sub(r'[\sx%]|ms|tok/s', '', text.replace(m.group(0), '', 1)):
        return None
    return float(m.group(0).replace(',', ''))


def appears(digits, text):
    """True when `digits` occurs in `text` as a whole number, not inside a longer number or a date."""
    text = re.sub(r'\d{4}-\d{2}-\d{2}', ' ', text)
    return re.search(rf'(?<![\d.,]){re.escape(digits)}(?!\d|[.,]\d)', text) is not None


def same(cell, wanted):
    if cell is None:
        return False
    a, b = cell_number(cell), cell_number(wanted)
    if a is not None and b is not None:
        return abs(a - b) <= 1e-9 * max(1.0, abs(b))
    return str(cell).strip().lower() == str(wanted).strip().lower()


# ---------------------------------------------------------------- reading one evidence cell

def csv_cell(path, selector):
    m = re.fullmatch(r'(?:where\s+(.*?)\s*)?->\s*(.+)', selector.strip())
    if not m:
        raise Lookup('CSV selector must look like `where col=value, col=value -> column`')
    filters = []
    for part in split_outside_quotes(m.group(1) or ''):
        if '=' not in part:
            raise Lookup(f'bad filter `{part}`')
        key, value = part.split('=', 1)
        filters.append((key.strip(), value.strip().strip('"')))
    column = m.group(2).strip()
    with path.open(newline='') as f:
        reader = csv.DictReader(f, delimiter='\t' if path.suffix.lower() == '.tsv' else ',')
        rows, columns = list(reader), reader.fieldnames or []
    for key in [k for k, _ in filters] + [column]:
        if key not in columns:
            raise Lookup(f'no column `{key}`; the file has: {", ".join(columns)}')
    hits = [r for r in rows if all(same(r.get(k), v) for k, v in filters)]
    if len(hits) != 1:
        raise Lookup(f'{len(hits)} rows match ({", ".join(f"{k}={v}" for k, v in filters) or "no filter"}); exactly 1 is needed')
    return hits[0][column]


def json_cell(path, selector):
    node = json.loads(path.read_text())
    for key, bracket in re.findall(r'([^.\[\]]+)|\[([^\]]*)\]', selector.strip()):
        if key:
            if not isinstance(node, dict) or key not in node:
                have = ', '.join(list(node)[:12]) if isinstance(node, dict) else type(node).__name__
                raise Lookup(f'no key `{key}` (found: {have})')
            node = node[key]
        elif bracket.strip('"\'') != bracket and isinstance(node, dict):
            node = node.get(bracket.strip('"\''), Lookup)
            if node is Lookup:
                raise Lookup(f'no key `{bracket}`')
        elif '=' in bracket:
            k, v = (s.strip() for s in bracket.split('=', 1))
            hits = [x for x in node if isinstance(x, dict) and same(x.get(k), v)] if isinstance(node, list) else []
            if len(hits) != 1:
                raise Lookup(f'{len(hits)} list entries match [{bracket}]; exactly 1 is needed')
            node = hits[0]
        else:
            try:
                node = node[int(bracket)]
            except (ValueError, IndexError, KeyError, TypeError):
                raise Lookup(f'cannot take [{bracket}]')
    return node


CALC_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
            ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}
CALC_FUNCS = {'min': min, 'max': max, 'abs': abs}


def calc(expression, names):
    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in names:
                raise Lookup(f'`{node.id}` is not a named check earlier in this document')
            return names[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in CALC_OPS:
            return CALC_OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in CALC_OPS:
            return CALC_OPS[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in CALC_FUNCS and not node.keywords:
            return CALC_FUNCS[node.func.id](*[ev(a) for a in node.args])
        raise Lookup('calc allows numbers, named checks, + - * / ** and min/max/abs only')
    try:
        return float(ev(ast.parse(expression, mode='eval')))
    except (SyntaxError, ZeroDivisionError, TypeError) as exc:
        raise Lookup(f'cannot evaluate `{expression}`: {exc}')


def evidence(root, source, selector, names):
    """Value named by `source :: selector`: a float, a non-numeric cell, or ('text', literal)."""
    selector = selector.strip()
    if source == 'calc':
        return calc(selector, names)
    path = root/source
    if not path.is_file():
        raise Lookup(f'evidence file not found: {source}')
    if selector.startswith('"'):
        if not (selector.endswith('"') and len(selector) > 1):
            raise Lookup('a text selector is one quoted literal')
        literal = selector[1:-1]
        text, where = path.read_text(), ''
        if source.startswith('lab/papers/'):          # a paper's number: only from its confirmed Numbers, only once read
            fields, body = front_matter(text)
            if fields.get('depth') not in ('read', 'reproduced'):
                raise Lookup(f'{source} is at depth `{fields.get("depth")}`: a paper\'s number may be quoted only at depth `read`')
            numbers = re.search(r'^##\s+Numbers\s*\n(.*?)(?=^##\s|\Z)', body, re.M | re.S)
            text, where = (numbers.group(1) if numbers else ''), ' in its Numbers section'
        if literal not in text:
            raise Lookup(f'the file does not contain "{literal}"{where}')
        return ('text', literal)
    scale = 1.0
    m = re.fullmatch(r'(.*\S)\s+([*/])\s*([0-9.]+)', selector)
    if m:
        selector = m.group(1)
        scale = float(m.group(3)) if m.group(2) == '*' else 1.0/float(m.group(3))
    kind = path.suffix.lower()
    if kind in ('.csv', '.tsv'):
        raw = csv_cell(path, selector)
    elif kind == '.json':
        raw = json_cell(path, selector)
    else:
        raise Lookup(f'cannot read a cell from a {kind or "plain"} file; quote a literal instead')
    number = cell_number(raw)
    return raw if number is None else number*scale


# ---------------------------------------------------------------- check 1: numbers

def check_one(rep, root, where, raw, section, names):
    """Test one check line.  `section` is the visible text that must contain the written value."""
    line = raw.split(' #')[0].strip() if not raw.strip().startswith('#') else ''
    if not line:
        return
    tolerance = None
    m = re.fullmatch(r'(.*\S)\s+~\s*([0-9.eE+-]+)', line)
    if m:
        try:
            line, tolerance = m.group(1), float(m.group(2))
        except ValueError:
            rep.error(where, f'bad tolerance in: {line}')
            return
    m = CHECK.match(line)
    if not m:
        rep.error(where, f'cannot parse this check: {line}')
        return
    rep.count('numbers')
    try:
        found = evidence(root, m['source'].strip(), m['sel'], names)
    except (Lookup, ValueError, ZeroDivisionError, KeyError, TypeError, OSError, csv.Error) as exc:
        rep.error(where, f'{m["value"]}: {type(exc).__name__ if not isinstance(exc, Lookup) else "cannot read the evidence"}: {exc}')
        return
    if m['name'] and isinstance(found, float):
        names[m['name']] = found
    if m['value'] == '_':
        return
    shown = written(m['value'])
    if isinstance(found, tuple):                       # quoted literal from a text file
        if shown and not appears(shown[2], found[1]):
            rep.error(where, f'the quoted text does not contain {shown[2]}')
    elif not isinstance(found, float) or shown is None:
        if str(found).strip() != m['value']:
            rep.error(where, f'document says {m["value"]}, {m["source"]} says {found}')
        return
    else:
        value, decimals, _ = shown
        limit = tolerance if tolerance is not None else 0.5 * 10.0 ** -decimals
        if not abs(found - value) <= limit * (1 + 1e-9) + 1e-12:          # written this way so NaN fails
            rep.error(where, f'document says {m["value"]}, {m["source"]} gives {found:.6g} ({m["sel"].strip()})')
    if shown and not appears(shown[2], section):
        rep.error(where, f'{shown[2]} is checked here but does not appear in the text it belongs to')


def check_numbers(rep, root, docs):
    for doc in docs:
        text = doc.read_text()
        names = {}
        for block in BLOCK.finditer(text):
            headings = [m.start() for m in HEADING.finditer(text, 0, block.start())]
            section = re.sub(r'<!--.*?-->', '', text[headings[-1] if headings else 0:block.start()], flags=re.S)
            first_line = text.count('\n', 0, block.start()) + 1
            for offset, raw in enumerate(block.group(1).split('\n')):
                check_one(rep, root, f'{rel(root, doc)}:{first_line + offset}', raw, section, names)


# ---------------------------------------------------------------- check 2: links

def rel(root, path):
    try:
        return str(Path(path).resolve().relative_to(Path(root).resolve()))
    except ValueError:
        return str(path)


def check_links(rep, root, docs):
    for doc in docs:
        text = re.sub(r'<!--.*?-->', '', doc.read_text(), flags=re.S)
        targets = [(t, doc.parent) for t in MD_LINK.findall(text)] + [(t, root) for t in TICK.findall(text) if '#' not in t]
        seen = set()
        for target, base in targets:
            if target in seen or re.match(r'[a-z]+:', target) or target.startswith('#') or re.search(r'[<>{}$]', target):
                continue
            seen.add(target)
            rep.count('links')
            clean = re.sub(r':\d+(-\d+)?$', '', unquote(target.split('#')[0])).rstrip('.,;')
            if not clean:
                continue
            if '*' in clean:
                found = any(root.glob(clean)) if base == root else any(base.glob(clean))
            else:
                found = (base/clean).exists() or (root/clean).exists()
            if found:
                continue
            where = f'{rel(root, doc)}:{line_of(doc, target)}'
            if clean.startswith(LOCAL_ONLY):
                rep.warn(where, f'{clean} is not on this machine (machine-local data)')
            else:
                rep.error(where, f'cited path does not exist: {clean}')


def line_of(doc, needle):
    for n, line in enumerate(doc.read_text().split('\n'), 1):
        if needle in line:
            return n
    return 1


# ---------------------------------------------------------------- check 3: cards and the queue

def check_cards(rep, root, cards, papers):
    depth = {f.get('key', p.stem): f for p, f, _ in papers}
    ids, ranks = {}, {}
    today = datetime.date.today()
    for path, f, body in cards:
        where = rel(root, path)
        rep.count('cards')
        if not f:
            rep.error(where, 'no front matter (the file must start with a `---` block of `key: value` lines)')
            continue
        status, kind = f.get('status', ''), f.get('kind', 'hypothesis')
        need = list(CARD_ALWAYS)
        beyond_idea = status in ('framed', 'running', 'closed', 'parked')
        if kind == 'hypothesis' and beyond_idea:
            need += CARD_FRAMED
        if kind == 'infrastructure' and beyond_idea:
            need += ['done_when', 'next']
        if kind == 'question':
            need += ['blocked_on', 'changes']
        if status == 'running':
            need += ['owner']
        if status == 'parked':
            need += ['blocked_on']
        if status == 'closed':
            need += ['outcome', 'result', 'learned'] + ([] if kind == 'question' else ['evidence'])
        missing = [k for k in IDEA_FIELDS if not f.get(k)]
        if missing:
            rep.warn(where, f'the ideas table in lab/{LOG_INDEX} needs {", ".join(f"`{k}`" for k in missing)}')
        if f.get('proposed_by') and f['proposed_by'] not in IDEA_FROM:
            rep.error(where, f'proposed_by `{f["proposed_by"]}` is not one of: {", ".join(IDEA_FROM)}')
        if kind not in KINDS:
            rep.error(where, f'kind `{kind}` is not one of: {", ".join(KINDS)}')
        if f.get('serves') and f['serves'] not in NEEDS:
            rep.error(where, f'serves `{f["serves"]}` is not one of: {", ".join(NEEDS)}')
        for key in need:
            if not f.get(key):
                rep.error(where, f'a card with status `{status or "?"}` needs `{key}`')
        if status not in STATUSES:
            rep.error(where, f'status `{status}` is not one of: {", ".join(STATUSES)}')
        if f.get('id'):
            if f['id'] in ids:
                rep.error(where, f'id {f["id"]} is also used by {ids[f["id"]]}')
            ids[f['id']] = where
            if not path.name.startswith(f['id']):
                rep.error(where, f'file name should start with the id {f["id"]}')
        if f.get('updated') and not as_date(f['updated']):
            rep.error(where, f'`updated` is not a date (YYYY-MM-DD): {f["updated"]}')
        if status != 'closed' and f.get('rank'):
            if not f['rank'].lstrip('-').isdigit():
                rep.error(where, f'`rank` must be a whole number: {f["rank"]}')
            elif f['rank'] in ranks:
                rep.warn(where, f'rank {f["rank"]} is shared with {ranks[f["rank"]]}')
            ranks[f['rank']] = where
        if status == 'closed' and f.get('outcome') and f['outcome'] not in OUTCOMES:
            rep.error(where, f'outcome `{f["outcome"]}` is not one of: {", ".join(OUTCOMES)}')
        if status == 'running' and as_date(f.get('updated')) and (today - as_date(f['updated'])).days > STALE_DAYS:
            rep.warn(where, f'running but not updated since {f["updated"]}: finish it, park it, or release it')
        if beyond_idea and kind != 'question':
            for section in (CARD_SECTIONS if kind == 'hypothesis' else ('Plan', 'Log')):
                if not re.search(rf'^##\s+{re.escape(section)}\b', body, re.M | re.I):
                    rep.error(where, f'missing section `## {section}`')
        if beyond_idea and kind == 'hypothesis':
            check_prior_art(rep, where, f, depth)
        if status == 'closed':
            for item in listed(f.get('evidence')):
                target = item.split('#')[0]
                if target and not (root/target).exists():
                    rep.error(where, f'evidence path does not exist: {target}')
    wanted = queue_text(cards)
    queue = root/'lab'/'QUEUE.md'
    if cards and (not queue.exists() or queue.read_text() != wanted):
        rep.error('lab/QUEUE.md', 'out of date with lab/cards/ (run `python lab/check.py --write`)')


def check_prior_art(rep, where, f, depth):
    value = f.get('prior_art', '')
    if not value:
        return
    if value.lower().startswith('none found'):
        if not re.search(r'\d{4}-\d{2}-\d{2}', value):
            rep.error(where, '`prior_art: none found` must give the search date, as `none found (searched YYYY-MM-DD)`')
        else:
            rep.warn(where, 'claims no prior art; that is the riskiest sentence on a card, so ask for a second search')
        return
    solid, unopened = 0, []
    for key in listed(value):
        if key not in depth:
            rep.error(where, f'prior_art `{key}` has no record in lab/papers/')
            continue
        paper = depth[key]
        if paper.get('depth') in ('abstract', 'read', 'reproduced') and str(paper.get('identity', '')).startswith('verified'):
            solid += 1
        else:
            unopened.append(key)
        if f.get('status') == 'closed' and f.get('outcome') == 'gain' and paper.get('depth') not in ('read', 'reproduced'):
            rep.error(where, f'a card closed as a gain compares against `{key}`, which is at depth `{paper.get("depth")}`; read it in full first')
    if not solid:
        rep.error(where, 'none of the prior art has a verified identity and at least its abstract read')
    elif unopened:
        rep.warn(where, f'prior art named but not opened yet: {", ".join(unopened)}')


def clip(text, limit=110):
    text = str(text or '').replace('|', '\\|').replace('\n', ' ').strip()
    return (text[:limit - 1].rstrip() + '…') if len(text) > limit else (text or '—')


def rank_key(item):
    _, f, _ = item
    rank = f.get('rank', '')
    return (int(rank) if rank.lstrip('-').isdigit() else 10**6, f.get('id', ''))


def queue_text(cards):
    live = sorted([c for c in cards if c[1].get('status') != 'closed'], key=rank_key)
    done = sorted([c for c in cards if c[1].get('status') == 'closed'], key=lambda c: c[1].get('id', ''))
    out = ['# Queue: what to test next', '',
           'Generated by `python lab/check.py --write` from `lab/cards/`. Edit the cards, never this file.',
           'How to pick, frame, run and close a card: [PROTOCOL.md](PROTOCOL.md).', '',
           '## Open, in rank order', '',
           '| Rank | Card | Thread | Status | Ceiling (or what it settles) | Prediction (or the open question) | Next step |', '|---:|---|---|---|---|---|---|']
    for path, f, _ in live:
        owner = f' ({clip(f["owner"], 30)})' if f.get('status') == 'running' and f.get('owner') else ''
        first = f.get('ceiling') or f.get('done_when') or f.get('changes')
        second = f.get('prediction') or f.get('blocked_on')
        out.append(f'| {clip(f.get("rank"))} | [{clip(f.get("id"))} {clip(f.get("title"), 70)}](cards/{path.name}) | {clip(f.get("thread"), 28)} '
                   f'| {clip(f.get("status"))}{owner} | {clip(first)} | {clip(second)} | {clip(f.get("next"))} |')
    if not live:
        out.append('| — | no open cards | | | | | |')
    out += ['', '## What the goal needs, and which open cards serve it', '', '| Need | Open cards |', '|---|---|']
    for key, text in NEEDS.items():
        serving = [f'{f.get("id")} ({f.get("status")})' for _, f, _ in live if f.get('serves') == key]
        out.append(f'| {text} | {", ".join(serving) or "**no card yet**"} |')
    out += ['', '## Closed (look here, and in the research log [LOG.md](LOG.md), before proposing an idea)', '',
            '| Card | Outcome | Predicted | Observed | What we learned | Evidence |', '|---|---|---|---|---|---|']
    for path, f, _ in done:
        out.append(f'| [{clip(f.get("id"))} {clip(f.get("title"), 70)}](cards/{path.name}) | {clip(f.get("outcome"))} '
                   f'| {clip(f.get("prediction"))} | {clip(f.get("result"), 160)} | {clip(f.get("learned"), 160)} | {clip(f.get("evidence"), 90)} |')
    if not done:
        out.append('| none yet | | | | | |')
    return '\n'.join(out) + '\n'


# ---------------------------------------------------------------- check 4: papers and citations

def check_papers(rep, root, papers, docs, cards=()):
    by_id = {}
    for path, f, body in papers:
        where = rel(root, path)
        rep.count('papers')
        if not f:
            rep.error(where, 'no front matter')
            continue
        for key in PAPER_ALWAYS:
            if not f.get(key):
                rep.error(where, f'a paper record needs `{key}`')
        if f.get('key') and f['key'] != path.stem:
            rep.error(where, f'key `{f["key"]}` must equal the file name `{path.stem}`')
        depth = f.get('depth', '')
        if depth not in DEPTHS:
            rep.error(where, f'depth `{depth}` is not one of: {", ".join(DEPTHS)}')
        identity = f.get('identity', 'unverified')
        if identity != 'unverified' and not re.fullmatch(r'verified \d{4}-\d{2}-\d{2}', identity):
            rep.error(where, f'identity must be `unverified` or `verified YYYY-MM-DD`, not `{identity}`')
        if depth in ('abstract', 'read', 'reproduced'):
            if not identity.startswith('verified'):
                rep.error(where, f'depth `{depth}` needs a verified identity (the page was opened and the title matched)')
            if not str(f.get('url', '')).startswith('http'):
                rep.error(where, f'depth `{depth}` needs the `url` that was opened')
            if not re.search(r'^##\s+Source log\b', body, re.M | re.I):
                rep.error(where, 'missing section `## Source log` (what was opened, and when)')
        if depth in ('read', 'reproduced') and not re.search(r'^##\s+Numbers\b', body, re.M | re.I):
            rep.error(where, f'depth `{depth}` needs a `## Numbers` section, each number with its table or section')
        for arxiv in ARXIV.findall(f.get('id', '')):
            if arxiv in by_id:
                rep.error(where, f'arXiv:{arxiv} is also recorded by {by_id[arxiv]}')
            by_id[arxiv] = where
    for doc in docs:
        if 'lab/papers' in rel(root, doc) or doc.name == 'LITERATURE.md':
            continue
        text = doc.read_text()
        for n, line in enumerate(text.split('\n'), 1):
            if 'arxiv' not in line.lower() and not re.search(r'\(\s*\d{4}\.\d{4,5}', line):
                continue
            for arxiv in ARXIV.findall(line):
                rep.count('citations')
                if arxiv not in by_id:
                    rep.error(f'{rel(root, doc)}:{n}', f'arXiv:{arxiv} is cited but has no record in lab/papers/')
    wanted = literature_text(papers, cards)
    index = root/'lab'/'LITERATURE.md'
    if papers and (not index.exists() or index.read_text() != wanted):
        rep.error('lab/LITERATURE.md', 'out of date with lab/papers/ (run `python lab/check.py --write`)')


def literature_text(papers, cards=()):
    used = {}
    for _, f, _ in cards:
        for key in listed(f.get('prior_art')):
            used.setdefault(key, []).append(f.get('id', '?'))
    groups = {}
    for path, f, _ in papers:
        topics = listed(f.get('bears_on')) or ['unsorted']
        groups.setdefault(topics[0], []).append((path, f))
    counts = {d: sum(1 for _, f, _ in papers if f.get('depth') == d) for d in DEPTHS}
    out = ['# Literature ledger', '',
           'Generated by `python lab/check.py --write` from `lab/papers/`. Edit the records, never this file.', '',
           '**Depth** says how much of the paper was actually opened, and decides what it may be used for:', '',
           '| Depth | Meaning | May be used to |', '|---|---|---|',
           '| listed | Named in a search result or another document. Nothing opened. | Be looked up. Nothing else. |',
           '| abstract | The abstract page was opened and the title matched. | Say the work exists and what it claims. |',
           '| read | The method and results were read from the full text, and a second reader confirmed each recorded number. The Source log says how far the reading got; long papers may be read only up to a cut. | Support a comparison or a baseline number. A statement of what the paper does not do holds only for the part read. |',
           '| reproduced | We ran it. | Serve as a measured baseline. |', '',
           f'Records: {len(papers)} ({", ".join(f"{counts[d]} {d}" for d in DEPTHS)}).', '']
    for topic in sorted(groups):
        out += [f'## {topic}', '', '| Paper | Id | Depth | Identity | Cards | Also bears on | What it does |', '|---|---|---|---|---|---|---|']
        order = {d: i for i, d in enumerate(reversed(DEPTHS))}
        for path, f in sorted(groups[topic], key=lambda item: (order.get(item[1].get('depth'), 9), item[1].get('key', ''))):
            also = ', '.join(listed(f.get('bears_on'))[1:])
            does = f.get('one_line') if f.get('depth') in ('abstract', 'read', 'reproduced') else 'not opened yet (the record holds the repo\'s unverified notes)'
            out.append(f'| [{clip(f.get("key"))}](papers/{path.name}): {clip(f.get("title"), 80)} | {clip(f.get("id"), 40)} '
                       f'| {clip(f.get("depth"))} | {clip(f.get("identity", "unverified"))} | {clip(", ".join(used.get(f.get("key"), [])), 30)} | {clip(also, 40)} | {clip(does, 200)} |')
        out.append('')
    return '\n'.join(out).rstrip('\n') + '\n'


# ---------------------------------------------------------------- check 5: research folders

def check_folders(rep, root, cards):
    cited = '\n'.join(f'{f.get("evidence", "")}\n{body}' for _, f, body in cards)
    for folder in sorted(p for p in (root/'research').glob('*') if p.is_dir() and not p.name.startswith(('_', '.'))):
        where = rel(root, folder)
        rep.count('folders')
        new = folder.name not in LEGACY
        readme = folder/'README.md'
        if not readme.exists():
            (rep.error if new else rep.warn)(where, 'no README.md')
            continue
        if not new:
            continue
        text = readme.read_text()
        for part in README_PARTS:
            if not re.search(rf'(^#+\s*{part}\b|\*\*{part}\b)', text, re.M | re.I):
                rep.error(f'{where}/README.md', f'missing `{part}` (as a heading or a bold lead-in)')
        if folder.name not in cited:
            rep.error(where, 'no card in lab/cards/ cites this folder: every experiment answers a card')


# ---------------------------------------------------------------- check: the research log

def log_entries(root):
    """[(file name, title, date, verdict, body)] for every entry in the three tier files."""
    out = []
    for name, _, _ in LOG_TIERS:
        path = root/'lab'/name
        if not path.exists():
            continue
        text = path.read_text()
        marks = list(ENTRY.finditer(text))
        for i, m in enumerate(marks):
            end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
            nxt = re.search(r'^## ', text[m.end():end], re.M)
            body = text[m.end():m.end() + nxt.start()] if nxt else text[m.end():end]
            out.append((name, m.group(1).strip(), m.group(2), m.group(3), body))
    return out


def ideas_text(cards):
    """The ideas table at the top of lab/LOG.md: one plain-words row per card."""
    def row(path, f, state):
        return (f'| [{clip(f.get("id"))}](cards/{path.name}) | {clip(f.get("idea") or f.get("title"), 100)} | {IDEA_FROM.get(f.get("proposed_by"), "not recorded")} '
                f'| {state} | {clip(f.get("so_far") or f.get("result"), 130)} | {clip(f.get("cost"), 60)} |')
    live = sorted([c for c in cards if c[1].get('status') != 'closed'], key=lambda c: (list(IDEA_OPEN).index(c[1]['status']) if c[1].get('status') in IDEA_OPEN else 9, rank_key(c)))
    done = sorted([c for c in cards if c[1].get('status') == 'closed'], key=lambda c: c[1].get('id', ''), reverse=True)
    top = '| # | Main idea | Whose idea | Status | Result so far | Cost of the next step |'
    out = ['## Ideas at a glance', '', f'{len(cards)} ideas: {len(live)} still open, {len(done)} resolved. One row per card in `lab/cards/`; the number opens the card.', '',
           '**Whose idea:** You = the owner. Claude = any Claude session. Both = the owner set the question and Claude proposed the method.', '',
           f'### Still open ({len(live)})', '', top, '|---|---|---|---|---|---|']
    out += [row(p, f, IDEA_OPEN.get(f.get('status'), clip(f.get('status')))) for p, f, _ in live]
    out += ['', f'### Resolved ({len(done)})', '', top, '|---|---|---|---|---|---|']
    out += [row(p, f, f'Resolved: {f.get("outcome", "")}') for p, f, _ in done]
    return out + ['']


def log_index_text(entries, cards=()):
    out = ['# Research log: what has been tried and what it showed', '',
           'Generated by `python3 lab/check.py --write` from the log files and the cards. Edit those, never this file.', '',
           'First the ideas: whose each was, what came of it, whether it is still open and what it costs to try.',
           'Below them, every experiment we ran.', ''] + ideas_text(cards) + ['## Every experiment', '',
           'Every experiment, report and result set in the repo has an entry. The entries are sorted by how much',
           'they matter now, not by date:', '']
    for name, title, how in LOG_TIERS:
        out.append(f'- [{name}]({name}): **{title}.** {how}')
    out += [f'- [{LOG_DATA}]({LOG_DATA}): **Saved data and documents.** What can be evaluated again without a run, and which old documents to leave alone.', '',
            'To find out whether something was tried: `grep -i -n -E "keyword|keyword" lab/LOG_*.md`.',
            'To add a result: copy the form of any entry into the file where it belongs, then run `python3 lab/check.py --write`.',
            f'Numbers tied to a file cell are listed per entry in `{LOG_CHECKS}` and tested by the checker; other numbers come from the README named under Where.', '']
    for name, title, _ in LOG_TIERS:
        mine = [e for e in entries if e[0] == name]
        out += [f'### {title} ({len(mine)} entries, in [{name}]({name}))', '', '| Result | Date | Verdict | Takeaway |', '|---|---|---|---|']
        for _, heading, date, verdict, body in mine:
            m = re.search(r'^- \*\*Takeaway:\*\*\s*(.+)$', body, re.M)
            out.append(f'| {clip(heading, 90)} | {date} | {verdict} | {clip(m.group(1) if m else "", 150)} |')
        out.append('')
    return '\n'.join(out).rstrip('\n') + '\n'


def check_log(rep, root, cards):
    lab = root/'lab'
    present = [name for name, _, _ in LOG_TIERS if (lab/name).exists()]
    if not present:
        return
    entries = log_entries(root)
    rep.count('log entries', len(entries))
    for name in present:
        text = (lab/name).read_text()
        for n, line in enumerate(text.split('\n'), 1):
            if line.startswith('### ') and not ENTRY.match(line):
                rep.error(f'lab/{name}:{n}', 'an entry heading must read `### Title (YYYY-MM-DD, positive|negative|mixed|infrastructure)`')
    for name, title, _, _, body in entries:
        for part in ENTRY_PARTS:
            if not re.search(rf'^- \*\*{part}:\*\*\s*\S', body, re.M):
                rep.error(f'lab/{name}', f'entry "{clip(title, 60)}" has no `- **{part}:**` line')
    everything = '\n'.join((lab/n).read_text() for n in present + [LOG_DATA] if (lab/n).exists())
    wanted = []                                        # (what it is, the name that must appear somewhere in the log)
    wanted += [('research folder', f'research/{d.name}') for d in sorted((root/'research').glob('*')) if d.is_dir() and not d.name.startswith(('_', '.'))]
    wanted += [('experiment', str(d.relative_to(root))) for d in sorted(root.glob('research2/*/experiments/*')) if d.is_dir()]
    wanted += [('report', f'deliverables/{d.name}') for d in sorted((root/'deliverables').glob('*')) if not d.name.startswith('.')] if (root/'deliverables').is_dir() else []
    wanted += [('document', f'docs/{d.name}') for d in sorted((root/'docs').glob('*')) if not d.name.startswith('.')] if (root/'docs').is_dir() else []
    ledger = root/'deliverables'/'research_map_20261027'/'experiment_ledger.md'
    if ledger.exists():
        wanted += [('experiment family', fid) for fid in sorted(set(re.findall(r'^## (E\d{2})\.', ledger.read_text(), re.M)))]
    wanted += [('closed card', f.get('id', '')) for _, f, _ in cards if f.get('status') == 'closed' and f.get('id')]
    for what, name in wanted:
        if not re.search(rf'(?<![\w/]){re.escape(name)}(?![\w])', everything):
            rep.error('lab/LOG', f'{what} `{name}` has no entry in the research log')
    loose = []
    for folder in ('run_logs', 'voyager_out'):
        base = root/folder
        if base.is_dir():
            import fnmatch
            patterns = set(re.findall(rf'{folder}/([\w.*\-]+)', everything))
            loose += [f'{folder}/{d.name}' for d in sorted(base.glob('*')) if not d.name.startswith('.') and not any(fnmatch.fnmatch(d.name, pat) for pat in patterns)]
    if loose:
        rep.warn(f'lab/{LOG_DATA}', f'{len(loose)} saved result sets are not described: {", ".join(loose[:8])}{" ..." if len(loose) > 8 else ""}')
    side = lab/LOG_CHECKS                               # check lines for log entries live beside the log, not in it
    if side.exists():
        bodies = {title: body for _, title, _, _, body in entries}
        title, names = None, {}
        for n, raw in enumerate(side.read_text().split('\n'), 1):
            head = re.fullmatch(r'\[(.+)\]', raw.strip())
            if head:
                title, names = head.group(1), {}
                if title not in bodies:
                    rep.error(f'lab/{LOG_CHECKS}:{n}', f'check lines for an entry that is not in the log: "{clip(title, 70)}"')
                    title = None
            elif title and raw.strip():
                check_one(rep, root, f'lab/{LOG_CHECKS}:{n}', raw, bodies[title], names)
    index = lab/LOG_INDEX
    if not index.exists() or index.read_text() != log_index_text(entries, cards):
        rep.error(f'lab/{LOG_INDEX}', 'out of date with the log files (run `python3 lab/check.py --write`)')
    first = lab/LOG_TIERS[0][0]
    if first.exists() and first.stat().st_size > LOG_1_LIMIT:
        rep.warn(f'lab/{LOG_TIERS[0][0]}', f'{first.stat().st_size} bytes; move entries that no longer drive work to {LOG_TIERS[1][0]}')


# ---------------------------------------------------------------- check 6: stray documents and retired numbers

def check_strays(rep, root, docs):
    for path in sorted(root.glob('*.md')):
        if path.name not in ROOT_DOCS:
            rep.error(path.name, 'a new top-level document. Results go in a research folder, state goes on a card, beliefs go in CLAIMS.md')
    for path in sorted((root/'lab').glob('*.md')):
        if path.name not in LAB_DOCS:
            rep.error(f'lab/{path.name}', 'a new document in lab/. State lives on cards and in paper records, not in summaries')
    for doc in docs:
        name = rel(root, doc)
        if name in ('CLAIMS.md', 'lab/LITERATURE.md', f'lab/{LOG_TIERS[2][0]}', f'lab/{LOG_DATA}') or name.startswith('lab/papers/'):
            continue
        for n, line in enumerate(doc.read_text().split('\n'), 1):
            for pattern, why in SUPERSEDED:
                if re.search(pattern, line):
                    rep.error(f'{name}:{n}', f'retired number: {why} (CLAIMS.md section E)')


def check_coverage(rep, root, docs):
    """The checker only tests numbers that have a check line.  Say plainly where there is none."""
    claims = root/'CLAIMS.md'
    if claims.exists():
        parts = re.split(r'^### (A\d+)\.', claims.read_text(), flags=re.M)
        bare = [parts[i] for i in range(1, len(parts) - 1, 2) if '<!-- checks' not in parts[i + 1].split('\n## ')[0]]
        if bare:
            rep.warn('CLAIMS.md', f'no machine check yet for sections {", ".join(bare)}: their numbers are not verified by this script')
    for doc in docs:
        name = rel(root, doc)
        if name.startswith('research/') and '<!-- checks' not in doc.read_text():
            rep.error(name, 'a new README needs a `<!-- checks -->` block that ties its headline numbers to the result files')


# ---------------------------------------------------------------- check 7: size

def check_size(rep, root):
    for name, limit in SIZE_LIMITS.items():
        path = root/name
        if path.exists():
            lines = path.read_text().count('\n') + 1
            if lines > limit:
                rep.warn(name, f'{lines} lines; keep it under {limit} (move detail into a record or a skill)')


# ---------------------------------------------------------------- driver

def ledger_docs(root):
    docs = [root/'CLAIMS.md', root/'CLAUDE.md', root/'AGENTS.md']
    lab = root/'lab'
    docs += sorted(lab.glob('*.md')) + sorted((lab/'cards').glob('*.md')) + sorted((lab/'papers').glob('*.md'))
    docs += sorted((root/'.claude').glob('skills/*/SKILL.md'))
    for folder in sorted((root/'research').glob('*')):
        if folder.is_dir() and folder.name not in LEGACY and (folder/'README.md').exists():
            docs.append(folder/'README.md')
    return [d for d in docs if d.is_file()]


def number_docs(root):
    return ledger_docs(root) + [p for p in sorted((root/'research').glob('*/README.md')) if p not in ledger_docs(root)]


def write_indexes(root, cards, papers):
    changed = []
    outputs = [(root/'lab'/'QUEUE.md', queue_text(cards)), (root/'lab'/'LITERATURE.md', literature_text(papers, cards))]
    if any((root/'lab'/name).exists() for name, _, _ in LOG_TIERS):
        outputs.append((root/'lab'/LOG_INDEX, log_index_text(log_entries(root), cards)))
    for path, text in outputs:
        if not path.exists() or path.read_text() != text:
            path.write_text(text)
            changed.append(rel(root, path))
    return changed


def run(root):
    rep = Report()
    cards, papers = records(root/'lab'/'cards'), records(root/'lab'/'papers')
    docs = ledger_docs(root)
    check_numbers(rep, root, number_docs(root))
    check_links(rep, root, docs)
    check_cards(rep, root, cards, papers)
    check_papers(rep, root, papers, docs, cards)
    check_folders(rep, root, cards)
    check_log(rep, root, cards)
    check_strays(rep, root, docs)
    check_coverage(rep, root, docs)
    check_size(rep, root)
    return rep, cards, papers


def brief(rep, cards):
    live = sorted([c for c in cards if c[1].get('status') != 'closed'], key=rank_key)
    running = [f for _, f, _ in live if f.get('status') == 'running']
    waiting = [f for _, f, _ in live if f.get('status') in ('framed', 'idea')]
    lines = [f'research loop: {len(rep.errors)} errors, {len(rep.warnings)} warnings (python3 lab/check.py for detail)',
             '  yardstick  NF4 at 32 GB/s; baseline DFlash + DDTree, 24 rows, scored again on your own prompts (lab/PROTOCOL.md section 3)']
    for f in running:
        lines.append(f'  running    {f.get("id")} {f.get("title")} [{f.get("owner", "?")}, updated {f.get("updated", "?")}]')
    for f in waiting[:3]:
        lines.append(f'  next       {f.get("id")} {clip(f.get("title"), 80)} [{f.get("status")}] -> {clip(f.get("next", "frame it with /frame"), 110)}')
    for f in [f for _, f, _ in live if f.get('status') == 'parked'][:4]:
        lines.append(f'  waiting on a person  {f.get("id")}: {clip(f.get("blocked_on"), 150)}')
    missing = [text for key, text in NEEDS.items() if not any(f.get('serves') == key for _, f, _ in live)]
    if missing:
        lines.append('  no card yet for: ' + '; '.join(missing))
    if not live:
        lines.append('  no open cards: propose one with /frame')
    return '\n'.join(lines)


def try_line(root, line):
    """Evaluate one check line outside any document: prints OK or what is wrong.  For writing check lines."""
    line, tolerance = line.strip(), None
    m = re.fullmatch(r'(.*\S)\s+~\s*([0-9.eE+-]+)', line)
    if m:
        line, tolerance = m.group(1), float(m.group(2))
    m = CHECK.match(line)
    if not m:
        print('CANNOT PARSE. Form: VALUE = path :: selector   (see the top of lab/check.py)')
        return 1
    if m['source'].strip() == 'calc':
        print('calc lines use names bound earlier in a document; test their inputs one by one')
        return 1
    try:
        found = evidence(root, m['source'].strip(), m['sel'], {})
    except (Lookup, ValueError, ZeroDivisionError, KeyError, TypeError, OSError, csv.Error) as exc:
        print(f'FAIL: {exc}')
        return 1
    shown = written(m['value'])
    if isinstance(found, tuple):
        ok = bool(shown) and appears(shown[2], found[1])
        print('OK: the literal is in the file and contains the value' if ok else f'FAIL: the quoted text does not contain {m["value"]}')
        return 0 if ok else 1
    if not isinstance(found, float) or shown is None:
        ok = str(found).strip() == m['value']
        print(f'{"OK" if ok else "FAIL"}: the file gives {found!r}')
        return 0 if ok else 1
    limit = tolerance if tolerance is not None else 0.5 * 10.0 ** -shown[1]
    ok = abs(found - shown[0]) <= limit * (1 + 1e-9) + 1e-12
    print(f'{"OK" if ok else "FAIL"}: the file gives {found:.6g}; the line says {m["value"]}')
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description='Mechanical checks for the research loop.')
    ap.add_argument('--write', action='store_true', help='regenerate lab/QUEUE.md and lab/LITERATURE.md first')
    ap.add_argument('--brief', action='store_true', help='short status for the start of a session')
    ap.add_argument('--try', dest='try_line', metavar='LINE', help='evaluate one check line and print what the file gives, e.g. --try \'3.36x = a.csv :: where k=v -> col\'')
    ap.add_argument('--root', default=str(ROOT), help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()
    if args.try_line:
        return try_line(root, args.try_line)
    if args.write:
        for path in write_indexes(root, records(root/'lab'/'cards'), records(root/'lab'/'papers')):
            print(f'wrote {path}')
    rep, cards, _ = run(root)
    if args.brief:
        print(brief(rep, cards))
        return 1 if rep.errors else 0
    for message in rep.warnings:
        print(f'warning  {message}')
    for message in rep.errors:
        print(f'ERROR    {message}')
    checked = ', '.join(f'{n} {what}' for what, n in rep.counts.items())
    print(f'{"FAILED" if rep.errors else "ok"}: {len(rep.errors)} errors, {len(rep.warnings)} warnings ({checked})')
    return 1 if rep.errors else 0


if __name__ == '__main__':
    sys.exit(main())
