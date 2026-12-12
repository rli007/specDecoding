#!/usr/bin/env python3
"""One place that prices a speculative-decoding round on the accelerator model.  Standard library only.

Every new study prices through this module, so two sessions cannot price the same method differently.
It reads the Voyager compile summaries in research/fig2_sphinx_calibrated_20261103/ and
research/family_sweep_20261209/ directly (no snapshot tables) and keys them by the hardware and model fields
inside each summary, never by folder name.  Other array heights, models and hardware knobs were added on
2026-12-09 with the owner's OK (card H31); a basis that names none of them means what it always did.

    import pathlib, sys
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]/'lab'))     # from research/<study>/<script>.py
    import price

    b = price.REFERENCE                       # NF4, 32 GB/s, 64x64 array: the balanced reference system
    price.plain_ms(b)                         # one ordinary decode step
    price.verify_ms(b, 24)                    # (ms, note) for one target pass over 24 rows
    price.dflash_draft_ms(b, block=13)        # one DFlash block pass
    price.eagle_draft_ms(b, depth=5, width=10)
    price.round_price(b, tokens_per_round=4.425, rows=24, draft_ms=price.dflash_draft_ms(b)[0])

    python lab/price.py            self-test against research/sphinx_vllm_methods_20261113/sphinx_numbers.csv
    python lab/price.py --table    the plain step and the baseline decoder on every compiled basis
    python lab/price.py --basis nf4 32 --rows 24 --tokens 4.425 --block 13

Rules.  Each one exists because a script in this repo once did otherwise and produced a wrong number.

  1. Plain decoding is the 1-row compile.  Verification uses compiles of 2 rows or more.  The two run on
     different units, so a price is NEVER interpolated between 1 row and 2 rows (compiled 2 rows at NF4,
     64 GB/s: 132.12 ms; a straight line from 1 row gives 81.57 ms).
  2. A row count between two compiles is priced on the straight line between them and says so in its note.
     Above the largest compile there is no price (None).  Below the smallest compile of 2 or more rows the
     price is that compile's, flagged as an upper bound.
  3. Drafter passes are priced only where compiled on that basis.  The one stated exception is the EAGLE-3
     frontier width: an uncompiled width is priced at the next compiled width above it, flagged.
  4. Tokens per round already include the root or correction token.  Do not add it again.
  5. speedup = tokens per round x plain ms / (verify ms + draft ms), against plain decoding at the SAME
     precision and bandwidth.  Tokens per round are pooled (total tokens / total rounds).
  6. Costs leave out the controller, tree construction, KV commit and gather, prefill and host time
     (CLAIMS.md B3).  A method that adds such work must charge it in `extra_ms`.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
FIG2 = ROOT/'research'/'fig2_sphinx_calibrated_20261103'
RUN_FOLDERS = (FIG2/'runs', FIG2/'runs_bw32', FIG2/'runs_feed2', ROOT/'research'/'family_sweep_20261209'/'runs')
SPHINX_NUMBERS = ROOT/'research'/'sphinx_vllm_methods_20261113'/'sphinx_numbers.csv'
DFLASH_NAME = re.compile(r'^dflash_block_(\w+?)_b(\d+)_c(\d+)$')        # excludes vocabulary-capped variants
COMPILER = 'db08440'
LLAMA = 'meta-llama/Llama-3.1-8B-Instruct'
VOCABULARY = {LLAMA: 128256}                   # full output vocabulary of a target; 151,936 for every Qwen3
HIDDEN = {LLAMA: 4096, 'Qwen/Qwen3-8B': 4096, 'Qwen/Qwen3-4B': 2560}    # a drafter compile must match its target
SCRATCHPAD = 2*2**20


class Basis(NamedTuple):
    precision: str            # nf4 (= NF4 weights, INT6 activations), bf16, int8, w4a16, nvfp4
    gbps: float               # DRAM bandwidth, GB/s
    cols: int = 64            # array columns: weights loaded per cycle
    bank: int = 128           # weight port width in bytes: 128 as built, 256 is the hypothetical 2x feed
    pe_rows: int = 64         # array rows: tree rows one loaded block of weights can serve
    model: str = LLAMA        # target checkpoint
    variant: str = ''         # any other hardware field that differs from Sphinx, spelled out (variant_of)

    @property
    def label(self):
        text = f'{self.precision.upper()}, {self.gbps:g} GB/s'
        if self.model != LLAMA:
            text = f'{self.model.split("/")[-1]}, {text}'
        sized = (self.pe_rows, self.cols) != (64, 64)
        if sized:
            text += f', {self.pe_rows}x{self.cols} array'
        scaled_port = sized and self.pe_rows == self.cols and self.bank == 2*self.cols   # a square array scales its port
        if self.bank != 128 and not scaled_port:
            text += f', {self.bank} B weight port'
        if self.variant:
            text += f', {self.variant}'
        return text + (' (hypothetical hardware)' if sized or self.bank != 128 or self.variant else '')


def variant_of(hw):
    """Name the hardware fields that differ from Sphinx and that no other Basis field holds.

    The matrix-vector unit is 2 lanes per array column on every basis; the vector unit is 2 per column on a square
    array and 128 lanes on the widened 64-row arrays.
    """
    rows, cols, out = int(hw['pe_array_size'][0]), int(hw['pe_array_size'][1]), []
    if hw.get('scratchpad_size', SCRATCHPAD) != SCRATCHPAD:
        out.append(f'{hw["scratchpad_size"]/2**20:g} MiB scratchpad')
    if hw.get('matrix_vector_unit_width', 2*cols) != 2*cols:
        out.append(f'{hw["matrix_vector_unit_width"]}-lane MVU')
    if hw.get('vector_unit_width', 128) != (2*cols if rows == cols else 128):
        out.append(f'{hw["vector_unit_width"]}-lane vector unit')
    return ', '.join(out)


PARTS = {}                                     # {basis: {rows: (one decoder layer ms, everything outside the layers ms)}}
LAYERS = 32

REFERENCE = Basis('nf4', 32.0)                 # balanced: memory delivers exactly the 64 weights per cycle the array loads
ABOVE_BALANCE = Basis('nf4', 64.0)
FULL_PRECISION = Basis('bf16', 64.0)
FEED2 = Basis('nf4', 64.0, bank=256)


@lru_cache(maxsize=1)
def costs():
    """({basis: {rows: ms}}, {basis: {(block, carry): ms}}, {basis: {(kind, width): ms}}, [conflict notes])."""
    target, dflash, eagle, conflicts = {}, {}, {}, []
    PARTS.clear()

    def put(table, basis, key, ms, where):
        old = table.setdefault(basis, {}).get(key)
        if old is not None and abs(old - ms) > 1e-6 * max(old, ms):
            conflicts.append(f'{basis.label} {key}: {old} vs {ms} ({where})')
        table[basis][key] = ms

    for base in RUN_FOLDERS:
        if not base.is_dir():
            continue
        for run in sorted(base.iterdir()):
            summary = run/'summary.json'
            if not summary.exists():
                continue
            js = json.loads(summary.read_text())
            hw = js.get('hardware', {})
            if js.get('status') != 'complete' or not js.get('compiler_commit', '').startswith(COMPILER):
                continue
            array = hw.get('pe_array_size', [0, 0])
            kind = js.get('kind')
            model = js.get('model') or LLAMA                  # drafter summaries named no target before 2026-12-09
            basis = Basis(js.get('precision', ''), float(hw.get('dram_bandwidth', 0)), int(array[1]), int(hw.get('bank_width', 0)),
                          int(array[0]), model, variant_of(hw))
            if js.get('hidden', HIDDEN.get(model)) != HIDDEN.get(model):
                conflicts.append(f'{run.name}: hidden size {js["hidden"]} does not match its target {model}')
                continue
            if kind == 'target' and js.get('probe_layers') == 1:
                put(target, basis, int(js['tokens']), float(js['extrapolated_full_model_ms']), run.name)
                PARTS.setdefault(basis, {})[int(js['tokens'])] = (float(js['decoder_layer_ms']), float(js['rest_ms']))
            elif kind == 'dflash_block' and (DFLASH_NAME.match(run.name) if base.parent == FIG2
                                             else js['draft_vocab'] == VOCABULARY.get(model, 151936)):
                put(dflash, basis, (int(js['block']), int(js['carry'])), float(js['latency_ms']), run.name)
            elif kind in ('eagle3_frontier', 'eagle3_carry'):
                put(eagle, basis, (kind, int(js['tokens'])), float(js['latency_ms']), run.name)
    return target, dflash, eagle, conflicts


def bases():
    return sorted(costs()[0], key=lambda b: (b.precision, b.gbps, b.cols, b.bank))


def compiled_rows(basis):
    return sorted(costs()[0].get(basis, {}))


def plain_ms(basis):
    table = costs()[0].get(basis, {})
    if 1 not in table:
        raise KeyError(f'no 1-row (plain decode) compile for {basis.label}')
    return table[1]


def verify_ms(basis, rows):
    """(ms, note) for one target pass over `rows` rows; (None, 'missing') when there is no honest price."""
    if rows < 2:
        raise ValueError('a 1-row pass is plain decoding; use plain_ms()')
    table = {n: ms for n, ms in costs()[0].get(basis, {}).items() if n >= 2}
    if rows in table:
        return table[rows], 'compiled'
    below, above = [n for n in table if n < rows], [n for n in table if n > rows]
    if below and above:
        a, b = max(below), min(above)
        return table[a] + (table[b] - table[a]) * (rows - a) / (b - a), f'interpolated {a}-{b} rows'
    if above:
        return table[min(above)], f'upper bound: priced at {min(above)} rows'
    return None, 'missing: above the largest compile'


def partial_pass_ms(basis, rows, layers, head=True):
    """(ms, note) for a target pass over `rows` rows that runs only `layers` of the 32 decoder layers (36 on Qwen3).

    One compiled layer is scaled, as the full-model figure is.  `head=True` adds everything outside the layers
    (embedding, final norm, the 128k-entry output head); pass False for a pass that reads no logits.
    Same rule as verify_ms: rows of 2 or more only, straight line between compiled sizes, no price outside them.
    """
    if rows < 2:
        raise ValueError('partial passes are priced for 2 rows or more')
    costs()
    table = {n: v for n, v in PARTS.get(basis, {}).items() if n >= 2}
    if rows in table:
        layer, rest, note = *table[rows], 'compiled'
    else:
        below, above = [n for n in table if n < rows], [n for n in table if n > rows]
        if not (below and above):
            return None, 'missing: outside the compiled sizes'
        a, b = max(below), min(above)
        w = (rows - a) / (b - a)
        layer, rest = table[a][0] + (table[b][0] - table[a][0]) * w, table[a][1] + (table[b][1] - table[a][1]) * w
        note = f'interpolated {a}-{b} rows'
    return layers * layer + (rest if head else 0.0), note


def dflash_draft_ms(basis, block=13, carry=5):
    """(ms, note) for one DFlash block pass (drafter layers, shared head, log-softmax)."""
    ms = costs()[1].get(basis, {}).get((block, carry))
    return (ms, 'compiled') if ms is not None else (None, f'missing: no DFlash block {block}, carry {carry} compile on {basis.label}')


HELPER_MODEL = 'meta-llama/Llama-3.2-1B'
HELPER_RUNS = ROOT/'research'/'tree_picker_20261209'/'compiles'       # the 1B helper of card H39, compiled 2026-12-10


def _same_hardware(js, basis):
    hw = js.get('hardware', {})
    array = hw.get('pe_array_size', [0, 0])
    return (js.get('precision'), float(hw.get('dram_bandwidth', 0)), int(array[1]), int(hw.get('bank_width', 0)), int(array[0]),
            variant_of(hw)) == (basis.precision, basis.gbps, basis.cols, basis.bank, basis.pe_rows, basis.variant)


@lru_cache(maxsize=None)
def _helper_tables(basis):
    """({(rows, cache slots): ms} for the compiled 1B helper passes, ms per row of a vocabulary log-softmax or None)."""
    passes, per_row = {}, None
    if HELPER_RUNS.is_dir():
        for run in sorted(HELPER_RUNS.iterdir()):
            js = json.loads((run/'summary.json').read_text()) if (run/'summary.json').exists() else {}
            if (js.get('status') == 'complete' and js.get('compiler_commit', '').startswith(COMPILER) and js.get('kind') == 'draft'
                    and js.get('model') == HELPER_MODEL and js.get('probe_layers') == 1 and _same_hardware(js, basis)):
                passes[int(js['tokens']), int(js['cache_slots'])] = float(js['extrapolated_full_model_ms'])
    for base in RUN_FOLDERS:                              # the log-softmax kernel of the DFlash block compile on this basis
        for run in sorted(base.iterdir()) if base.is_dir() else ():
            js = json.loads((run/'summary.json').read_text()) if (run/'summary.json').exists() else {}
            if (js.get('status') == 'complete' and js.get('kind') == 'dflash_block' and DFLASH_NAME.match(run.name) and _same_hardware(js, basis)
                    and (int(js['block']), int(js['carry'])) == (13, 5) and (run/'operations.json').exists()):
                span = [k['span'] for k in json.loads((run/'operations.json').read_text())['kernels'] if k['kernel'] == 'log_softmax']
                if len(span) == 1:
                    per_row = span[0]*float(js['latency_ms'])/float(js['total_cycles'])/int(js['head_rows'])
    return passes, per_row


def helper_ms(basis, rows=64, cache_slots=256, log_softmax=True):
    """(ms, note) for one pass of the 1B helper that ranks a tree's guesses (card H39): Llama-3.2-1B over `rows` rows
    with a static cache of `cache_slots`.

    Rule 3 applies: priced only where compiled, with no line between row counts or cache sizes.  A 256-slot cache is a
    128-token prefix plus one window for the rows; 2,048 slots is the cache every other price here uses.  The 1B's
    compiles hold no log-softmax over the vocabulary, which a ranker needs on every row; `log_softmax=True` adds it at
    the per-row price of the DFlash block's compiled kernel on the same basis, and the note says so.  Not included
    (rule 6): the search for the helper's own top tokens, and rows to catch up on accepted tokens it never read.
    """
    passes, per_row = _helper_tables(basis)
    ms = passes.get((rows, cache_slots))
    if ms is None:
        return None, f'missing: no 1B helper compile at {rows} rows and {cache_slots} cache slots on {basis.label}'
    if not log_softmax:
        return ms, 'compiled'
    if per_row is None:
        return None, f'missing: no compiled log-softmax kernel on {basis.label}'
    return ms + rows*per_row, 'compiled pass; log-softmax borrowed per row from the DFlash block compile'


def eagle_draft_ms(basis, depth, width):
    """(ms, note) for one EAGLE-3 round of drafting: depth x frontier(width) + carry(4).  Depth d drafts d+1 tokens."""
    table = costs()[2].get(basis, {})
    carry = table.get(('eagle3_carry', 4))
    widths = sorted(w for kind, w in table if kind == 'eagle3_frontier')
    if carry is None or not widths:
        return None, f'missing: no EAGLE-3 drafter compile on {basis.label}'
    if width in widths:
        frontier, note = table[('eagle3_frontier', width)], 'compiled'
    else:
        wider = [w for w in widths if w > width]
        if not wider:
            return None, f'missing: no frontier compile at or above width {width}'
        frontier, note = table[('eagle3_frontier', min(wider))], f'upper bound: frontier priced at width {min(wider)}'
    return depth * frontier + carry, note


def round_price(basis, tokens_per_round, rows, draft_ms, extra_ms=0.0):
    """Price one speculative round.  `extra_ms` is any added work per round (a scorer, a second pass, KV work)."""
    plain = plain_ms(basis)
    verify, note = verify_ms(basis, rows)
    if verify is None or draft_ms is None:
        return {'basis': basis.label, 'rows': rows, 'speedup': None, 'note': note if verify is None else 'missing draft cost'}
    round_ms = verify + draft_ms + extra_ms
    return {
        'basis': basis.label, 'rows': rows, 'tokens_per_round': tokens_per_round,
        'plain_ms': plain, 'verify_ms': verify, 'draft_ms': draft_ms, 'extra_ms': extra_ms, 'round_ms': round_ms,
        'tokens_per_s': 1000.0 * tokens_per_round / round_ms, 'plain_tokens_per_s': 1000.0 / plain,
        'speedup': tokens_per_round * plain / round_ms, 'break_even_tokens': round_ms / plain,
        'verify_over_plain': verify / plain, 'note': note,
        'tier': 'projection (Voyager ' + COMPILER + ', one layer scaled, 1024-token prefix); acceptance tier is the caller\'s',
    }


def needed_tokens(basis, rows, draft_ms, gain, baseline_tokens_per_s, extra_ms=0.0):
    """Tokens per round a method must commit to beat `baseline_tokens_per_s` by the factor `gain` (1.2 = +20%)."""
    verify, _ = verify_ms(basis, rows)
    if verify is None or draft_ms is None:
        return None
    return gain * baseline_tokens_per_s * (verify + draft_ms + extra_ms) / 1000.0


# ---------------------------------------------------------------- self-test against the published table

CSV_BASIS = {
    'BF16, 64 GB/s': Basis('bf16', 64.0), 'BF16, 32 GB/s': Basis('bf16', 32.0),
    'INT8, 64 GB/s': Basis('int8', 64.0), 'INT8, 32 GB/s': Basis('int8', 32.0),
    'NF4, 64 GB/s': Basis('nf4', 64.0), 'NF4, 32 GB/s': Basis('nf4', 32.0),
    'NF4, 64 GB/s, 2x feed*': FEED2,
}


def self_test(verbose=False):
    """Re-price every greedy row of sphinx_numbers.csv and compare.  Returns (rows checked, [failures])."""
    failures, checked = [], 0
    with SPHINX_NUMBERS.open(newline='') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        basis = CSV_BASIS.get(row['basis'])
        method, config = row['method'], row['config']
        if basis is None or method not in ('DFlash + DDTree', 'DFlash chain', 'EAGLE-3 greedy'):
            continue
        n = int(row['verify_rows'])
        if method.startswith('DFlash'):
            block = int(re.search(r'block (\d+)', config).group(1))
            draft, _ = dflash_draft_ms(basis, block)
        else:
            m = re.search(r'd(\d+)/K(\d+)', config)
            draft, _ = eagle_draft_ms(basis, int(m.group(1)), int(m.group(2)))
        got = round_price(basis, float(row['tokens_per_step']), n, draft)
        checked += 1
        if got['speedup'] is None:
            failures.append(f'{row["basis"]} | {method} | {config}: no price here ({got["note"]}); the table has {row["speedup"]}')
            continue
        for name, mine, theirs in (('verify_ms', got['verify_ms'], float(row['verify_ms'])),
                                   ('step_ms', got['round_ms'], float(row['step_ms'])),
                                   ('speedup', got['speedup'], float(row['speedup']))):
            if abs(mine - theirs) > 1e-3 * max(1.0, abs(theirs)):
                failures.append(f'{row["basis"]} | {method} | {config}: {name} {mine:.4f} here, {theirs:.4f} in the table ({got["note"]})')
        if verbose and row['chosen'] == 'True':
            print(f'  {row["basis"]:26s} {method:16s} {config:20s} {got["speedup"]:.3f}x  {got["tokens_per_s"]:.2f} tok/s  [{got["note"]}]')
    return checked, failures


def table():
    lines = ['| Basis | Plain ms | Plain tok/s | Verify 24 rows | Verify 64 rows | DFlash block 13 | Compiled row counts |', '|---|---:|---:|---:|---:|---:|---|']
    for b in bases():
        if 1 not in costs()[0][b]:
            continue
        v24, v64, d = verify_ms(b, 24)[0], verify_ms(b, 64)[0], dflash_draft_ms(b)[0]
        show = lambda x: f'{x:.2f}' if x is not None else '—'
        lines.append(f'| {b.label} | {plain_ms(b):.2f} | {1000 / plain_ms(b):.2f} | {show(v24)} | {show(v64)} | {show(d)} | {", ".join(map(str, compiled_rows(b)))} |')
    return '\n'.join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description='Price a speculative-decoding round on the accelerator model.')
    ap.add_argument('--table', action='store_true', help='print every compiled basis')
    ap.add_argument('--basis', nargs=2, metavar=('PRECISION', 'GBPS'), help='for example: nf4 32')
    ap.add_argument('--cols', type=int, default=64)
    ap.add_argument('--bank', type=int, default=128)
    ap.add_argument('--rows', type=int)
    ap.add_argument('--tokens', type=float, help='tokens per round, root included')
    ap.add_argument('--block', type=int, help='DFlash block length (prices the drafter)')
    ap.add_argument('--eagle', nargs=2, type=int, metavar=('DEPTH', 'WIDTH'))
    ap.add_argument('--draft-ms', type=float)
    ap.add_argument('--extra-ms', type=float, default=0.0)
    ap.add_argument('--verbose', action='store_true')
    args = ap.parse_args(argv)
    if args.table:
        print(table())
        return 0
    if args.basis:
        basis = Basis(args.basis[0].lower(), float(args.basis[1]), args.cols, args.bank)
        if args.block:
            draft, dnote = dflash_draft_ms(basis, args.block)
        elif args.eagle:
            draft, dnote = eagle_draft_ms(basis, *args.eagle)
        else:
            draft, dnote = args.draft_ms, 'given'
        result = round_price(basis, args.tokens, args.rows, draft, args.extra_ms)
        result['draft_note'] = dnote
        for key, value in result.items():
            print(f'{key:20s} {value:.4f}' if isinstance(value, float) else f'{key:20s} {value}')
        return 0
    checked, failures = self_test(args.verbose)
    for conflict in costs()[3]:
        failures.append(f'two compiles disagree: {conflict}')
    for basis in (REFERENCE, ABOVE_BALANCE, FULL_PRECISION):          # 32 layers plus the head is the full pass
        for rows in (2, 24, 64):
            whole, part = verify_ms(basis, rows)[0], partial_pass_ms(basis, rows, LAYERS)[0]
            checked += 1
            if whole is None or part is None or abs(whole - part) > 1e-3 * whole:
                failures.append(f'{basis.label}, {rows} rows: 32 layers plus head gives {part}, the full pass is {whole}')
    for failure in failures:
        print(f'FAIL  {failure}')
    print(f'{"FAILED" if failures else "ok"}: re-priced {checked} rows of sphinx_numbers.csv, {len(failures)} differences')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
