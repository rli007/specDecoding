"""DFlash + DDTree policy search for Sphinx: block size x tree rule x tree size x hardware basis.

Inputs: DFlash top-k lists from `tools/future_feature_probe.py --phase topk` (one frozen
drafter pass per reference position of the E43 data: 80 MT-Bench first turns, <=160 BF16
greedy reference tokens), drafter and target costs from the calibrated Voyager runs
(`research/dflash_cost_sweep_20261112/summarize.py` loader: 64 and 32 GB/s, BF16 / NF4).

Acceptance protocol is E43's: greedy oracle-feature replay; a round appends the known
root plus the longest tree path equal to the reference continuation.

Tree rules (all one drafter pass per round, prefix-closed, best-first):
  chain     official DFlash: the argmax chain over the whole block (rows = block)
  ddtree    DDTree (arXiv 2604.12989): rank paths by the product of raw drafter marginals
  cal       same search, but each node scored by a CALIBRATED conditional probability
            p(depth group, #non-top ancestors, drafter log-prob bin) = how often that
            candidate was the reference token given its ancestors were, fitted on the
            training folds (smoothed, isotonic in the log-prob bin)
  static    one fixed tree: the most frequent reference rank tuples on the training folds
  adaptive  cal ordering, but each round picks its own size B maximising
            E[tokens | B] - lambda * cost(B), with cost from the Sphinx tables and lambda
            the training-fold throughput (Dinkelbach iterations)

Evaluation is 5-fold cross-validation by question: fold = (question_id % 10) // 2, so
fold 1 is exactly the E43 held-out 16. Fitted rules, fixed tree sizes and lambda are all
chosen on the four other folds and scored on the held-out fold.
"""
from __future__ import annotations

import argparse
import bisect
import heapq
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TOPK = [ROOT/'run_logs/dflash_topk_20261112/topk.pt', ROOT/'run_logs/dflash_topk_multi_20261112/topk.pt']
ROWS = [4, 6, 8, 10, 13, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 128]
BMAX = 127                      # draft nodes; rows = nodes + 1
BASES = [(64.0, 'bf16'), (64.0, 'nf4'), (64.0, 'int8'), (32.0, 'bf16'), (32.0, 'nf4'), (32.0, 'int8'),
         (64.0, 'nf4_feed2')]
# Hypothetical 2x matrix-unit weight feed (2 rows/cycle fill, 256 B bank port; env-gated patch in the
# local compiler) for the Sphinx NF4 basis at 64 GB/s: compiles live in runs_feed2/.
FEED2 = ROOT/'research/fig2_sphinx_calibrated_20261103/runs_feed2'
EDGES = np.array([-10, -8, -6, -5, -4, -3.5, -3, -2.5, -2, -1.6, -1.3, -1.0, -0.8, -0.6, -0.45, -0.3,
                  -0.2, -0.12, -0.06, -0.02])
NBINS = len(EDGES) + 1
DG = [0, 1, 2, 3, 4, 5, 5, 6, 6, 6] + [7]*32     # depth -> depth group
NGROUPS = 8
PRIOR = 4.0                      # pseudo-counts toward the pooled per-bin rate
FOLDS = 5


def fold_of(q):
    return (q % 10)//2


# --------------------------------------------------------------------------- data

def load_records(paths, drafter=None):
    """``drafter``: require every file to hold top-k lists from this DFlash checkpoint."""
    import torch
    records = {}
    for path in paths:
        data = torch.load(path, weights_only=True)
        if drafter and data.get('draft', drafter) != drafter:
            raise ValueError(f"{path} holds top-k lists from {data['draft']}, not {drafter}")
        for q, e in data['records'].items():
            r = records.setdefault(int(q), {'tokens': e['tokens'], 'split': e['split'], 'h': {}})
            assert r['tokens'] == e['tokens'], f'reference mismatch for q{q} in {path}'
            for h in data['horizons']:
                block = e[f'h{h}']
                assert torch.equal(block['ids'][..., 0], block['argmax'])
                r['h'][h] = (block['ids'].numpy().astype(np.int64), block['logprobs'].float().numpy())
    return records


def cap_vocab(records, cap):
    """FR-Spec-style drafting vocabulary: keep candidates with token id < cap (Llama-3 ids follow
    BPE merge order, a frequency proxy), renormalise over the kept top-k mass, push the rest to
    the end of each slot with a negligible score. Verification is unchanged (still lossless)."""
    for r in records.values():
        for h, (ids, lp) in list(r['h'].items()):
            keep = ids < cap
            order = np.argsort(~keep, axis=-1, kind='stable')
            ids2 = np.take_along_axis(ids, order, -1)
            lp2 = np.take_along_axis(lp, order, -1)
            keep2 = np.take_along_axis(keep, order, -1)
            mass = np.where(keep, np.exp(lp), 0).sum(-1)/np.exp(lp).sum(-1)
            shift = np.log(np.maximum(mass, 1e-30))[..., None]
            r['h'][h] = (np.where(keep2, ids2, -1), np.where(keep2, lp2 - shift, -1e4).astype(np.float32))


def ref_ranks(ids, tokens):
    """[T, h] rank of the reference token in each slot's top-k; -1 absent, -2 past the end."""
    T, h, _ = ids.shape
    toks = np.asarray(tokens, dtype=np.int64)
    want = np.full((T, h), -3, dtype=np.int64)
    for d in range(h):
        idx = np.arange(T) + 1 + d
        ok = idx < len(toks)
        want[ok, d] = toks[idx[ok]]
    hit = ids == want[..., None]
    rank = np.where(hit.any(-1), hit.argmax(-1), -1)
    rank[want == -3] = -2
    return rank


# --------------------------------------------------------------------------- trees

def best_first(term, depth, width, nodes):
    """Best-first prefix-closed tree over per-node log scores.

    term[a][d][r] = log score of rank r at depth d when `a` ancestors are not rank 0 (a<=2).
    Requires term non-increasing in r and <= 0, so the parent / previous sibling always
    pops first. Returns ({path: pop index}, [score per pop]).
    """
    heap = [(-term[0][0][0], (0,), 0)]
    order, scores = {}, []
    while heap and len(scores) < nodes:
        neg, path, a = heapq.heappop(heap)
        order[path] = len(scores)
        scores.append(-neg)
        d = len(path)
        if d < depth:
            a2 = min(a + (path[-1] != 0), 2)
            heapq.heappush(heap, (neg - term[a2][d][0], path + (0,), a2))
        r = path[-1]
        if r + 1 < width:
            row = term[a][d - 1]
            heapq.heappush(heap, (neg + row[r] - row[r + 1], path[:-1] + (r + 1,), a))
    return order, scores


def path_indices(order, ranks):
    """Pop indices of the reference path's nodes (ascending), stopping at the first absent one."""
    out, path = [], ()
    for r in ranks:
        if r < 0:
            break
        path = path + (int(r),)
        i = order.get(path)
        if i is None:
            break
        out.append(i)
    return out


# --------------------------------------------------------------------------- calibration

def fit_calibration(items):
    """items: iterable of (logprobs [T,h,K], ranks [T,h]). Returns table [group, a, bin] of probabilities."""
    tot = np.zeros((NGROUPS, 3, NBINS))
    pos = np.zeros((NGROUPS, 3, NBINS))
    for lp, rk in items:
        bins = np.digitize(lp, EDGES)
        T, h, _ = lp.shape
        for o in range(T):
            a = 0
            for d in range(h):
                r = rk[o, d]
                if r == -2:
                    break
                g = DG[d]
                tot[g, min(a, 2)] += np.bincount(bins[o, d], minlength=NBINS)
                if r < 0:
                    break
                pos[g, min(a, 2), bins[o, d, r]] += 1
                a += r != 0
    pooled = (pos.sum((0, 1)) + 0.5)/(tot.sum((0, 1)) + 1.0)
    p = (pos + PRIOR*pooled)/(tot + PRIOR)
    w = tot + PRIOR
    for g in range(NGROUPS):
        for a in range(3):
            p[g, a] = isotonic(p[g, a], w[g, a])
    return np.clip(p, 1e-6, 0.995)


def isotonic(y, w):
    """Weighted pool-adjacent-violators, non-decreasing."""
    blocks = []
    for v, wt in zip(y, w):
        blocks.append([v*wt, wt, 1])
        while len(blocks) > 1 and blocks[-2][0]/blocks[-2][1] > blocks[-1][0]/blocks[-1][1]:
            s, ww, n = blocks.pop()
            blocks[-1][0] += s
            blocks[-1][1] += ww
            blocks[-1][2] += n
    out = []
    for s, ww, n in blocks:
        out += [s/ww]*n
    return np.array(out)


def cal_terms(table, lp):
    """[3, h, K] calibrated log terms for one offset."""
    bins = np.digitize(lp, EDGES)
    h = lp.shape[0]
    groups = np.array(DG[:h])[:, None]
    return np.log(np.stack([table[groups, a, bins] for a in range(3)]))


# --------------------------------------------------------------------------- orders per rule

def orders_for(records, qids, h, rule, table=None, static=None):
    """Per question: list over offsets of (reference-path pop indices, cumulative expected tokens or None)."""
    out = {}
    for q in qids:
        ids, lp = records[q]['h'][h]
        rk = records[q]['ranks'][h]
        T = ids.shape[0]
        per = []
        for o in range(T):
            if rule == 'chain':
                z = 0
                while z < h and rk[o, z] == 0:
                    z += 1
                per.append((list(range(z)), None))
            elif rule == 'static':
                per.append((path_indices(static, rk[o]), None))
            else:
                if rule == 'ddtree':
                    row = lp[o].tolist()
                    term = [row, row, row]
                else:
                    term = cal_terms(table, lp[o]).tolist()
                order, scores = best_first(term, h, lp.shape[2], BMAX)
                cum = np.cumsum(np.exp(scores)) if rule == 'cal' else None
                per.append((path_indices(order, rk[o]), cum))
        out[q] = per
    return out


def static_order(records, qids, h):
    counts = {}
    for q in qids:
        rk = records[q]['ranks'][h]
        for o in range(rk.shape[0]):
            path = ()
            for r in rk[o]:
                if r < 0:
                    break
                path = path + (int(r),)
                counts[path] = counts.get(path, 0) + 1
    ranked = sorted(counts, key=lambda p: (-counts[p], len(p), p))[:BMAX]
    return {p: i for i, p in enumerate(ranked)}


# --------------------------------------------------------------------------- replay

def run_fixed(per, T, nodes):
    offset = rounds = 0
    while offset < T:
        offset += 1 + bisect.bisect_left(per[offset][0], nodes)
        rounds += 1
    return rounds


def run_adaptive(per, T, lam, cost):
    """cost[B] for B = 1..BMAX (index 0 unused, +inf where unpriced). Returns (rounds, time_ms, rows_sum)."""
    offset = rounds = 0
    spent = rows = 0.0
    while offset < T:
        idx, cum = per[offset]
        gain = 1.0 + cum[:len(cost) - 1] - lam*cost[1:len(cum) + 1]
        b = int(np.argmax(gain)) + 1
        offset += 1 + bisect.bisect_left(idx, b)
        rounds += 1
        spent += cost[b]
        rows += b + 1
    return rounds, spent, rows


# --------------------------------------------------------------------------- costs

def cost_sweep_module():
    """research/dflash_cost_sweep_20261112/summarize.py under a unique name (several folders have a summarize.py)."""
    import importlib.util
    name = 'dflash_cost_sweep_summarize'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT/'research/dflash_cost_sweep_20261112/summarize.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def load_costs(vocab_cap=0):
    summarize = cost_sweep_module()
    drafter, target, _ = summarize.load()
    tables = {}
    for bw, p in BASES:
        if p.endswith('_feed2'):
            continue
        if 1 not in target.get((bw, p), {}):
            continue
        t1 = target[(bw, p)][1]
        tn = {}
        for n in range(2, BMAX + 2):
            ms, note = summarize.target_ms(target, bw, p, n)
            if ms is not None and 'upper' not in note:
                tn[n] = ms
        draft = {b: drafter[(bw, p, b, 5)]['ms'] for (bb, pp, b, c) in drafter
                 if bb == bw and pp == p and c == 5}
        if vocab_cap:
            runs = summarize.BASES[bw]
            draft = {}
            for d in runs.glob(f'dflash_block_{p}_b*_c5_v{vocab_cap}'):
                js = json.loads((d/'summary.json').read_text()) if (d/'summary.json').exists() else {}
                if js.get('status') == 'complete' and float(js['hardware']['dram_bandwidth']) == bw:
                    draft[int(d.name.split('_b')[1].split('_')[0])] = js['latency_ms']
        tables[(bw, p)] = {'t1': t1, 'tn': tn, 'draft': draft}
    if FEED2.exists() and not vocab_cap:
        tgt, draft = {}, {}
        for d in FEED2.iterdir():
            js = json.loads((d/'summary.json').read_text()) if (d/'summary.json').exists() else {}
            if js.get('status') != 'complete':
                continue
            m = re.match(r'^target_nf4_n(\d+)_r256$', d.name)
            if m:
                tgt[int(m.group(1))] = js['extrapolated_full_model_ms']
            m = re.match(r'^dflash_block_nf4_b(\d+)_c5$', d.name)
            if m:
                draft[int(m.group(1))] = js['latency_ms']
        key = (64.0, 'nf4_feed2')
        if 1 in tgt and draft:
            tn = {}
            for n in range(2, BMAX + 2):
                ms, note = summarize.target_ms({key: tgt}, 64.0, 'nf4_feed2', n)
                if ms is not None and 'upper' not in note:
                    tn[n] = ms
            tables[key] = {'t1': tgt[1], 'tn': tn, 'draft': draft}
    return tables


def cost_vector(table, block):
    draft = table['draft'][block]
    cost = np.full(BMAX + 1, np.inf)
    for b in range(1, BMAX + 1):
        if b + 1 in table['tn']:
            cost[b] = table['tn'][b + 1] + draft
    return cost


# --------------------------------------------------------------------------- experiment

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--topk', type=Path, nargs='+', default=DEFAULT_TOPK)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--horizons', default='')
    ap.add_argument('--vocab-cap', type=int, default=0,
                    help='draft only over token ids < cap (needs dflash_block_<p>_b<block>_c5_v<cap> compiles)')
    args = ap.parse_args()
    started = time.monotonic()
    # Every cost table below is compiled for the Llama-3.1-8B target and its drafter;
    # another target's top-k lists (tools/sd_targets.py) must not be priced with them.
    sys.path.insert(0, str(ROOT))
    from tools.sd_targets import DEFAULT, TARGETS
    records = load_records([p for p in args.topk if p.exists()], drafter=TARGETS[DEFAULT].dflash)
    if args.vocab_cap:
        cap_vocab(records, args.vocab_cap)
    qids = sorted(records)
    horizons = sorted(next(iter(records.values()))['h']) if not args.horizons else \
        [int(x) for x in args.horizons.split(',')]
    for q in qids:
        records[q]['ranks'] = {h: ref_ranks(records[q]['h'][h][0], records[q]['tokens']) for h in horizons}
    costs = load_costs(args.vocab_cap)
    folds = {f: [q for q in qids if fold_of(q) == f] for f in range(FOLDS)}
    assert folds[1] == sorted(q for q in qids if records[q]['split'] == 'heldout')
    T = {q: len(records[q]['tokens']) for q in qids}
    curves, cv, adaptive, accept = [], [], [], []

    for h in horizons:
        block = h + 1
        bases = [b for b in BASES if b in costs and block in costs[b]['draft']]
        # rule -> fold -> {q: per-offset orders}; unfitted rules share one order set.
        orders = {'chain': {f: None for f in range(FOLDS)}, 'ddtree': {}, 'cal': {}, 'static': {}}
        shared = {r: orders_for(records, qids, h, r) for r in ('chain', 'ddtree')}
        for f in range(FOLDS):
            train = [q for q in qids if fold_of(q) != f]
            table = fit_calibration((records[q]['h'][h][1], records[q]['ranks'][h]) for q in train)
            orders['cal'][f] = orders_for(records, qids, h, 'cal', table=table)
            orders['static'][f] = orders_for(records, qids, h, 'static', static=static_order(records, train, h))
            orders['chain'][f], orders['ddtree'][f] = shared['chain'], shared['ddtree']
            print(f'h{h} fold {f} fitted ({time.monotonic()-started:.0f}s)', flush=True)

        def rounds_at(rule, f, qs, nodes):
            return sum(run_fixed(orders[rule][f][q], T[q], nodes) for q in qs)

        # Acceptance curves (out-of-fold, all 80 and held-out 16).
        for rule in ('chain', 'ddtree', 'cal', 'static'):
            sizes = [h] if rule == 'chain' else [n - 1 for n in ROWS]
            for nodes in sizes:
                oof = sum(rounds_at(rule, f, folds[f], nodes) for f in range(FOLDS))
                held = rounds_at(rule, 1, folds[1], nodes)
                accept.append({'horizon': h, 'rule': rule, 'rows': nodes + 1,
                               'all80_tokens_per_round': sum(T.values())/oof,
                               'heldout16_tokens_per_round': sum(T[q] for q in folds[1])/held})

        for bw, p in bases:
            tab = costs[(bw, p)]
            cost = cost_vector(tab, block)
            plain = tab['t1']
            bf16_plain = costs[(bw, 'bf16')]['t1']
            for rule in ('chain', 'ddtree', 'cal', 'static'):
                sizes = [n for n in ([h] if rule == 'chain' else [n - 1 for n in ROWS]) if not math.isinf(cost[n])]
                if not sizes:
                    continue
                # Fixed sizes: full curves, then CV choice of the size on the training folds.
                per_fold = {f: {} for f in range(FOLDS)}
                for nodes in sizes:
                    for f in range(FOLDS):
                        train = [q for q in qids if fold_of(q) != f]
                        tr = rounds_at(rule, f, train, nodes)
                        te = rounds_at(rule, f, folds[f], nodes)
                        per_fold[f][nodes] = (sum(T[q] for q in train)/(tr*cost[nodes]), te)
                    oof = sum(per_fold[f][nodes][1] for f in range(FOLDS))
                    curves.append({'bandwidth': bw, 'precision': p, 'horizon': h, 'rule': rule, 'rows': nodes + 1,
                                   'round_ms': round(cost[nodes], 3),
                                   'all80_speedup': sum(T.values())/(oof*cost[nodes])*plain,
                                   'all80_tok_s': sum(T.values())/(oof*cost[nodes])*1000,
                                   'all80_vs_bf16_plain': sum(T.values())/(oof*cost[nodes])*bf16_plain,
                                   'heldout16_speedup': sum(T[q] for q in folds[1])/(per_fold[1][nodes][1]*cost[nodes])*plain})
                tokens = spent = 0.0
                chosen = {}
                for f in range(FOLDS):
                    nodes = max(per_fold[f], key=lambda n: per_fold[f][n][0])
                    chosen[f] = nodes + 1
                    tokens += sum(T[q] for q in folds[f])
                    spent += per_fold[f][nodes][1]*cost[nodes]
                held_ms = per_fold[1][chosen[1] - 1][1]*cost[chosen[1] - 1]
                cv.append({'bandwidth': bw, 'precision': p, 'horizon': h, 'rule': rule,
                           'rows_by_fold': [chosen[f] for f in range(FOLDS)],
                           'all80_speedup': tokens/spent*plain, 'all80_tok_s': tokens/spent*1000,
                           'all80_vs_bf16_plain': tokens/spent*bf16_plain,
                           'heldout16_speedup': sum(T[q] for q in folds[1])/held_ms*plain})
            # Adaptive per-round size, lambda by Dinkelbach on the training folds.
            tokens = spent = rows_sum = rounds_sum = 0.0
            held = None
            lams = {}
            for f in range(FOLDS):
                train = [q for q in qids if fold_of(q) != f]
                o = orders['cal'][f]
                best_fixed = max(
                    sum(T[q] for q in train)/(sum(run_fixed(o[q], T[q], n) for q in train)*cost[n])
                    for n in range(1, BMAX + 1) if not math.isinf(cost[n]) and (n + 1) in ROWS)
                lam = best_fixed
                for _ in range(4):
                    runs = [run_adaptive(o[q], T[q], lam, cost) for q in train]
                    lam = sum(T[q] for q in train)/sum(r[1] for r in runs)
                lams[f] = lam
                runs = {q: run_adaptive(o[q], T[q], lam, cost) for q in folds[f]}
                tokens += sum(T[q] for q in folds[f])
                spent += sum(r[1] for r in runs.values())
                rows_sum += sum(r[2] for r in runs.values())
                rounds_sum += sum(r[0] for r in runs.values())
                if f == 1:
                    held = (sum(T[q] for q in folds[1]), sum(r[1] for r in runs.values()),
                            sum(r[0] for r in runs.values()))
            adaptive.append({'bandwidth': bw, 'precision': p, 'horizon': h, 'rule': 'adaptive',
                             'all80_speedup': tokens/spent*plain, 'heldout16_speedup': held[0]/held[1]*plain,
                             'all80_tok_s': tokens/spent*1000, 'all80_vs_bf16_plain': tokens/spent*bf16_plain,
                             'all80_tokens_per_round': tokens/rounds_sum, 'mean_rows': rows_sum/rounds_sum,
                             'heldout16_tokens_per_round': held[0]/held[2],
                             'lambda_tok_per_ms_by_fold': [lams[f] for f in range(FOLDS)]})
        print(f'h{h} done ({time.monotonic()-started:.0f}s)', flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    meta = {'topk': [str(p) for p in args.topk if p.exists()], 'horizons': horizons, 'rows': ROWS,
            'vocab_cap': args.vocab_cap,
            'folds': {str(f): folds[f] for f in folds}, 'tokens_all80': sum(T.values()),
            'tokens_heldout16': sum(T[q] for q in folds[1]), 'seconds': time.monotonic() - started,
            'costs': {f'{bw:g}_{p}': {'t1': c['t1'], 'draft_by_block': c['draft']} for (bw, p), c in costs.items()},
            'acceptance_precision': 'BF16 target + BF16 drafter for every basis (NF4/INT8 rows borrow it)'}
    (args.output/'policies.json').write_text(json.dumps(
        {'meta': meta, 'acceptance': accept, 'curves': curves, 'cv': cv, 'adaptive': adaptive}, indent=1) + '\n')
    print(json.dumps({'seconds': round(meta['seconds'])}))


if __name__ == '__main__':
    main()
