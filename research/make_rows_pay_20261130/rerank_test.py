"""Can a small conditional re-ranker recover part of the DFlash + DDTree gap?

CPU only, saved data only, single thread.  No language model is loaded: the inputs are the
saved DFlash top-32 lists (one block pass per reference position) and the target's token
embedding table.

The problem.  DFlash scores each block position on its own, so DDTree ranks a path by the
sum of independent log-probabilities.  dflash_bound.py shows the right token is usually in
the list but the tree loses the path.

The test.  Add a pairwise term that scores a candidate GIVEN the token(s) before it on the path:

    score(c at position d | previous tokens) = drafter_logprob[d][c] + alpha[d] * <A e(prev), B e(c)>

  e(.)   the target's input embedding of a token, reduced to M dims by PCA (fixed, not trained)
  A, B   R x M matrices (trained)            alpha[d]  one scale per block position (trained)
  variants: prev1 = the one previous token; prev2 = the two previous tokens (A1 e(p1) + A2 e(p2))

Trained by cross-entropy over each position's 32 candidates along the reference path
(teacher forcing).  The tree is then built best-first on the conditional scores, and the
free-run oracle replay of tools/dflash_tree_replay.py is repeated.  With the pairwise term
off the code reproduces DDTree exactly (`--check`).

Protocol.  5 folds by (question_id % 10) // 2, the repo's DFlash folds.  For each test
fold: train on 3 folds, select on a 4th (validation), score on the test fold.  Reported
numbers pool the five out-of-fold results (all 80 prompts, none seen in training).

Two configurations were run, in this order:
  --v1     fixed M=256, R=64, scales alpha learned by gradient.  It overfit after one pass
           over the data and made position 1 worse.  Results: rerank_*_v1.csv.
  default  everything chosen on the validation fold: model size and weight decay from GRID
           by validation loss, then one scale per block position from SCALES (0 = keep the
           drafter's own score there).  Results: rerank_results.csv, rerank_accuracy.csv.

The training text is small (about 10,000 tokens per fold split), which limits any learned
pairwise term; see the README.
"""
from __future__ import annotations

import argparse
import csv
import heapq
import random
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

torch.set_num_threads(1)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASES = {'nf4': 'run_logs/dflash_topk_sphinx_20261113/topk.pt', 'bf16': 'run_logs/dflash_topk_20261112/topk.pt'}
EMBED = ROOT/'scratch/eagle3_tree_replay/llama31_8b_instruct_embed_tokens.safetensors'
NUMBERS = ROOT/'research/sphinx_vllm_methods_20261113/sphinx_numbers.csv'
H, K, M, R = 12, 32, 256, 64
ROWS = [24, 32, 64]


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# ------------------------------------------------------------------------------- data
def load_basis(rel):
    data = torch.load(ROOT/rel, weights_only=True)
    recs = []
    for qid, e in sorted(data['records'].items()):
        b = e[f'h{H}']
        ids, tokens = b['ids'].long().numpy(), list(e['tokens'])
        label = np.full((len(tokens), H), -1, dtype=np.int64)        # index of the right token in each list
        for off in range(len(tokens)):
            for d in range(H):
                if off + 1 + d < len(tokens):
                    hit = np.nonzero(ids[off, d] == tokens[off + 1 + d])[0]
                    if len(hit):
                        label[off, d] = hit[0]
        recs.append({'qid': qid, 'fold': (qid % 10)//2, 'tokens': tokens, 'ids': ids,
                     'lp': b['logprobs'].double().numpy(), 'label': label})
    return recs


def features(all_recs):
    """PCA-reduced, whitened input embeddings of every token that appears; last row is zeros ('no token')."""
    used = sorted({t for r in all_recs for t in r['tokens']} | {int(t) for r in all_recs for t in np.unique(r['ids'])})
    with safe_open(str(EMBED), 'pt') as f:
        table = f.get_tensor('model.embed_tokens.weight')
    x = table[torch.tensor(used)].float()
    del table
    x = x - x.mean(0, keepdim=True)
    torch.manual_seed(0)
    _, _, v = torch.pca_lowrank(x, q=M, center=False, niter=2)
    z = x @ v
    z = z/z.std(0, keepdim=True)
    lookup = np.full(128256, len(used), dtype=np.int64)
    lookup[np.array(used)] = np.arange(len(used))
    return torch.cat([z, torch.zeros(1, M)]), lookup


def cases(recs, lookup):
    """Teacher-forced training cases: every (offset, position) whose right token is in the list."""
    rows = {k: [] for k in ('p1', 'p2', 'cand', 'lp', 'label', 'pos', 'rec')}
    for i, r in enumerate(recs):
        tok = r['tokens']
        for off in range(len(tok)):
            for d in range(H):
                if r['label'][off, d] < 0:
                    continue
                prev1 = tok[off + d]
                prev2 = tok[off + d - 1] if off + d - 1 >= 0 else None
                rows['p1'].append(lookup[prev1])
                rows['p2'].append(lookup[prev2] if prev2 is not None else -1)
                rows['cand'].append(lookup[r['ids'][off, d]])
                rows['lp'].append(r['lp'][off, d])
                rows['label'].append(r['label'][off, d])
                rows['pos'].append(d)
                rows['rec'].append(i)
    out = {k: torch.tensor(np.array(v)) for k, v in rows.items()}
    out['lp'] = out['lp'].float()
    return out


# ------------------------------------------------------------------------------- model
def init(use2, m=M, rank=R, learn_alpha=True):
    g = torch.Generator().manual_seed(0)
    p = {'A1': 0.02*torch.randn(rank, m, generator=g), 'B': 0.02*torch.randn(rank, m, generator=g)}
    if use2:
        p['A2'] = 0.02*torch.randn(rank, m, generator=g)
    p = {k: v.requires_grad_() for k, v in p.items()}
    p['alpha'] = torch.ones(H, requires_grad=learn_alpha)
    return p


def pair_term(p, feats, c, idx):
    pb = feats @ p['B'].T
    q = (feats @ p['A1'].T)[c['p1'][idx]]
    if 'A2' in p:
        q = q + (feats @ p['A2'].T)[c['p2'][idx]]
    return torch.einsum('nr,nkr->nk', q, pb[c['cand'][idx]])


SCALES = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
GRID = [(64, 16, 1e-2), (64, 16, 1e-1), (128, 32, 1e-2), (128, 32, 1e-1), (256, 64, 1e-2), (256, 64, 1e-1)]


def fit_v2(feats, c, train_idx, val_idx, use2):
    """Model size and weight decay chosen by validation loss; then one scale per block position,
    also chosen on the validation fold (0 = fall back to the drafter's own score at that position)."""
    best = None
    for m, rank, wd in GRID:
        state, val, epochs = fit(feats[:, :m], c, train_idx, val_idx, use2, m=m, rank=rank, wd=wd, lr=1e-3,
                                 max_epochs=40, patience=4, learn_alpha=False)
        if best is None or val < best[1]:
            best = (state, val, epochs, (m, rank, wd))
    state, val, epochs, config = best
    with torch.no_grad():
        f = pair_term(state, feats[:, :config[0]], c, val_idx)
        lp, label, pos = c['lp'][val_idx], c['label'][val_idx], c['pos'][val_idx]
        scales = []
        for d in range(H):
            mask = pos == d
            losses = [torch.nn.functional.cross_entropy(lp[mask] + s*f[mask], label[mask]).item() for s in SCALES]
            scales.append(SCALES[int(np.argmin(losses))])
        state['alpha'] = torch.tensor(scales)
        val = torch.nn.functional.cross_entropy(lp + state['alpha'][pos].unsqueeze(1)*f, label).item()
    return state, val, epochs, config


def logits(p, feats, c, idx):
    pb = feats @ p['B'].T
    q = (feats @ p['A1'].T)[c['p1'][idx]]
    if 'A2' in p:
        q = q + (feats @ p['A2'].T)[c['p2'][idx]]
    f = torch.einsum('nr,nkr->nk', q, pb[c['cand'][idx]])
    return c['lp'][idx] + p['alpha'][c['pos'][idx]].unsqueeze(1)*f


def fit(feats, c, train_idx, val_idx, use2, m=M, rank=R, wd=1e-2, lr=3e-3, max_epochs=25, patience=3, batch=8192,
        learn_alpha=True):
    p = init(use2, m, rank, learn_alpha)
    groups = [{'params': [v for k, v in p.items() if k != 'alpha'], 'weight_decay': wd}]
    if learn_alpha:
        groups.append({'params': [p['alpha']], 'weight_decay': 0.0})
    opt = torch.optim.AdamW(groups, lr=lr)
    best, best_state, bad = float('inf'), None, 0
    g = torch.Generator().manual_seed(0)
    for epoch in range(max_epochs):
        perm = train_idx[torch.randperm(len(train_idx), generator=g)]
        for s in range(0, len(perm), batch):
            idx = perm[s:s + batch]
            loss = torch.nn.functional.cross_entropy(logits(p, feats, c, idx), c['label'][idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            val = torch.nn.functional.cross_entropy(logits(p, feats, c, val_idx), c['label'][val_idx]).item()
        if val < best - 1e-4:
            best, best_state, bad = val, {k: v.detach().clone() for k, v in p.items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    return best_state, best, epoch + 1


# ------------------------------------------------------------------------------- tree + replay
class Scorer:
    """Conditional log-scores of a position's 32 candidates given the tokens before it.  state=None -> DDTree."""

    def __init__(self, state, feats, lookup):
        self.on = state is not None
        if self.on:
            f = feats.double().numpy()
            self.pa1 = f @ state['A1'].double().numpy().T
            self.pa2 = f @ state['A2'].double().numpy().T if 'A2' in state else None
            self.pb = f @ state['B'].double().numpy().T
            self.alpha = state['alpha'].double().numpy()
        self.lookup = lookup                                # token id -> feature row (unknown ids -> the zero row)

    def scores(self, rec, off, d, prev1, prev2):
        lp = rec['lp'][off, d]
        if not self.on:
            return lp
        q = self.pa1[self.lookup[prev1]]
        if self.pa2 is not None and prev2 is not None:
            q = q + self.pa2[self.lookup[prev2]]
        z = lp + self.alpha[d]*(self.pb[self.lookup[rec['ids'][off, d]]] @ q)
        m0, m1 = lp.max(), z.max()
        return z - (m1 + np.log(np.exp(z - m1).sum())) + (m0 + np.log(np.exp(lp - m0).sum()))   # keep the list's mass


def build_tree(scorer, rec, off, nodes):
    """Best-first tree of `nodes` paths under conditional scores.  Paths are tuples of list indices."""
    tok = rec['tokens']
    before = tok[off - 1] if off >= 1 else None
    cache = {}

    def expand(path):                                      # scores of `path`'s children
        d = len(path)
        toks = [tok[off]] + [int(rec['ids'][off, i, c]) for i, c in enumerate(path)]
        prev1 = toks[-1]
        prev2 = toks[-2] if len(toks) >= 2 else before
        sc = scorer.scores(rec, off, d, prev1, prev2)
        order = np.argsort(-sc, kind='stable')
        cache[path] = (order, sc)
        return order, sc

    chosen, base = set(), {(): 0.0}
    order, sc = expand(())
    heap = [(-(sc[order[0]]), (int(order[0]),), (), 0)]
    while heap and len(chosen) < nodes:
        neg, path, parent, j = heapq.heappop(heap)
        chosen.add(path)
        base[path] = -neg
        order, sc = cache[parent]
        if j + 1 < K:
            nxt = int(order[j + 1])
            heapq.heappush(heap, (-(base[parent] + sc[nxt]), parent + (nxt,), parent, j + 1))
        if len(path) < H:
            o2, s2 = expand(path)
            first = int(o2[0])
            heapq.heappush(heap, (-(base[path] + s2[first]), path + (first,), path, 0))
    return chosen


def replay(scorer, rec, rows):
    tok, label = rec['tokens'], rec['label']
    off = rounds = 0
    while off < len(tok):
        tree = build_tree(scorer, rec, off, rows - 1)
        path = ()
        for d in range(H):
            if label[off, d] < 0 or path + (int(label[off, d]),) not in tree:
                break
            path += (int(label[off, d]),)
        off += 1 + len(path)
        rounds += 1
    return len(tok), rounds


def top1(scorer, rec):
    """Teacher-forced: is the right token the best-scored candidate, by position?  [(hits, cases)] * H"""
    out = np.zeros((H, 2))
    tok = rec['tokens']
    for off in range(len(tok)):
        for d in range(H):
            if off + 1 + d >= len(tok):
                break
            out[d, 1] += 1
            if rec['label'][off, d] >= 0:
                sc = scorer.scores(rec, off, d, tok[off + d], tok[off + d - 1] if off + d >= 1 else None)
                out[d, 0] += int(np.argmax(sc)) == rec['label'][off, d]
    return out


# ------------------------------------------------------------------------------- reporting
def prices():
    """{(basis label, rows): (verify_ms, draft_ms, plain_ms)} for DFlash + DDTree, from the saved table."""
    out = {}
    for r in csv.DictReader(NUMBERS.open()):
        if r['method'] == 'DFlash + DDTree':
            v, s = float(r['verify_ms']), float(r['step_ms'])
            out[(r['basis'], int(r['verify_rows']))] = (v, s - v, float(r['plain_ms']))
    return out


def bootstrap(per_a, per_b, seed=0, draws=2000):
    rng = random.Random(seed)
    q = sorted(per_a)
    ratios = []
    for _ in range(draws):
        s = [rng.choice(q) for _ in q]
        a = sum(per_a[x][0] for x in s)/sum(per_a[x][1] for x in s)
        b = sum(per_b[x][0] for x in s)/sum(per_b[x][1] for x in s)
        ratios.append(b/a)
    ratios.sort()
    return ratios[int(0.025*draws)], ratios[int(0.975*draws) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true', help='only verify that the code reproduces DDTree with the pairwise term off')
    ap.add_argument('--bases', default='nf4,bf16')
    ap.add_argument('--v1', action='store_true', help='first configuration: fixed M=256, R=64, learned scales (kept for the record)')
    args = ap.parse_args()
    bases = {b: load_basis(BASES[b]) for b in args.bases.split(',')}
    if args.check:
        for b, recs in bases.items():
            sc = Scorer(None, None, None)
            for rows in ROWS:
                parts = [replay(sc, r, rows) for r in recs]
                log(b, 'DDTree rows', rows, 'tokens/round %.3f' % (sum(p[0] for p in parts)/sum(p[1] for p in parts)))
        return
    feats, lookup = features([r for recs in bases.values() for r in recs])
    lookup_scorer = lookup.copy()
    log('features', tuple(feats.shape))
    price = prices()
    results, acc_rows = [], []
    for b, recs in bases.items():
        c = cases(recs, lookup)
        c['p2'] = torch.where(c['p2'] < 0, torch.tensor(feats.shape[0] - 1), c['p2'])
        fold_of = torch.tensor([r['fold'] for r in recs])[c['rec']]
        log(b, 'cases', len(c['label']))
        per = {('baseline', rows): {} for rows in ROWS}
        acc = {'baseline': np.zeros((H, 2))}
        base_scorer = Scorer(None, None, None)
        for r in recs:
            for rows in ROWS:
                per[('baseline', rows)][r['qid']] = replay(base_scorer, r, rows)
            acc['baseline'] += top1(base_scorer, r)
        for variant, use2 in (('prev1', False), ('prev2', True)):
            acc[variant] = np.zeros((H, 2))
            for rows in ROWS:
                per[(variant, rows)] = {}
            for test in range(5):
                val = (test + 1) % 5
                train_idx = torch.nonzero((fold_of != test) & (fold_of != val)).squeeze(1)
                val_idx = torch.nonzero(fold_of == val).squeeze(1)
                if args.v1:
                    state, val_loss, epochs = fit(feats, c, train_idx, val_idx, use2)
                    config = (M, R, 1e-2)
                else:
                    state, val_loss, epochs, config = fit_v2(feats, c, train_idx, val_idx, use2)
                with torch.no_grad():
                    base_val = torch.nn.functional.cross_entropy(c['lp'][val_idx], c['label'][val_idx]).item()
                log(b, variant, 'fold', test, 'config', config, 'epochs', epochs,
                    'val loss %.4f (drafter alone %.4f)' % (val_loss, base_val),
                    'scale by position', [round(float(x), 2) for x in state['alpha']])
                scorer = Scorer(state, feats[:, :config[0]], lookup_scorer)
                for r in recs:
                    if r['fold'] != test:
                        continue
                    for rows in ROWS:
                        per[(variant, rows)][r['qid']] = replay(scorer, r, rows)
                    acc[variant] += top1(scorer, r)
            log(b, variant, 'done')
        for (variant, rows), pq in per.items():
            tpr = sum(v[0] for v in pq.values())/sum(v[1] for v in pq.values())
            ref = per[('baseline', rows)]
            lo, hi = bootstrap(ref, pq) if variant != 'baseline' else (1.0, 1.0)
            base_tpr = sum(v[0] for v in ref.values())/sum(v[1] for v in ref.values())
            row = {'basis': b, 'variant': variant, 'rows': rows, 'prompts': len(pq), 'tokens_per_round': round(tpr, 3),
                   'gain_pct': round(100*(tpr/base_tpr - 1), 2), 'gain_lo_pct': round(100*(lo - 1), 2),
                   'gain_hi_pct': round(100*(hi - 1), 2)}
            for label in (['NF4, 32 GB/s', 'NF4, 64 GB/s'] if b == 'nf4' else ['BF16, 64 GB/s']):
                if (label, rows) in price:
                    v, d, plain = price[(label, rows)]
                    row['speedup ' + label] = round(tpr*plain/(v + d), 3)
            results.append(row)
        for variant, a in acc.items():
            for d in range(H):
                acc_rows.append({'basis': b, 'variant': variant, 'position': d + 1, 'cases': int(a[d, 1]),
                                 'top1_pct': round(100*a[d, 0]/a[d, 1], 1)})
    cols = sorted({k for r in results for k in r}, key=lambda k: (k.startswith('speedup'), k))
    cols = ['basis', 'variant', 'rows', 'prompts', 'tokens_per_round', 'gain_pct', 'gain_lo_pct', 'gain_hi_pct'] + [k for k in cols if k.startswith('speedup')]
    for name, table, fields in (('rerank_results.csv', results, cols), ('rerank_accuracy.csv', acc_rows, list(acc_rows[0]))):
        with (HERE/name).open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(table)
        print(f'\n== {name}')
        print(' | '.join(fields))
        for row in table:
            print(' | '.join(str(row.get(k, '')) for k in fields))


if __name__ == '__main__':
    main()
