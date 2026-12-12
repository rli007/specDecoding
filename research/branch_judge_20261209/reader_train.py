#!/usr/bin/env python3
"""Card H34: the reader, a very small model that learns which word fits after the last four.  One CPU thread, minutes.

Start: the word tables (embedding and output head) of the base Llama-3.1-8B, the only copy on this machine (the target is
the Instruct version), cut to 64 numbers a word by principal components over the words the text uses.  Net: the last four
words' numbers, one hidden layer of 256, a guess at the next word's 64 numbers; a word scores by the match plus a per-word
offset.  Trained on the 10,000 saved answers of run_logs/path_prior_20261208 (none from MT-Bench) with sampled softmax:
the batch's own next words plus 2,048 drawn by frequency, corrected for how often each is drawn.  300 answers are held out
to stop training and to compare with the word-pair counts (counts here see the other 9,700 answers only).

    OMP_NUM_THREADS=1 python research/branch_judge_20261209/reader_train.py     # writes run_logs/branch_judge_20261209/reader.npz
"""
import json, math, time
from pathlib import Path
import numpy as np, torch
from safetensors import safe_open
torch.set_num_threads(1)
torch.manual_seed(0)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V, D, H, N, EPOCHS, BATCH, NEG = 128256, 64, 256, 4, 5, 1024, 2048
PAD = V
t0 = time.time()
z = np.load(ROOT/'run_logs/path_prior_20261208/answers_10000.npz')
ids, off = z['ids'].astype(np.int64), z['offsets']
order = np.random.default_rng(0).permutation(len(off) - 1)
held = set(order[:300].tolist())


def windows(which):
    X, Y = [], []
    for i in which:
        s = np.concatenate([np.full(N, PAD), ids[off[i]:off[i + 1]]])
        if len(s) > N:
            w = np.lib.stride_tricks.sliding_window_view(s, N + 1)
            X.append(w[:, :N]), Y.append(w[:, N])
    return np.concatenate(X), np.concatenate(Y)


Xt, Yt = windows([i for i in range(len(off) - 1) if i not in held])
Xh, Yh = windows(sorted(held))
uni = np.bincount(Yt, minlength=V).astype(np.float64)
used = np.nonzero(uni)[0]
snap = next((Path.home()/'.cache/huggingface/hub/models--meta-llama--Meta-Llama-3.1-8B/snapshots').glob('*'))


def squeeze(file, name):
    """The table cut to D numbers a word, by principal components of the used words weighted by the root of frequency."""
    with safe_open(str(snap/file), 'pt') as f:
        t = f.get_tensor(name).float().numpy()
    w = np.sqrt(uni[used])
    mean = (t[used]*w[:, None]).sum(0)/w.sum()
    c = (t[used] - mean)*np.sqrt(w/w.sum())[:, None]
    val, vec = np.linalg.eigh(c.T @ c)
    p = vec[:, ::-1][:, :D]
    out = (t - mean) @ p
    print(name, 'kept %.2f of the spread' % (val[::-1][:D].sum()/val.sum()), round(time.time() - t0), 's', flush=True)
    return (out/out[used].std()).astype(np.float32)


Ein = squeeze('model-00001-of-00004.safetensors', 'model.embed_tokens.weight')
Eout = squeeze('model-00004-of-00004.safetensors', 'lm_head.weight')
ein = torch.nn.Embedding.from_pretrained(torch.tensor(np.vstack([Ein, np.zeros((1, D), np.float32)])), freeze=False, sparse=True)
eout = torch.nn.Embedding.from_pretrained(torch.tensor(Eout*.3), freeze=False, sparse=True)
bias = torch.nn.Embedding.from_pretrained(torch.tensor(np.log((uni + 1)/(uni.sum() + V))[:, None].astype(np.float32)), freeze=False, sparse=True)
net = torch.nn.Sequential(torch.nn.Linear(N*D, H), torch.nn.ReLU(), torch.nn.Linear(H, D))
dense = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
sparse = torch.optim.SparseAdam(list(ein.parameters()) + list(eout.parameters()) + list(bias.parameters()), lr=1e-3)
qn = np.power(uni, .75)
qn /= qn.sum()
cdf = np.cumsum(qn)
logq = torch.tensor(np.log(qn*NEG + uni/uni.sum()*BATCH + 1e-12).astype(np.float32))      # how often each word is a choice


def state(x):
    return net(ein(x).reshape(len(x), -1))


@torch.no_grad()
def held_out():
    """Mean -log P over the full vocabulary, and how often the top guess is right, on 20,000 held-out positions."""
    pick = np.random.default_rng(1).choice(len(Yh), 20000, replace=False)
    nll = hit = 0
    for i in np.array_split(pick, 40):
        s = state(torch.tensor(Xh[i])) @ eout.weight.T + bias.weight[:, 0]
        s = torch.log_softmax(s, 1)
        y = torch.tensor(Yh[i])
        nll -= float(s[torch.arange(len(y)), y].sum())
        hit += int((s.argmax(1) == y).sum())
    return nll/len(pick), 100*hit/len(pick)


rng, steps, best = np.random.default_rng(2), EPOCHS*(len(Yt)//BATCH), None
curve, step = [], 0
for ep in range(EPOCHS):
    perm = rng.permutation(len(Yt))
    for b in range(len(Yt)//BATCH):
        i = perm[b*BATCH:(b + 1)*BATCH]
        y = torch.tensor(Yt[i])
        neg = np.searchsorted(cdf, rng.random(NEG)).clip(max=V - 1)
        c = torch.tensor(np.unique(np.concatenate([Yt[i], neg])))
        target = torch.searchsorted(c, y)
        lr = 1e-3*min(1, (step + 1)/500)*(.5*(1 + math.cos(math.pi*step/steps)) + .02)
        for o in (dense, sparse):
            for g in o.param_groups:
                g['lr'] = lr*(1 if o is dense else 2)
        s = state(torch.tensor(Xt[i])) @ eout(c).T + bias(c)[:, 0] - logq[c]
        loss = torch.nn.functional.cross_entropy(s, target)
        dense.zero_grad(), sparse.zero_grad()
        loss.backward()
        dense.step(), sparse.step()
        step += 1
    nll, hit = held_out()
    curve.append({'epoch': ep + 1, 'held_out_nll': round(nll, 4), 'held_out_top1_pct': round(hit, 2)})
    print(curve[-1], round(time.time() - t0), 's', flush=True)
    if best is None or nll < best:
        best = nll
        np.savez(ROOT/'run_logs/branch_judge_20261209/reader.npz', ein=ein.weight.detach().numpy().astype(np.float32), eout=eout.weight.detach().numpy().astype(np.float32), bias=bias.weight.detach().numpy()[:, 0],
                 w0=net[0].weight.detach().numpy(), b0=net[0].bias.detach().numpy(), w1=net[2].weight.detach().numpy(), b1=net[2].bias.detach().numpy())
# the word-pair counts on the same held-out positions, counted on the same 9,700 answers (the formula of card H06)
B2, B3 = 20., 60.
pack = lambda *c: sum(x*V**(len(c) - 1 - i) for i, x in enumerate(c))
ok2, ok3 = Xt[:, -1] != PAD, (Xt[:, -1] != PAD) & (Xt[:, -2] != PAD)
def table(k):
    return np.unique(k, return_counts=True)
k2, n2 = table(pack(Xt[ok2, -1], Yt[ok2]))
k3, n3 = table(pack(Xt[ok3, -2], Xt[ok3, -1], Yt[ok3]))
c2 = np.bincount(Xt[ok2, -1], minlength=V)
kc3, nc3 = table(pack(Xt[ok3, -2], Xt[ok3, -1]))
get = lambda k, n, q: np.where(k[np.searchsorted(k, q).clip(max=len(k) - 1)] == q, n[np.searchsorted(k, q).clip(max=len(k) - 1)], 0)
pick = np.random.default_rng(1).choice(len(Yh), 20000, replace=False)
pick = pick[(Xh[pick, -2] != PAD)]
a, b, y = Xh[pick, -2], Xh[pick, -1], Yh[pick]
p1 = (uni[y] + 1)/(uni.sum() + V)
p2 = (get(k2, n2, pack(b, y)) + B2*p1)/(c2[b] + B2)
p3 = (get(k3, n3, pack(a, b, y)) + B3*p2)/(get(kc3, nc3, pack(a, b)) + B3)
out = {'answers_held_out': 300, 'epochs': curve, 'best_held_out_nll': round(best, 4), 'word_pair_counts_held_out_nll': round(float(-np.log(p3).mean()), 4),
       'numbers_in_the_net': int(sum(p.numel() for p in net.parameters())), 'numbers_per_word': 2*D + 1, 'words_used': int(len(used)), 'seconds': round(time.time() - t0)}
(HERE/'reader_train.json').write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps(out, indent=1))
