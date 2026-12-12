"""Pickers: each decides how good every next guess looks, given the branch so far.  Add yours at the bottom.

A picker has `ms` (time it adds to a round), `about` (one line) and `fit(prompts, seed)`, which returns
options(p, o, path) -> [(log chance, token)], best first, for the guess after `path` in the round that starts at p.T[o].
Never read p.T past position o inside options: that is the answer.  (The perfect pickers do, on purpose.)

`Judged` is the trained kind: a tiny network over columns of evidence.  To try an idea, write an evidence function
(p, o, path, cand) -> array [len(cand) + 1, columns], whose last row stands for "none of these", and list it.
"""
import bisect, collections, math, random
import numpy as np, torch
from harness import BASIS, HERE, LIST, PROMPTS, S, SCORER_MS, V, price

# ---------------------------------------------------------------- the text behind the word-pair table
_z = np.load(HERE/'inputs/text.npz')


class Table:
    """How often the target writes c after b, and after a b: counts over 10,000 of its own answers to other prompts."""
    B2, B3 = 20.0, 60.0

    def __init__(self, ids, offsets):
        ids = ids.astype(np.int64)
        uni = np.bincount(ids, minlength=V).astype(np.float64)
        self.p1 = (uni + 1)/(ids.size + V)
        two, three = [], []
        for s, e in zip(offsets[:-1], offsets[1:]):
            q = ids[s:e]
            if len(q) > 1:
                two.append(q[:-1]*V + q[1:])
            if len(q) > 2:
                three.append((q[:-2]*V + q[1:-1])*V + q[2:])
        self.k2, self.n2 = np.unique(np.concatenate(two), return_counts=True)
        self.k3, self.n3 = np.unique(np.concatenate(three), return_counts=True)
        self.c2 = np.bincount(self.k2//V, weights=self.n2, minlength=V)
        self.k3c, inv = np.unique(self.k3//V, return_inverse=True)
        self.n3c = np.bincount(inv, weights=self.n3)

    @staticmethod
    def get(keys, counts, want):
        i = np.minimum(np.searchsorted(keys, want), len(keys) - 1)
        return np.where(keys[i] == want, counts[i], 0).astype(np.float64)

    def look(self, a, b, c):
        n2 = self.get(self.k2, self.n2, b*V + c)
        p2 = (n2 + self.B2*self.p1[c])/(self.c2[b] + self.B2)
        n3, ctx = np.zeros(len(c)), 0.0
        if a is not None:
            j = np.searchsorted(self.k3c, a*V + b)
            ctx = self.n3c[j] if j < len(self.k3c) and self.k3c[j] == a*V + b else 0.0
            n3 = self.get(self.k3, self.n3, (a*V + b)*V + c)
        return n2, p2, n3, (n3 + self.B3*p2)/(ctx + self.B3), self.c2[b], ctx

    def followers(self, a, b, top):
        """The tokens seen most often after a b, then after b."""
        out = []
        for keys, counts, base in ((self.k3, self.n3, None if a is None else a*V + b), (self.k2, self.n2, b)):
            if base is not None:
                lo, hi = np.searchsorted(keys, base*V), np.searchsorted(keys, (base + 1)*V)
                best = np.argsort(-counts[lo:hi], kind='stable')[:top]
                out += (keys[lo:hi][best] % V).tolist()
        return out


TABLE = Table(_z['ids'], _z['offsets'])


def before(p, o, path):
    """The two words before the next guess."""
    b = path[-1] if path else p.T[o]
    a = path[-2] if len(path) > 1 else (p.T[o] if path else (p.T[o - 1] if o else None))
    return a, b


# ---------------------------------------------------------------- evidence
_rank = {}


def ranks(p, o, path):
    """The drafter's rank of each word of the branch (32 when unlisted), and its log chance of the last one."""
    key = (p.q, o, path)
    if key not in _rank:
        out, lp = (), 0.0
        if path:
            out, _ = ranks(p, o, path[:-1])
            k = len(path) - 1
            at = np.nonzero(p.ids[o, k] == path[-1])[0]
            out, lp = out + (int(at[0]) if len(at) else LIST,), float(p.lp[o, k, at[0]]) if len(at) else -12.0
        _rank[key] = out, lp
    return _rank[key]


_slot = {}


def drafter(p, o, path, c):
    """The drafter's own view: chance, rank, lead, uncertainty, place, and how the branch got here."""
    k = len(path)
    key = (p.q, o, k)
    if key not in _slot:
        lp = p.lp[o, k]
        rest = max(1 - np.exp(lp).sum(), 1e-4)
        _slot[key] = {int(t): i for i, t in enumerate(p.ids[o, k])}, -(np.exp(lp)*lp).sum() - rest*np.log(rest)
    where, ent = _slot[key]
    x = np.zeros((len(c) + 1, 9), np.float32)
    lp = np.array([p.lp[o, k, where[int(t)]] if int(t) in where else -12.0 for t in c])
    r = np.array([where.get(int(t), LIST) for t in c])
    x[:-1, 0], x[-1, 0] = lp, np.log(max(1 - np.exp(lp[r < LIST]).sum(), 1e-4))
    x[:-1, 1], x[:-1, 2] = r/16, lp - p.lp[o, k, 0]
    x[:, 3], x[:, 4], x[-1, 5] = ent, k/S, 1
    rk, last = ranks(p, o, path)
    x[:, 6], x[:, 7], x[:, 8] = float(all(i == 0 for i in rk)), last, (rk[-1] if rk else 0)/16
    return x


_pair = {}


def pairs(p, o, path, c):
    """How well the word follows the two before it, in the target's own writing."""
    a, b = before(p, o, path)
    key = (a, b, c.tobytes())
    if key not in _pair:
        n2, p2, n3, p3, c2, ctx = TABLE.look(a, b, c)
        p1 = TABLE.p1[c]
        x = np.zeros((len(c) + 1, 8), np.float32)
        x[:-1, 0], x[-1, 0] = np.log(p3), math.log(max(1 - p3.sum(), 1e-4))
        x[:-1, 1], x[:-1, 2] = np.clip(np.log(p3/p1), -10, 10), np.clip(np.log(p2/p1), -10, 10)
        x[:-1, 3], x[:-1, 4] = n2 == 0, n3 == 0
        x[:, 5], x[:, 6], x[:-1, 7] = math.log1p(c2), math.log1p(ctx), np.log(p1)
        _pair[key] = x
    return _pair[key]


class Text:
    """The question and the answer, and what followed each word and pair in them."""

    def __init__(self, p):
        self.n, self.s = len(p.ask), list(p.ask) + list(p.T)
        self.one, self.two, self.at = (collections.defaultdict(list) for _ in range(3))
        for i, w in enumerate(self.s):
            self.at[w].append(i)
            if i:
                self.one[self.s[i - 1]].append(i)
            if i > 1:
                self.two[self.s[i - 2], self.s[i - 1]].append(i)

    def after(self, hits, end):
        hits = hits[:bisect.bisect_left(hits, end)]              # only what is written by now
        return collections.Counter(self.s[i] for i in hits), len(hits), (self.s[hits[-1]] if hits else None)


TEXT, _chat = {p.q: Text(p) for p in PROMPTS}, {}


def chat(p, o, path, c):
    """What the question and the answer so far already hold."""
    a, b = before(p, o, path)
    key = (p.q, o, a, b, c.tobytes())
    if key not in _chat:
        t = TEXT[p.q]
        end = t.n + o + 1
        n2, t2, last2 = t.after(t.one.get(b, []), end)
        n3, t3, last3 = t.after(t.two.get((a, b), []), end) if a is not None else ({}, 0, None)
        x = np.zeros((len(c) + 1, 8), np.float32)
        for j, w in enumerate(c.tolist()):
            x[j, :6] = math.log1p(n2.get(w, 0)), math.log1p(n3.get(w, 0)), w == last2, w == last3, math.log1p(bisect.bisect_left(t.at.get(w, []), end)), n2.get(w, 0)/t2 if t2 else 0.0
        x[:, 6], x[:, 7] = math.log1p(t2), math.log1p(t3)
        _chat[key] = x
    return _chat[key]


class Helper:
    """A small language model's saved scores of the drafter's top 16, after the 63 guesses it read (inputs/pool.pt)."""
    pool = None

    def __init__(self, file):
        self.file, self.f = file, None

    def ready(self):
        if self.f is None:
            f = np.load(HERE/'inputs'/self.file)
            self.f = {k: f[k].astype(np.float32) for k in f.files}
        if Helper.pool is None:
            z = torch.load(HERE/'inputs/pool.pt', weights_only=True)
            Helper.pool = {}
            for q, d in z.items():
                for o, (par, wrd) in enumerate(zip(d['parent'].tolist(), d['word'].tolist())):
                    path, where = [], {}
                    for i, (a, w) in enumerate(zip(par, wrd)):
                        path.append((path[a] if a >= 0 else ()) + (w,))
                        where[path[i]] = i
                    Helper.pool[q, o] = where

    def __call__(self, p, o, path, c):
        """None when the helper never read this branch, so it cannot grow."""
        self.ready()
        k = len(path)
        if not path:
            lp = self.f[f'true_{p.q}'][o, 0]
        elif path in Helper.pool[p.q, o]:
            lp = self.f[f'after_{p.q}'][o, Helper.pool[p.q, o][path]]
        else:
            return None
        return self.columns(lp)

    def true(self, p, o, k):
        """The same after the true words, for training."""
        self.ready()
        return self.columns(self.f[f'true_{p.q}'][o, k])

    @staticmethod
    def columns(lp):
        x = np.zeros((17, 4), np.float32)
        rest = np.log(max(1 - float(np.exp(lp).sum()), 1e-4))
        x[:16, 0], x[16, 0], x[:, 2] = lp, rest, rest
        x[:16, 1], x[:16, 3] = lp - lp.max(), lp == lp.max()
        return x


# ---------------------------------------------------------------- pickers
class Today:
    ms, about = 0.0, "today's tree (DDTree): the drafter's own chances"

    def fit(self, prompts, seed):
        return lambda p, o, path: list(zip(p.lp[o, len(path)].tolist(), p.ids[o, len(path)].tolist()))


class FirstGuess:
    ms, about = 0.0, "a single branch: the drafter's first choice at every slot"

    def fit(self, prompts, seed):
        return lambda p, o, path: [(float(p.lp[o, len(path), 0]), int(p.ids[o, len(path), 0]))]


class Counts:
    ms, about = SCORER_MS, 'word-pair counts at fixed strength (DForkTree), top 16'

    def fit(self, prompts, seed):
        def options(p, o, path):
            k = len(path)
            c, q = p.ids[o, k, :16], np.exp(p.lp[o, k, :16])
            if k:
                a, b = before(p, o, path)
                _, _, _, p3, _, _ = TABLE.look(a, b, c)
                t = np.clip(np.log(p3) - np.log(TABLE.p1[c]), -10, 10)
                w = q*np.exp((.3 if all(i == 0 for i in ranks(p, o, path)[0]) else .6)*t)
                q = w/(max(1 - q.sum(), 0.0) + w.sum())
            return [(math.log(max(q[i], 1e-300)), int(c[i])) for i in np.argsort(-q, kind='stable')]
        return options


class Perfect:
    ms = 0.0

    def __init__(self, top):
        self.top, self.about = top, f'a ceiling: always picks the right word when it is in the drafter\'s top {top}'

    def fit(self, prompts, seed):
        def options(p, o, path):
            k = len(path)
            if list(path) != p.T[o + 1:o + 1 + k] or o + 1 + k > p.last or p.T[o + 1 + k] not in p.ids[o, k, :self.top]:
                return []
            return [(0.0, p.T[o + 1 + k])]
        return options


def top(n):
    return lambda p, o, path: p.ids[o, len(path), :n]


class Judged:
    """A tiny network that turns evidence into chances.  See the top of this file."""

    def __init__(self, about, evidence, candidates=top(16), slots=16, helper=None, ms=SCORER_MS, width=32, epochs=12, lr=3e-3):
        self.about, self.evidence, self.candidates, self.slots, self.helper, self.ms = about, evidence, candidates, slots, helper, ms
        self.width, self.epochs, self.lr, self._data = width, epochs, lr, None

    def columns(self, p, o, path, c, true=False):
        x = [e(p, o, path, c) for e in self.evidence]
        if self.helper:
            x.append(self.helper.true(p, o, len(path)) if true else self.helper(p, o, path, c))
            if x[-1] is None:
                return None
        return np.concatenate(x, 1)

    def examples(self):
        """Every place where the branch is right so far: which candidate is the next word?"""
        if self._data is None:
            X, Y, Q, K = [], [], [], []
            for p in PROMPTS:
                for o in range(p.last):
                    path = ()
                    for k in range(min(S, p.last - o)):
                        c = self.candidates(p, o, path)
                        x = self.columns(p, o, path, c, true=True)
                        at = np.nonzero(c == p.T[o + 1 + k])[0]
                        full = np.zeros((self.slots + 1, x.shape[1]), np.float32)
                        full[:len(c)], full[-1] = x[:-1], x[-1]
                        X.append(full), Y.append(int(at[0]) if len(at) else self.slots), Q.append(p.q), K.append(len(c))
                        if not len(at):
                            break
                        path += (p.T[o + 1 + k],)
            self._data = np.stack(X), np.array(Y), np.array(Q), np.array(K)
        return self._data

    def fit(self, prompts, seed):
        X, Y, Q, K = self.examples()
        use = np.isin(Q, [p.q for p in prompts])
        torch.manual_seed(seed)
        x, y = torch.tensor(X[use]), torch.tensor(Y[use])
        real = torch.arange(self.slots)[None] < torch.tensor(K[use])[:, None]
        real = torch.cat([real, torch.ones(len(y), 1, dtype=torch.bool)], 1)
        n = x.shape[-1]
        flat = x.reshape(-1, n) if bool(real.all()) else x[real]
        mu, sd = flat.mean(0), flat.std(0) + 1e-6
        x = (x - mu)/sd
        w = self.width
        net = torch.nn.Sequential(torch.nn.Linear(n, w), torch.nn.ReLU(), torch.nn.Linear(w, w), torch.nn.ReLU(), torch.nn.Linear(w, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, self.lr, total_steps=self.epochs*math.ceil(len(y)/512))
        whole = bool(real.all())
        for _ in range(self.epochs):
            for i in torch.randperm(len(y)).split(512):
                s = net(x[i])[..., 0]
                loss = torch.nn.functional.cross_entropy(s if whole else s.masked_fill(~real[i], -1e9), y[i])
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        W = [(m.weight.detach().numpy().T, m.bias.detach().numpy()) for m in net if isinstance(m, torch.nn.Linear)]
        mu, sd = mu.numpy(), sd.numpy()

        def options(p, o, path):
            c = self.candidates(p, o, path)
            h = self.columns(p, o, path, c)
            if h is None:
                return []
            h = (h - mu)/sd
            for i, (a, b) in enumerate(W):
                h = h @ a + b
                if i < 2:
                    h = np.maximum(h, 0)
            h = h[:, 0] - h.max()
            h = (h - math.log(np.exp(h).sum()))[:-1]
            return [(float(h[j]), int(c[j])) for j in np.argsort(-h, kind='stable')]
        return options


def helper_ms(past, rows=64):
    """Time of the 4-bit 1B model reading `rows` guesses, from its compiles through lab/price.py (since 2026-12-11).
    `past` 128 is the short cache: a 128-token prefix and 256 slots.  2048 is the cache every other price uses.  The
    log-softmax over the vocabulary is charged; the search for its top tokens is not.  Before the compiles a formula stood
    here (28.08 and 50.48 ms); h39_price.py keeps a copy to reproduce the older files."""
    ms, note = price.helper_ms(BASIS, rows, {128: 256, 2048: 2048}[past])
    assert ms is not None, note
    return ms


PICKERS = {
    'today': Today(), 'first_guess': FirstGuess(), 'counts': Counts(), 'perfect_16': Perfect(16), 'perfect_32': Perfect(32),
    'judge': Judged('the tiny judge: drafter and word pairs', [drafter, pairs]),
    'judge_chat': Judged('the tiny judge, also reading the question and the answer so far', [drafter, pairs, chat]),
    'full_1b': Judged('the judge with the full Llama 3.2 1B\'s scores', [drafter, pairs, chat], helper=Helper('full_1b.npz'), ms=SCORER_MS + helper_ms(2048)),
    'squeezed_1b': Judged('the judge with the 4-bit 1B that looks back 128 words', [drafter, pairs, chat], helper=Helper('squeezed_1b.npz'), ms=SCORER_MS + helper_ms(128)),
}


# ---------------------------------------------------------------- tried 2026-12-09, after the folder was made
def more(p, o, path):
    """The drafter's top 32, plus what usually follows here in the target's writing and in this conversation."""
    a, b = before(p, o, path)
    t = TEXT[p.q]
    end = t.n + o + 1
    new = TABLE.followers(a, b, 8) + [w for w, _ in t.after(t.one.get(b, []), end)[0].most_common(4)]
    have = p.ids[o, len(path)]
    return np.array(list(dict.fromkeys(have.tolist() + new))[:56], np.int64)


def look(p, o, path, c):
    """Neighbouring slots: is this word listed one slot early or late, does it repeat, and does anything in the next slot
    follow it well?  Also how long a stretch just written appears earlier, followed by this word."""
    k = len(path)
    a, b = before(p, o, path)
    x = np.zeros((len(c) + 1, 5), np.float32)
    for col, j in ((0, k - 1), (1, k + 1)):
        if 0 <= j < S:
            d = dict(zip(p.ids[o, j].tolist(), p.lp[o, j].tolist()))
            x[:-1, col] = [max(d.get(int(w), -12.0), -12.0) for w in c]
        else:
            x[:-1, col] = -12.0
    x[:-1, 2] = c == b
    if k + 1 < S:
        nxt, q = p.ids[o, k + 1, :8], np.exp(p.lp[o, k + 1, :8])
        n = TABLE.get(TABLE.k2, TABLE.n2, (c[:, None]*V + nxt[None]).reshape(-1)).reshape(len(c), 8)
        follow = (n + 20*TABLE.p1[nxt])/(TABLE.c2[c][:, None] + 20)
        x[:-1, 3] = np.log((q*np.minimum(follow/TABLE.p1[nxt], 1e4)).sum(1) + 1e-3)
    t = TEXT[p.q]
    now = t.s[:t.n + o + 1]
    run = list(now[-8:]) + list(path)
    for i in t.one.get(b, []):
        if i < len(now):
            m = 0
            while m < 8 and m < len(run) and i - 1 - m >= 0 and now[i - 1 - m] == run[-1 - m]:
                m += 1
            for j in np.nonzero(c == now[i])[0]:
                x[j, 4] = max(x[j, 4], m)
    return x


BASE = [drafter, pairs, chat]
PICKERS.update({
    'judge_32': Judged('judge_chat choosing from the drafter\'s top 32', BASE, top(32), 32),
    'judge_more': Judged('judge_chat choosing from the top 32 plus words the table and the chat suggest', BASE, more, 56),
    'judge_look': Judged('judge_chat that also looks at the neighbouring slots', BASE + [look]),
    'judge_wide': Judged('judge_chat with a network four times as wide', BASE, width=128),
    'judge_best': Judged('top 32 plus suggestions, neighbouring slots, wider network', BASE + [look], more, 56, width=64),
})


def ahead(p, o, path, c):
    """look, with a longer view: the next slot judged after both words, and the slot after that through the best next word."""
    k = len(path)
    a, b = before(p, o, path)
    x = np.zeros((len(c) + 1, 4), np.float32)
    x[:-1, 0] = x[:-1, 1] = -3.0
    if k + 1 < S:
        n1, q1 = p.ids[o, k + 1, :8], np.exp(p.lp[o, k + 1, :8])
        p1 = TABLE.p1[n1]
        two = (TABLE.get(TABLE.k2, TABLE.n2, (c[:, None]*V + n1[None]).reshape(-1)).reshape(len(c), 8) + 20*p1)/(TABLE.c2[c][:, None] + 20)
        n3 = TABLE.get(TABLE.k3, TABLE.n3, ((b*V + c)[:, None]*V + n1[None]).reshape(-1)).reshape(len(c), 8)
        j = np.minimum(np.searchsorted(TABLE.k3c, b*V + c), len(TABLE.k3c) - 1)
        ctx = np.where(TABLE.k3c[j] == b*V + c, TABLE.n3c[j], 0)[:, None]
        tri = (n3 + 60*two)/(ctx + 60)
        good = q1*np.minimum(tri/p1, 1e4)
        x[:-1, 0], x[:-1, 2] = np.log(good.sum(1) + 1e-3), np.log(tri.max(1) + 1e-6)
        if k + 2 < S:
            n2, q2 = p.ids[o, k + 2, :8], np.exp(p.lp[o, k + 2, :8])
            best = n1[good.argmax(1)]
            f = (TABLE.get(TABLE.k2, TABLE.n2, (best[:, None]*V + n2[None]).reshape(-1)).reshape(len(c), 8) + 20*TABLE.p1[n2])/(TABLE.c2[best][:, None] + 20)
            x[:-1, 1] = np.log((q2*np.minimum(f/TABLE.p1[n2], 1e4)).sum(1) + 1e-3)
        x[:-1, 3] = np.log(q1[good.argmax(1)] + 1e-6)
    return x


PICKERS.update({
    'judge_look_wide': Judged('neighbouring slots, wider network', BASE + [look], width=128),
    'judge_ahead': Judged('neighbouring slots and two slots ahead', BASE + [look, ahead]),
    'judge_ahead_wide': Judged('neighbouring slots and two slots ahead, wider network', BASE + [look, ahead], width=128),
    'squeezed_1b_look': Judged('the squeezed 1B, with neighbouring slots', BASE + [look], helper=Helper('squeezed_1b.npz'), ms=SCORER_MS + helper_ms(128)),
    'squeezed_1b_ahead_wide': Judged('the squeezed 1B, neighbouring slots and two ahead, wider network', BASE + [look, ahead], helper=Helper('squeezed_1b.npz'), ms=SCORER_MS + helper_ms(128), width=128),
})


# ---------------------------------------------------------------- card H39: the 1B adds its own guesses (2026-12-09)
class Grown:
    """Where the first picker has no chances for a branch (its helper never read it), the second picker's are used, so
    the branch can still grow."""

    def __init__(self, about, first, second):
        self.about, self.first, self.second, self.ms = about, first, second, first.ms

    def fit(self, prompts, seed):
        a, b = self.first.fit(prompts, seed), self.second.fit(prompts, seed)
        return lambda p, o, path: a(p, o, path) or b(p, o, path)


class Unlisted:
    """A ceiling for card H39.  The base picker, and wherever the branch is right so far, the helper has read it and the
    right next token is outside the drafter's top 16, that token is offered as a sure guess.  Peeks at the answer."""

    def __init__(self, about, base):
        self.about, self.base, self.ms = about, base, base.ms

    def fit(self, prompts, seed):
        a = self.base.fit(prompts, seed)

        def options(p, o, path):
            got, k = a(p, o, path), len(path)
            if got and list(path) == p.T[o + 1:o + 1 + k] and o + 1 + k <= p.last and p.T[o + 1 + k] not in p.ids[o, k, :16]:
                return [(0.0, p.T[o + 1 + k])] + got
            return got
        return options


PICKERS.update({
    'suggest_ceiling': Unlisted('a ceiling: squeezed_1b, with every right token outside the top 16 suggested; a suggestion cannot grow', PICKERS['squeezed_1b']),
    'suggest_grow_ceiling': Grown('a ceiling: the same, and unread branches grow by judge_chat', Unlisted('', PICKERS['squeezed_1b']), PICKERS['judge_chat']),
})


class Suggester(Helper):
    """The squeezed 1B's scores of the drafter's top 16, and its own best tokens after each guess it read
    (inputs/suggest_1b.npz, from helper_modal.py).  Its top `own` join the candidates."""

    def __init__(self, file, own=4):
        super().__init__(file)
        self.own, self.teaching = own, False

    def ready(self):
        if self.f is None:
            f = np.load(HERE/'inputs'/self.file)
            self.f = {k: f[k].astype(np.int64 if '_ids_' in k else np.float32) for k in f.files}
        super().ready()

    def lists(self, p, o, k, path=None):
        """(candidates, the 1B's log chance of each): the drafter's top 16, then the 1B's own best that are not among
        them.  With no path, after the true words (training, and the round's first guess).  None for a branch never read."""
        self.ready()
        if path:
            if path not in Helper.pool[p.q, o]:
                return None
            i = Helper.pool[p.q, o][path]
            lp, ids, own = self.f[f'after_{p.q}'][o, i], self.f[f'own_ids_{p.q}'][o, i], self.f[f'own_lp_{p.q}'][o, i]
        else:
            lp, ids, own = self.f[f'true_{p.q}'][o, k], self.f[f'ownt_ids_{p.q}'][o + k], self.f[f'ownt_lp_{p.q}'][o + k]
        base = p.ids[o, k, :16]
        new = [j for j in range(self.own) if ids[j] not in base]
        return np.concatenate([base, ids[new]]), np.concatenate([lp, own[new]])

    def candidates(self, p, o, path):
        got = self.lists(p, o, len(path), None if self.teaching else path)
        return p.ids[o, len(path), :16] if got is None else got[0]

    def __call__(self, p, o, path, c):
        got = self.lists(p, o, len(path), path)
        return None if got is None else self.columns(got[1])

    def true(self, p, o, k):
        return self.columns(self.lists(p, o, k)[1])

    @staticmethod
    def columns(lp):
        x = np.zeros((len(lp) + 1, 4), np.float32)
        rest = np.log(max(1 - float(np.exp(lp).sum()), 1e-4))
        x[:-1, 0], x[-1, 0], x[:, 2] = lp, rest, rest
        x[:-1, 1], x[:-1, 3] = lp - lp.max(), lp == lp.max()
        return x


class Suggesting(Judged):
    """A judge whose candidates are the drafter's top 16 plus the helper's own best."""

    def __init__(self, about, evidence, helper, **kw):
        super().__init__(about, evidence, helper.candidates, 16 + helper.own, helper, **kw)

    def examples(self):
        self.helper.teaching = True                                # candidates after the true words, as the scores are
        try:
            return super().examples()
        finally:
            self.helper.teaching = False


PICKERS['suggest_1b'] = Suggesting("the squeezed 1B, whose own top 4 tokens join the drafter's top 16; a suggested token cannot grow", BASE, Suggester('suggest_1b.npz'), ms=SCORER_MS + helper_ms(128))
PICKERS.update({
    'suggest_1b_grow': Grown('suggest_1b, and branches the 1B has not read grow by judge_chat', PICKERS['suggest_1b'], PICKERS['judge_chat']),
    'squeezed_1b_grow': Grown('squeezed_1b, and branches the 1B has not read grow by judge_chat', PICKERS['squeezed_1b'], PICKERS['judge_chat']),
})


PICKERS['today_sized'] = Today()                                  # today's tree; fresh.py scores it with the size rule as a second baseline


# ---------------------------------------------------------------- a TreeGraft-style baseline (2026-12-11, card H39)
class Grafted:
    """A baseline after TreeGraft (lab/papers/treegraft-adaptive-multi-drafter-graftin.md), on our drafter and saved 1B.
    Where the 1B has read a branch, its own chances replace the drafter's for the drafter's top 16 and its own top `own`
    tokens join them; where it has not, the drafter's chances stand, so such branches still grow.  Guesses are ranked by
    the chance of the whole path, with no trained judge.  Nothing is fitted.  `ms` charges one 1B pass over 64 rows, as for
    the champion; treegraft.py also charges TreeGraft's own call pattern."""

    def __init__(self, own=10, grow_unread=True):
        self.helper, self.ms, self.grow_unread = Suggester('suggest_1b.npz', own), SCORER_MS + helper_ms(128), grow_unread
        self.about = (f"TreeGraft-style baseline: the 1B's chances replace the drafter's where it read, its top {own} join, no judge"
                      + ('' if grow_unread else '; branches the 1B did not read do not grow'))

    def fit(self, prompts, seed):
        drafter_only = Today().fit(prompts, seed)

        def options(p, o, path):
            got = self.helper.lists(p, o, len(path), path)
            if got is None:
                return drafter_only(p, o, path) if self.grow_unread else []
            c, lp = got
            return [(float(lp[j]), int(c[j])) for j in np.argsort(-lp, kind='stable')]
        return options


PICKERS.update({'treegraft_1b': Grafted(10), 'treegraft_1b_m4': Grafted(4)})
PICKERS.update({'treegraft_1b_read': Grafted(10, grow_unread=False), 'treegraft_1b_m4_read': Grafted(4, grow_unread=False)})   # 2026-12-11, second adaptation
