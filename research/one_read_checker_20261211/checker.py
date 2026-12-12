#!/usr/bin/env python3
"""Card H35: the one-read checker, as a model.  Pure torch.  Nothing here loads a language model or saved data.

    python3 research/one_read_checker_20261211/checker.py --self-test     random tensors, one thread, a few seconds
    python3 research/one_read_checker_20261211/checker.py --sizes         writes sizes.json: a count of numbers, no price

What it is.  One transformer layer that reads every row of a draft tree in a single pass and says, for each row, which
token the 4-bit target will write next.  A row is the round's first token or one guess.  The checker never reads the
conversation.  It reads what is already on the chip after the drafter has run:

  word          the target's input embedding of the row's own token
  slot states   the drafter's 12 final states, one for each slot of the block (they hold what the answer is about)
  last state    the target's state at the last committed token (the deepest layer the drafter taps)
  the branch    a row looks at its ancestors, at the 12 slot states and at the last state, and at nothing else

For each row it scores the drafter's CANDS best tokens of the row's next slot, plus "none of these".  The score of a
candidate is the row's output dotted with that candidate's row of the target's output head, added to the drafter's own
log chance.  The output projection starts at zero, so an untrained checker returns the drafter's list unchanged: it can
only learn a correction.  Only CANDS rows of the head are read for a slot, never the whole head (as in Weaver).

`states=False` is the control of the card: the same model with words only.  If it does as well, the mechanism is wrong.
`q` is a fake quantizer; when set, every linear input, both operands of the two attention products and the head input
pass through it, the way tools/eagle3_quantization.py treats the target.
"""
import math
import sys

import torch
from torch import nn
from torch.nn import functional as F

SLOTS = 12                                                          # slots of a DFlash block
CANDS = 128                                                         # the drafter's tokens kept for each slot
LOW = -50.0                                                         # a log chance for "not scored", as in helper_modal.py


def rms(x, eps=1e-6):
    return x*torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


class Norm(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n))

    def forward(self, x):
        return rms(x)*self.weight


class Checker(nn.Module):
    def __init__(self, width=1024, hidden=4096, states=True, slots=SLOTS, head_dim=64):
        super().__init__()
        assert width % head_dim == 0
        self.width, self.hidden, self.states, self.slots, self.heads = width, hidden, states, slots, width//head_dim
        lin = lambda i, o: nn.Linear(i, o, bias=False)
        self.word, self.depth = lin(hidden, width), nn.Embedding(slots + 1, width)
        if states:
            self.slot, self.last, self.place = lin(hidden, width), lin(hidden, width), nn.Embedding(slots + 1, width)
        self.norm1, self.norm2, self.norm3 = Norm(width), Norm(width), Norm(width)
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = lin(width, width), lin(width, width), lin(width, width), lin(width, width)
        self.gate, self.up, self.down = lin(width, 2*width), lin(width, 2*width), lin(2*width, width)
        self.out, self.none = lin(width, hidden), nn.Linear(width, 1)
        self.mix = nn.Parameter(torch.ones(()))                    # weight of the drafter's own log chance
        self.q = None
        for w in (self.out.weight, self.none.weight, self.none.bias):
            nn.init.zeros_(w)                                      # untrained, the checker is the drafter's list

    def _q(self, x, axis=-1):
        return x if self.q is None else self.q(x, axis)

    def numbers(self):
        """Weights a round reads from memory, and the rows of the target's tables it gathers (CANDS a slot, 64 rows)."""
        own = sum(p.numel() for p in self.parameters())
        return {'weights': own, 'gathered_head_rows': self.slots*CANDS*self.hidden, 'gathered_word_rows': 64*self.hidden}

    def attend(self, x, keys, see):
        B, R, W = x.shape
        K, H = keys.shape[1], self.heads
        q = self.q_proj(self._q(x)).view(B, R, H, -1).transpose(1, 2)
        k = self.k_proj(self._q(keys)).view(B, K, H, -1).transpose(1, 2)
        v = self.v_proj(self._q(keys)).view(B, K, H, -1).transpose(1, 2)
        a = torch.matmul(self._q(q), self._q(k.transpose(-1, -2), -2))/math.sqrt(q.shape[-1])
        a = a.masked_fill(~see[:, None], float('-inf')).softmax(-1)
        y = torch.matmul(self._q(a), self._q(v, -2)).transpose(1, 2).reshape(B, R, W)
        return self.o_proj(self._q(y))

    def forward(self, word, depth, visible, cand_head, cand_lp, slot_states=None, last_state=None):
        """word [B, R, hidden]: embedding of each row's own token.  depth [B, R]: 0 for the round's first token, 1 to 12
        for a guess.  visible [B, R, R]: True where row i may look at row j (its ancestors and itself).
        cand_head [B, S, C, hidden]: the head's rows for each slot's candidates.  cand_lp [B, S, C]: the drafter's log
        chance of each.  slot_states [B, S, hidden], last_state [B, hidden].
        Returns [B, R, C + 1]: scores of the row's next token among its slot's candidates, then "none of these"."""
        B, R = depth.shape
        S, C = cand_lp.shape[1:]
        slot = depth.clamp(max=self.slots - 1)                     # the slot a row predicts; a row at depth 12 has none
        x = self.word(self._q(rms(word.float()))) + self.depth(depth)
        keys, see = x, visible
        if self.states:
            s = self.slot(self._q(rms(slot_states.float())))
            x = x + s.gather(1, slot[..., None].expand(-1, -1, self.width))
            context = torch.cat([self.last(self._q(rms(last_state.float())))[:, None], s], 1) + self.place.weight[None]
            keys = torch.cat([context, x], 1)
            see = torch.cat([visible.new_ones(B, R, S + 1), visible], 2)
        h = x + self.attend(self.norm1(x), self.norm1(keys), see)
        m = self._q(self.norm2(h))
        h = self.norm3(h + self.down(self._q(F.silu(self.gate(m))*self.up(m))))
        out = self._q(self.out(self._q(h)))                        # [B, R, hidden]: what the head's rows are dotted with
        table = cand_head.flatten(1, 2).transpose(1, 2)            # [B, hidden, S*C]
        scores = torch.bmm(out.to(table.dtype), table).float().view(B, R, S, C)
        mine = lambda t: t.gather(1, slot.view(B, R, *[1]*(t.dim() - 2)).expand(-1, -1, *t.shape[2:]))
        lp = cand_lp.float()
        scores = scores.gather(2, slot[..., None, None].expand(-1, -1, 1, C))[:, :, 0] + self.mix*mine(lp)
        rest = torch.log((1 - lp.exp().sum(-1)).clamp(min=1e-4))   # what the drafter leaves outside its list, by slot
        none = self.none(self._q(h))[..., 0] + self.mix*mine(rest)
        return torch.cat([scores, none[..., None]], -1)


# ---------------------------------------------------------------- rows
def tree_rows(first, parent, depth, word):
    """The 64 rows of every position of one answer, from the bench's pool layout (inputs/pool.pt).
    first [n]: the round's first token.  parent, depth, word [n, N]: each guess's parent (-1: the first token), its
    depth 1 to 12 and its token; a parent always comes before its children.
    Returns tokens [n, N + 1], depth [n, N + 1] and visible [n, N + 1, N + 1] with row 0 the first token."""
    n, N = word.shape
    tokens = torch.cat([first[:, None], word], 1)
    deep = torch.cat([torch.zeros_like(depth[:, :1]), depth], 1)
    visible = torch.eye(N + 1, dtype=torch.bool, device=word.device).repeat(n, 1, 1)
    visible[:, :, 0] = True
    for i in range(N):
        rows = torch.nonzero(parent[:, i] >= 0)[:, 0]
        visible[rows, i + 1] |= visible[rows, parent[rows, i] + 1]
    return tokens, deep, visible


def chain_rows(n, rows=SLOTS, device=None):
    """Depths and visibility of a single branch: row k is the token k places after the round's first one."""
    depth = torch.arange(rows, device=device)[None].expand(n, -1)
    return depth, torch.ones(rows, rows, dtype=torch.bool, device=device).tril()[None].expand(n, -1, -1)


def labels(want, cand):
    """Where each wanted token sits among its slot's candidates.  want [..., S], cand [..., S, C]; -1 stays -1 (nothing
    to predict), and C means "none of these"."""
    hit = want[..., None] == cand
    at = torch.where(hit.any(-1), hit.float().argmax(-1), torch.full_like(want, cand.shape[-1]))
    return torch.where(want < 0, want, at)


def bench_scores(logp, cand, saved, top=16):
    """What the tree picker's bench reads.  logp [n, R, C + 1]: log chances from the checker.  cand [n, R, C]: the
    candidates of each row's slot.  saved [n, R, 16]: the bench's own list of the drafter's top 16 for that slot.
    Returns the log chance of each saved token (LOW when it is not a candidate), and the checker's best `top` candidates
    that are NOT among the saved 16, as (ids, log chances): the tokens it would add to the tree."""
    hit = saved[..., :, None] == cand[..., None, :]
    lp = logp[..., :-1].gather(-1, hit.float().argmax(-1)).masked_fill(~hit.any(-1), LOW)
    best = logp[..., :-1].masked_fill(hit.any(-2), float('-inf')).topk(top, -1)
    return lp, cand.gather(-1, best.indices), best.values.clamp(min=LOW)


# ---------------------------------------------------------------- self-test
def self_test():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    B, H, W, S, C, V = 3, 128, 64, SLOTS, 20, 500
    head, emb = torch.randn(V, H)*.1, torch.randn(V, H)*.1
    cand = torch.stack([torch.stack([torch.randperm(V)[:C] for _ in range(S)]) for _ in range(B)])       # [B, S, C]
    lp = (torch.randn(B, S, C)*2).sort(-1, descending=True).values.log_softmax(-1) - .3                   # leaves mass outside
    states, last = torch.randn(B, S, H), torch.randn(B, H)
    ok = True

    def say(name, good, detail=''):
        nonlocal ok
        ok &= bool(good)
        print('ok  ' if good else 'BAD ', name, detail)

    for with_states in (True, False):
        net = Checker(W, H, with_states, head_dim=16)
        tokens = torch.randint(0, V, (B, S))
        depth, vis = chain_rows(B)
        run = lambda t, d, v: net(emb[t], d, v, head[cand], lp, states, last)
        out = run(tokens, depth, vis)
        want = torch.cat([lp, torch.log((1 - lp.exp().sum(-1)).clamp(min=1e-4))[..., None]], -1)
        say(f'states={with_states}: untrained, the scores are the drafter\'s list', out.shape == (B, S, C + 1) and torch.allclose(out, want, atol=1e-5))
        for p in (net.out.weight, net.none.weight):
            nn.init.normal_(p, std=.05)
        out = run(tokens, depth, vis)
        # the same branch laid out as a tree with two wrong side branches must give the same scores on the branch
        parent = torch.tensor([[-1, 0, 1, -1, 3, 0, 5]]).expand(B, -1)
        deep = torch.tensor([[1, 2, 3, 1, 2, 2, 3]]).expand(B, -1)
        word = torch.stack([tokens[:, 1], tokens[:, 2], tokens[:, 3], torch.randint(0, V, (B,)), torch.randint(0, V, (B,)), torch.randint(0, V, (B,)), torch.randint(0, V, (B,))], 1)
        t, d, v = tree_rows(tokens[:, 0], parent, deep, word)
        tree = run(t, d, v)
        say(f'states={with_states}: a branch scores the same inside a tree', torch.allclose(tree[:, :4], out[:, :4], atol=1e-4), f'largest gap {(tree[:, :4] - out[:, :4]).abs().max():.2e}')
        say(f'states={with_states}: a row sees only its ancestors', v[0, 5].tolist() == [True, False, False, False, True, True, False, False] and v[0, 7].tolist() == [True, True, False, False, False, False, True, True])
        moved = word.clone()
        moved[:, 3:5] = (moved[:, 3:5] + 1) % V                    # change the side branch 3 -> 4; rows 0-3 and 6-7 must not move
        other = run(*tree_rows(tokens[:, 0], parent, deep, moved)[:1], d, v)
        same = [0, 1, 2, 3, 6, 7]
        say(f'states={with_states}: a side branch does not leak', torch.allclose(other[:, same], tree[:, same], atol=1e-5) and not torch.allclose(other[:, 4:6], tree[:, 4:6], atol=1e-5))
        want = torch.randint(0, V, (B, S))
        want[:, :6] = cand[:, :6, 3]
        want[0, -2:] = -1
        y = labels(want, cand)
        say(f'states={with_states}: labels', bool((y[:, :6] == 3).all()) and y[0, -1] == -1 and bool(((y[1:, 6:] == C) | (cand[1:, 6:] == want[1:, 6:, None]).any(-1)).all()))
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
        first = None
        for _ in range(60):
            loss = F.cross_entropy(run(tokens, depth, vis)[y >= 0], y[y >= 0])
            first = first or loss.item()
            opt.zero_grad()
            loss.backward()
            opt.step()
        say(f'states={with_states}: it learns', loss.item() < .5*first and all(torch.isfinite(p).all() for p in net.parameters()), f'loss {first:.3f} -> {loss.item():.3f}')
        with torch.no_grad():
            plain, calls = run(tokens, depth, vis), []
            net.q = lambda x, axis=-1: (calls.append(axis), x)[1]
            say(f'states={with_states}: a quantizer that changes nothing changes nothing', torch.equal(run(tokens, depth, vis), plain))
            say(f'states={with_states}: every linear input and both attention products pass through it', calls.count(-2) == 2 and len(calls) == (16 if with_states else 14), f'{len(calls)} calls')
            net.q = lambda x, axis=-1: (x*8).round()/8
            say(f'states={with_states}: a coarse quantizer moves the scores', not torch.allclose(run(tokens, depth, vis), plain, atol=1e-3))
        net.q = None
        logp = run(t, d, v).log_softmax(-1)
        rows_cand = cand.gather(1, d.clamp(max=S - 1)[..., None].expand(-1, -1, C))
        saved = rows_cand[..., :16].clone()
        saved[..., 15] = V + 7                                     # a token the candidates lack
        got, ids, val = bench_scores(logp, rows_cand, saved, top=3)
        rest = logp[..., 15:C]                                     # candidates 15 and up are outside the saved list
        say(f'states={with_states}: bench scores', torch.allclose(got[..., :15], logp[..., :15]) and bool((got[..., 15] == LOW).all())
            and torch.equal(val, rest.topk(3, -1).values) and torch.equal(ids, rows_cand[..., 15:].gather(-1, rest.topk(3, -1).indices)))
    print('numbers at width 1024:', Checker(1024).numbers(), ' words only:', Checker(1024, states=False).numbers()['weights'])
    print('self-test', 'passed' if ok else 'FAILED')
    return 0 if ok else 1


def sizes():
    """sizes.json: how many numbers each version of the checker holds and gathers.  Counting only; nothing is priced."""
    import json
    from pathlib import Path
    out = {'what': 'numbers a round reads: the checker\'s own weights, the rows of the target\'s output head it gathers (12 slots of 128 candidates) and the 64 rows\' word embeddings; '
                   'hidden size 4096 as Llama-3.1-8B; a count, not a price', 'versions': {}}
    for name, width, states in (('w256', 256, True), ('w1024', 1024, True), ('w2048', 2048, True), ('w1024_words', 1024, False)):
        n = Checker(width, states=states).numbers()
        out['versions'][name] = dict(n, width=width, reads_states=states, all=sum(n.values()), all_millions=round(sum(n.values())/1e6, 1), megabytes_at_4_bits=round(sum(n.values())/2/2**20, 1))
    Path(__file__).with_name('sizes.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    sys.exit(self_test() if '--self-test' in sys.argv else sizes() if '--sizes' in sys.argv else print(__doc__))
