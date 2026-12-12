#!/usr/bin/env python3
"""Card H35: the three steps of the checker's run (record, train, score) as plain functions.

checker_modal.py runs them on Modal with the 4-bit target and drafter.  Here they can be run dry:

    OMP_NUM_THREADS=1 python3 research/one_read_checker_20261211/steps.py --dry      one thread, under a minute

The dry run uses a toy target and a toy drafter with random weights and a few hundred made-up tokens.  It loads no
language model and none of the saved data, and it says nothing about the checker.  It is there to catch wrong indexing
before a GPU is paid for: the toy target writes its own answers, so the one-pass reading must agree with them token for
token, a recorded label must be the next token of the text, the drafter lists must come back identical, and the files
must have the shape the tree picker's bench reads.

Every model call is a raw forward pass.  Nothing here calls generate().
"""
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import checker as ck  # noqa: E402

DEV = 'cuda'
SLOTS, SEED = ck.SLOTS, 20261211


def clock():
    if DEV == 'cuda':
        torch.cuda.synchronize()
    return time.monotonic()


def draft_pass(draft, target, features, root):
    """One DFlash block pass, the call of tools/future_feature_probe.native_logits: the 12 slots' final states and logits."""
    ids = torch.tensor([[root] + [draft.mask_token_id]*SLOTS], device=DEV)
    positions = torch.arange(features.shape[1] + SLOTS + 1, device=DEV)[None]
    hidden = draft(target_hidden=features, noise_embedding=target.get_input_embeddings()(ids), position_ids=positions, use_cache=False)
    return hidden[0, 1:], target.lm_head(hidden[:, 1:])[0]


def read(target, draft, sequence):
    """The target reads a whole sequence in one pass: the states the drafter taps, and its next token after each position."""
    out = target(torch.tensor([sequence], device=DEV), output_hidden_states=True)
    return torch.cat([out.hidden_states[j + 1] for j in draft.target_layer_ids], -1), out.logits[0].argmax(-1)


# ---------------------------------------------------------------- 1. record
def record(cfg, target, draft, tokenizer, text, questions, folder, started, say, commit):
    """Places in saved answers: what the drafter said there, and what the target would write.  Resumes by shard."""
    from tools.future_feature_probe import prompt_ids, topk_with_argmax_first
    z = np.load(text)
    ids, off, source = z['ids'].astype(np.int64), z['offsets'], z['source'].tolist()
    items = json.loads(Path(questions).read_text())
    assert len(items) == len(off) - 1 and all(a == b for (a, _), b in zip(items, source)), 'the questions do not line up with the saved answers'
    order = np.random.default_rng(SEED).permutation(len(items))[:cfg['answers']].tolist()
    hidden, shard = target.config.hidden_size, cfg['shard']
    folder.mkdir(parents=True, exist_ok=True)
    for s in range(0, len(order), shard):
        path = folder/f'shard_{s//shard:04d}.pt'
        if path.with_suffix('.json').exists():
            continue
        if time.monotonic() - started > cfg['record_until']:
            say(f'recording stopped at {s} answers to leave time for training and scoring')
            break
        keep = {k: [] for k in ('states', 'last', 'cand', 'cand_lp', 'rows', 'want', 'answer', 'offset')}
        note = {'answers_read': 0, 'dropped_long_or_short': 0, 'dropped_not_followed': 0, 'places': 0, 'target_seconds': 0.0, 'drafter_seconds': 0.0, 'agreement': [], 'opening': []}
        for i in order[s:s + shard]:
            p_ids = prompt_ids(tokenizer, items[i][1], 'user_only')[0].tolist()
            answer = ids[off[i]:off[i + 1]][:cfg['cap']].tolist()
            if len(p_ids) > 1024 or len(answer) < 4:
                note['dropped_long_or_short'] += 1
                continue
            t = clock()
            feats, choice = read(target, draft, p_ids + answer)
            note['target_seconds'] += clock() - t
            p, L = len(p_ids), len(p_ids) + len(answer)
            same = (choice[p - 1:L - 1] == torch.tensor(answer, device=DEV)).float()
            agree, opening = float(same.mean()), float(same[:8].mean())    # a wrong question shows in the answer's first tokens
            note['answers_read'] += 1
            note['agreement'].append(round(agree, 4))
            note['opening'].append(round(opening, 4))
            if agree < cfg['min_agree'] or opening < .5:
                note['dropped_not_followed'] += 1
                continue
            sequence = torch.tensor(p_ids + answer, device=DEV)
            places = np.sort(np.random.default_rng([SEED, i]).choice(len(answer) - 1, size=min(cfg['places'], len(answer) - 1), replace=False))
            for o in places.tolist():
                end = p + o                                         # the round's first token is sequence[end]
                t = clock()
                st, lg = draft_pass(draft, target, feats[:, :end], answer[o])
                c_ids, c_lp, _ = topk_with_argmax_first(lg, ck.CANDS)
                note['drafter_seconds'] += clock() - t
                k = min(SLOTS, L - end)                             # row j is the token sequence[end + j]; it predicts the token after it
                rows, want = torch.zeros(SLOTS, dtype=torch.int32), torch.full((SLOTS,), -1, dtype=torch.int32)
                rows[:k], want[:k] = sequence[end:end + k].int().cpu(), choice[end:end + k].int().cpu()
                for name, value in (('states', st.half().cpu()), ('last', feats[0, end - 1, -hidden:].half().cpu()), ('cand', c_ids.int().cpu()),
                                    ('cand_lp', c_lp.half().cpu()), ('rows', rows), ('want', want), ('answer', torch.tensor(i)), ('offset', torch.tensor(o))):
                    keep[name].append(value)
                note['places'] += 1
            del feats, choice
        if keep['states']:
            torch.save({k: torch.stack(v) for k, v in keep.items()}, path)
        path.with_suffix('.json').write_text(json.dumps(note))
        commit()
        say(f'recorded {min(s + shard, len(order))} of {len(order)} answers: {note["places"]} places, target {note["target_seconds"]:.0f} s, drafter {note["drafter_seconds"]:.0f} s')
    notes = [json.loads(p.read_text()) for p in sorted(folder.glob('shard_*.json'))]
    if not notes:
        return {}
    agreement, opening = sorted(a for n in notes for a in n['agreement']), [a for n in notes for a in n['opening']]
    total = {k: round(sum(n[k] for n in notes), 2) for k in notes[0] if k not in ('agreement', 'opening')}
    if agreement:
        total.update(agreement_median=agreement[len(agreement)//2], agreement_tenth_percentile=agreement[len(agreement)//10],
                     first_8_tokens_agreement_mean=round(sum(opening)/len(opening), 4),
                     target_seconds_an_answer=round(total['target_seconds']/max(1, total['answers_read']), 3),
                     drafter_seconds_a_place=round(total['drafter_seconds']/max(1, total['places']), 4))
    later = [n for n in notes[1:] if n['places']]                   # the first shard holds the one-time warm-up of the compiled kernels
    if later:
        total['after_the_first_shard'] = {'target_seconds_an_answer': round(sum(n['target_seconds'] for n in later)/sum(n['answers_read'] for n in later), 4),
                                          'drafter_seconds_a_place': round(sum(n['drafter_seconds'] for n in later)/sum(n['places'] for n in later), 4)}
    return total


# ---------------------------------------------------------------- 2. train
def train(cfg, target, folder, out, say, commit, started=None):
    """The checkers of cfg['models'], each kept at its best epoch on held-out answers.  Returns (report, {name: model}).
    The first model is always trained.  With `started` given, a later one is skipped if the job is past
    cfg['train_start_by'] seconds, and any model stops at the end of an epoch past cfg['train_stop_by'], so that the
    scoring step keeps its time.  Both are written into the report."""
    shards = sorted(folder.glob('shard_*.pt'))
    assert shards, 'nothing was recorded'
    late = lambda key: started is not None and time.monotonic() - started > cfg.get(key, float('inf'))
    parts = [{k: v.to(DEV) for k, v in torch.load(p, weights_only=True).items()} for p in shards]
    data = {k: torch.cat([d[k] for d in parts]) for k in parts[0]}
    del parts
    answers = torch.unique(data['answer'])
    held = answers[torch.randperm(len(answers), generator=torch.Generator().manual_seed(SEED))[:max(1, len(answers)//20)].to(DEV)]
    is_held = torch.isin(data['answer'], held)
    fit, test = torch.nonzero(~is_held)[:, 0], torch.nonzero(is_held)[:, 0]
    head, emb = target.lm_head.weight, target.get_input_embeddings().weight
    cand_all = data['cand'].long()
    y_all = ck.labels(data['want'].long(), cand_all)
    C = cand_all.shape[-1]
    ok = y_all >= 0
    within = {f'top_{n}': round(float(((y_all < n) & ok).sum()/ok.sum()), 4) for n in (1, 4, 16, 32, 64, 128)}
    by_slot = {f'top_{n}': [round(float(((y_all[:, k] < n) & ok[:, k]).sum()/ok[:, k].sum().clamp(min=1)), 4) for k in range(SLOTS)] for n in (1, 16, 128)}
    report = {'places': int(len(data['answer'])), 'answers': int(len(answers)), 'held_out_answers': int(len(held)), 'held_out_places': int(len(test)),
              'the_targets_token_is_in_the_drafters': within, 'by_slot': by_slot, 'models': {}}

    def batch(ix):
        cand = cand_all[ix]
        return dict(word=emb[data['rows'][ix].long()], cand_head=head[cand], cand_lp=data['cand_lp'][ix], slot_states=data['states'][ix], last_state=data['last'][ix]), y_all[ix]

    def held_out(net):
        net.eval()
        loss, n, right, right4, base, seen = 0.0, 0, torch.zeros(SLOTS), torch.zeros(SLOTS), torch.zeros(SLOTS), torch.zeros(SLOTS)
        with torch.no_grad():
            for ix in test.split(cfg['batch']):
                x, y = batch(ix)
                depth, vis = ck.chain_rows(len(ix), device=DEV)
                s = net(depth=depth, visible=vis, **x)
                m = y >= 0
                loss, n = loss + float(F.cross_entropy(s[m], y[m], reduction='sum')), n + int(m.sum())
                above = (s[..., :C] > s[..., :C].gather(-1, y.clamp(0, C - 1)[..., None])).sum(-1)        # candidates the checker puts above the right one
                listed = m & (y < C)
                right += ((above == 0) & listed & (s[..., :C].max(-1).values >= s[..., C])).sum(0).cpu()
                right4 += ((above < 4) & listed).sum(0).cpu()
                base += (m & (y == 0)).sum(0).cpu()
                seen += m.sum(0).cpu()
        net.train()
        pct = lambda a: [round(float(v), 2) for v in (100*a/seen.clamp(min=1)).tolist()]
        return {'loss': round(loss/max(1, n), 4), 'first_choice_right_pct_by_slot': pct(right), 'right_in_its_best_4_pct_by_slot': pct(right4),
                'drafter_first_choice_right_pct_by_slot': pct(base), 'first_choice_right_pct': round(float(100*right.sum()/seen.sum().clamp(min=1)), 2),
                'drafter_first_choice_right_pct': round(float(100*base.sum()/seen.sum().clamp(min=1)), 2)}

    (out/'models').mkdir(parents=True, exist_ok=True)
    models = {}
    for name, width, states in cfg['models']:
        path = out/'models'/f'{name}.pt'
        torch.manual_seed(SEED)
        net = ck.Checker(width, target.config.hidden_size, states).to(DEV)
        if path.exists():
            saved = torch.load(path, weights_only=True)
            net.load_state_dict(saved['state'])
            report['models'][name] = saved['log']
            models[name] = net.eval().requires_grad_(False)
            continue
        if models and late('train_start_by'):
            report['models'][name] = {'width': width, 'states': states, 'skipped': 'no time left before the scoring step'}
            say(f'skipped {name}: no time left before the scoring step')
            continue
        steps = cfg['epochs']*math.ceil(len(fit)/cfg['batch'])
        opt = torch.optim.AdamW(net.parameters(), lr=cfg['lr'], weight_decay=.01)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg['lr'], total_steps=steps, pct_start=.1)
        log = {'width': width, 'states': states, 'numbers': net.numbers(), 'before_training': held_out(net), 'epochs': []}
        best, t, done = None, clock(), 0
        for epoch in range(cfg['epochs']):
            for ix in fit[torch.randperm(len(fit), device=DEV)].split(cfg['batch']):
                done += 1
                x, y = batch(ix)
                depth, vis = ck.chain_rows(len(ix), device=DEV)
                s = net(depth=depth, visible=vis, **x)
                loss = F.cross_entropy(s[y >= 0], y[y >= 0])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
            log['epochs'].append(dict(held_out(net), epoch=epoch + 1, last_training_loss=round(loss.item(), 4)))
            if best is None or log['epochs'][-1]['loss'] < best[0]:
                best = (log['epochs'][-1]['loss'], epoch + 1, {k: v.detach().clone() for k, v in net.state_dict().items()})
            if epoch + 1 < cfg['epochs'] and late('train_stop_by'):
                log['stopped_for_time_after_epoch'] = epoch + 1
                break
        log.update(seconds=round(clock() - t, 1), seconds_a_step=round((clock() - t)/done, 4), steps=done, kept_epoch=best[1])
        net.load_state_dict(best[2])
        torch.save({'state': net.state_dict(), 'log': log, 'width': width, 'states': states}, path)
        (out/f'train_{name}.json').write_text(json.dumps(log, indent=1) + '\n')
        commit()
        report['models'][name] = log
        models[name] = net.eval().requires_grad_(False)
        say(f'trained {name}: held-out loss {log["before_training"]["loss"]} -> {best[0]} at epoch {best[1]}, {log["seconds"]} s')
    del data
    return report, models


# ---------------------------------------------------------------- 3. score
def four_bit(net, quantizer):
    """The checker with its own weights at 4 bits and its inputs at 6, by the rounding the target and drafter get
    (tools/eagle3_quantization.py: NF4 weights in blocks of 64, INT6 inputs)."""
    out = copy.deepcopy(net)
    with torch.no_grad():
        for m in out.modules():
            if isinstance(m, torch.nn.Linear):
                for s in range(0, m.weight.shape[0], 128):
                    w = m.weight[s:s + 128]
                    w.copy_(quantizer(w.to(torch.bfloat16), 'nf4_6', compiled=False).to(w.dtype))
    out.q = lambda x, axis=-1: quantizer(x.to(torch.bfloat16), 'int6', axis=axis, compiled=False).to(x.dtype)
    return out


def score(cfg, target, draft, quantizer, models, pool, old, out, say, commit, rounds=None):
    """Each checker reads the round's first token and the saved 63 guesses at every position of the saved answers.
    Writes one file a version in the form the tree picker's bench reads for the 1B helper.
    `rounds`: the bench's saved lists with their log chances (inputs/rounds.pt).  With it the run also says how far
    the log chance it recomputes for each saved token is from the saved one, which separates a different order among
    equal scores from different numbers."""
    from tools.future_feature_probe import topk_with_argmax_first
    pool = torch.load(pool, weights_only=True)
    rounds = torch.load(rounds, weights_only=True) if rounds else None
    prompts = sorted(pool)[:cfg['score_prompts'] or None]
    head, emb, hidden, C = target.lm_head.weight, target.get_input_embeddings().weight, target.config.hidden_size, ck.CANDS
    versions, failed = {}, {}
    for name, net in models.items():
        versions[name] = net
        try:
            versions[name + '_4bit'] = four_bit(net, quantizer)
        except Exception as e:                                      # recorded as failed, never filled in
            failed[name + '_4bit'] = repr(e)
    save = {v: {} for v in versions}
    lists = {'slots': 0, 'same_first_choice': 0, 'same_top_16': 0, 'same_top_16_in_any_order': 0, 'saved_tokens': 0, 'saved_tokens_outside_the_128': 0}
    if rounds:
        lists.update(saved_log_chances_compared=0, log_chance_gap_over_0_02=0, largest_log_chance_gap=0.0)
    gap = {v: 0.0 for v in versions}
    fidelity, seconds, positions = [], {'drafter': 0.0, 'checker': 0.0}, 0
    for q in prompts:
        rec, z = torch.load(Path(old)/f'{q}.pt', weights_only=True, map_location='cpu'), pool[q]
        T, p = list(map(int, rec['tokens'])), len(rec['prompt_ids'])
        assert T == list(map(int, z['tokens'])), f'prompt {q}: the saved answer and the saved guesses are of different texts'
        feats, n = rec['features'].to(DEV), len(T) - 1
        here = torch.arange(n, device=DEV)
        st, cand, lp = [], [], []
        t = clock()
        for o in range(n):
            s, lg = draft_pass(draft, target, feats[:, :p + o], T[o])
            i, v, _ = topk_with_argmax_first(lg, C)
            st.append(s), cand.append(i.long()), lp.append(v.float())
        seconds['drafter'] += clock() - t
        positions += n
        st, cand, lp, last = torch.stack(st), torch.stack(cand), torch.stack(lp), feats[0, p - 1:p - 1 + n, -hidden:]
        saved = z['cand'].long().to(DEV)                            # [n, 12, 16]: the lists the bench holds
        lists['slots'] += n*SLOTS
        lists['same_first_choice'] += int((cand[..., 0] == saved[..., 0]).sum())
        lists['same_top_16'] += int((cand[..., :16] == saved).all(-1).sum())
        lists['same_top_16_in_any_order'] += int((saved[..., None] == cand[..., None, :16]).any(-1).all(-1).sum())
        lists['saved_tokens'] += saved.numel()
        found = saved[..., None] == cand[..., None, :]              # [n, 12, 16, 128]
        lists['saved_tokens_outside_the_128'] += int((~found.any(-1)).sum())
        if rounds:                                                  # the saved lists were kept in half precision: equal numbers differ by under 0.02
            assert bool((rounds[q]['ids'][:n, :, :16].long().to(DEV) == saved).all()), f'prompt {q}: the two saved lists differ'
            gaps = (lp.gather(-1, found.float().argmax(-1)) - rounds[q]['lp'][:n, :, :16].float().to(DEV)).abs()[found.any(-1)]
            lists['saved_log_chances_compared'] += gaps.numel()
            lists['log_chance_gap_over_0_02'] += int((gaps > .02).sum())
            lists['largest_log_chance_gap'] = round(max(lists['largest_log_chance_gap'], float(gaps.max())), 4)
        par, dep, wrd, text = z['parent'].long().to(DEV), z['depth'].long().to(DEV), z['word'].long().to(DEV), torch.tensor(T, device=DEV)
        tokens, depth, vis = ck.tree_rows(text[:n], par, dep, wrd)
        slot = depth.clamp(max=SLOTS - 1)
        rows_cand, rows_saved = cand.gather(1, slot[..., None].expand(-1, -1, C)), saved.gather(1, slot[..., None].expand(-1, -1, 16))
        at = here[:, None] + torch.arange(SLOTS, device=DEV)[None]
        chain, there = text[at.clamp(max=len(T) - 1)], at + 1 <= len(T) - 1         # row k is T[o + k]; its slot exists if T[o + 1 + k] does
        cdepth, cvis = ck.chain_rows(n, device=DEV)
        on = torch.zeros(n, wrd.shape[1], dtype=torch.bool, device=DEV)             # guesses that lie on the true branch
        for i in range(wrd.shape[1]):
            right = (wrd[:, i] == text[(here + dep[:, i]).clamp(max=len(T) - 1)]) & (here + dep[:, i] <= len(T) - 1)
            on[:, i] = right & ((par[:, i] < 0) | on[here, par[:, i].clamp(min=0)])
        t = clock()
        for name, net in versions.items():
            tree, single = [], []
            for ix in here.split(48):
                x = dict(cand_head=head[cand[ix]], cand_lp=lp[ix], slot_states=st[ix], last_state=last[ix])
                tree.append(net(emb[tokens[ix]], depth[ix], vis[ix], **x).log_softmax(-1))
                single.append(net(emb[chain[ix]], cdepth[ix], cvis[ix], **x).log_softmax(-1))
            tree, single = torch.cat(tree), torch.cat(single)
            after, own_ids, own_lp = ck.bench_scores(tree[:, 1:], rows_cand[:, 1:], rows_saved[:, 1:])
            true, ownt_ids, ownt_lp = ck.bench_scores(single, cand, saved)
            true, ownt_lp = true.masked_fill(~there[..., None], ck.LOW), ownt_lp.masked_fill(~there[..., None], ck.LOW)
            d = dep.clamp(max=SLOTS - 1)
            same = on & (dep < SLOTS) & there.gather(1, d)
            if same.any():
                gap[name] = max(gap[name], float((after - true.gather(1, d[..., None].expand(-1, -1, 16)))[same].abs().max()))
            save[name].update({f'true_{q}': true.half().cpu().numpy(), f'after_{q}': after.half().cpu().numpy(), f'own_ids_{q}': own_ids.int().cpu().numpy(),
                               f'own_lp_{q}': own_lp.half().cpu().numpy(), f'ownt_ids_{q}': ownt_ids.int().cpu().numpy(), f'ownt_lp_{q}': ownt_lp.half().cpu().numpy()})
        seconds['checker'] += clock() - t
        if len(fidelity) < cfg['fidelity_prompts']:                 # the one-pass target of the recording against the token-by-token target of the saved answers
            one, choice = read(target, draft, list(map(int, rec['prompt_ids'])) + T[:-1])
            m = min(one.shape[1], feats.shape[1])
            cos = F.cosine_similarity(one[0, p - 1:m, -hidden:].float(), feats[0, p - 1:m, -hidden:].float(), dim=-1)
            picks = list(range(0, n, max(1, n//8)))                 # the drafter fed the one-pass states, at a few places
            passes = [draft_pass(draft, target, one[:, :p + o], T[o]) for o in picks]
            first = [int(lg[0].argmax() == cand[o, 0, 0]) for o, (_, lg) in zip(picks, passes)]
            dcos = torch.stack([F.cosine_similarity(s1.float(), st[o].float(), dim=-1) for o, (s1, _) in zip(picks, passes)])
            fidelity.append({'prompt': q, 'next_token_agreement': round(float((choice[p - 1:p - 1 + len(T)] == text).float().mean()), 4),
                             'state_cosine_mean': round(float(cos.mean()), 4), 'state_cosine_min': round(float(cos.min()), 4), 'places_compared': len(picks),
                             'drafter_first_choice_same_from_one_pass_states': round(sum(first)/len(first), 3),
                             'drafter_state_cosine_mean': round(float(dcos.mean()), 4), 'drafter_state_cosine_min': round(float(dcos.min()), 4)})
        say(f'scored prompt {q}: {n} positions')
        del feats
    (out/'scores').mkdir(parents=True, exist_ok=True)
    for name, arrays in save.items():
        np.savez_compressed(out/'scores'/f'{name}.npz', **arrays)
    commit()
    return {'prompts': prompts, 'positions': positions, 'versions': sorted(save), 'failed': failed, 'drafter_lists_against_the_saved_ones': lists,
            'largest_gap_between_tree_and_single_branch': {k: round(v, 5) for k, v in gap.items()}, 'one_pass_target_against_token_by_token': fidelity,
            'drafter_seconds_a_position': round(seconds['drafter']/max(1, positions), 4), 'checker_seconds_a_position_all_versions': round(seconds['checker']/max(1, positions), 4)}


# ---------------------------------------------------------------- the dry run
def dry():
    """Everything above on a toy target and drafter.  Random weights, made-up tokens, CPU."""
    global DEV
    import tempfile
    from types import SimpleNamespace
    from torch import nn
    ROOT = HERE.parents[1]
    sys.path.insert(0, str(ROOT))
    from tools.eagle3_quantization import Quantizer
    from tools.future_feature_probe import prompt_ids, topk_with_argmax_first
    DEV = 'cpu'
    torch.set_num_threads(1)
    torch.manual_seed(1)
    V, H, ok = 400, 64, True

    def check(name, good, detail=''):
        nonlocal ok
        ok &= bool(good)
        print('ok  ' if good else 'BAD ', name, detail, flush=True)

    class Target(nn.Module):                                        # causal: position j sees tokens up to j
        def __init__(self):
            super().__init__()
            self.config, self.emb, self.lm_head = SimpleNamespace(hidden_size=H), nn.Embedding(V, H), nn.Linear(H, V, bias=False)
            self.mix = nn.ModuleList(nn.Linear(H, H) for _ in range(4))

        def get_input_embeddings(self):
            return self.emb

        def forward(self, ids, output_hidden_states=False):
            h = self.emb(ids)
            states = [h]
            for m in self.mix:
                h = torch.tanh(m(h.cumsum(1)/torch.arange(1, ids.shape[1] + 1)[None, :, None])) + .5*h
                states.append(h)
            return SimpleNamespace(logits=self.lm_head(h)*4, hidden_states=tuple(states))

    class Draft(nn.Module):
        mask_token_id, target_layer_ids = 1, [1, 3]

        def __init__(self):
            super().__init__()
            self.proj, self.pos = nn.Linear(2*H, H), nn.Parameter(torch.randn(SLOTS + 1, H))

        def forward(self, target_hidden, noise_embedding, position_ids, use_cache=False):
            assert position_ids.shape[1] == target_hidden.shape[1] + noise_embedding.shape[1]
            return torch.tanh(2*noise_embedding + torch.tanh(self.proj(target_hidden[:, -3:].mean(1, keepdim=True))) + self.pos[None])

    class Tokenizer:
        def apply_chat_template(self, messages, add_generation_prompt=True, return_tensors=None, **kw):
            text = messages[0]['content']
            return torch.tensor([[2] + [3 + (ord(c)*7 + i) % (V - 3) for i, c in enumerate(text)] + [2]])

    target, draft, tok = Target().eval().requires_grad_(False), Draft().eval().requires_grad_(False), Tokenizer()

    def write(prompt, n):                                           # the toy target's own greedy text, one token at a time
        seq = list(prompt)
        for _ in range(n):
            seq.append(int(target(torch.tensor([seq])).logits[0, -1].argmax()))
        return seq[len(prompt):]

    with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
        tmp = Path(tmp)
        items = [['toy', f'question number {i} ' + 'abc'*(i % 4)] for i in range(13)]
        answers = [write(prompt_ids(tok, text, 'user_only')[0].tolist(), 20 + 3*(i % 5)) for i, (_, text) in enumerate(items)]
        answers[5] = torch.randint(3, V, (25,)).tolist()            # an answer that does not belong to its question
        answers[7] = answers[7][:3]                                 # too short
        np.savez(tmp/'answers.npz', ids=np.concatenate(answers).astype(np.int32), offsets=np.cumsum([0] + [len(a) for a in answers]), source=np.array([s for s, _ in items]))
        (tmp/'questions.json').write_text(json.dumps(items))
        cfg = {'answers': 13, 'places': 5, 'cap': 30, 'min_agree': .6, 'shard': 4, 'record_until': 1e9, 'epochs': 3, 'batch': 8, 'lr': 2e-3,
               'score_prompts': 0, 'fidelity_prompts': 2, 'models': [['w64', 64, True], ['w64_words', 64, False]]}
        said = []
        got = record(cfg, target, draft, tok, tmp/'answers.npz', tmp/'questions.json', tmp/'record', time.monotonic(), said.append, lambda: None)
        check('record: every answer read or dropped', got['answers_read'] == 12 and got['dropped_long_or_short'] == 1, json.dumps(got))
        check('record: the answer under a wrong question is dropped, and only that one', got['dropped_not_followed'] == 1)
        check('record: the one-pass target follows its own answers token for token', got['agreement_median'] == 1.0 and got['first_8_tokens_agreement_mean'] > .9)
        check('record: 5 places an answer', got['places'] == 11*5)
        again = record(cfg, target, draft, tok, tmp/'answers.npz', tmp/'questions.json', tmp/'record', time.monotonic(), said.append, lambda: None)
        check('record: a second call resumes and records nothing new', again == got and len(said) == 4, f'{len(said)} shards written')
        d = {k: torch.cat([torch.load(p, weights_only=True)[k] for p in sorted((tmp/'record').glob('shard_*.pt'))]) for k in ('rows', 'want', 'states', 'cand', 'cand_lp', 'answer', 'offset', 'last')}
        ahead = d['want'][:, :-1] >= 0
        check('record: the label of a row is the next token of the text', bool((d['want'][:, :-1][ahead & (d['rows'][:, 1:] > 0)] == d['rows'][:, 1:][ahead & (d['rows'][:, 1:] > 0)]).all()) and bool((d['want'][:, 0] >= 0).all()))
        i, o = int(d['answer'][0]), int(d['offset'][0])
        p_ids = prompt_ids(tok, items[i][1], 'user_only')[0].tolist()
        feats, choice = read(target, draft, p_ids + answers[i])
        st, lg = draft_pass(draft, target, feats[:, :len(p_ids) + o], answers[i][o])
        check('record: a saved place is the drafter pass at that place', torch.allclose(st.half().float(), d['states'][0].float(), atol=1e-3) and d['rows'][0, 0] == answers[i][o]
              and torch.equal(d['cand'][0].long(), topk_with_argmax_first(lg, ck.CANDS)[0]) and torch.allclose(d['last'][0].float(), feats[0, len(p_ids) + o - 1, -H:].half().float(), atol=1e-3))
        check('record: shapes', d['states'].shape[1:] == (SLOTS, H) and d['cand'].shape[1:] == (SLOTS, ck.CANDS) and d['cand_lp'].dtype == torch.float16)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        with torch.no_grad():                                       # record again: the first folder is gone
            np.savez(tmp/'answers.npz', ids=np.concatenate(answers).astype(np.int32), offsets=np.cumsum([0] + [len(a) for a in answers]), source=np.array([s for s, _ in items]))
            (tmp/'questions.json').write_text(json.dumps(items))
            record(cfg, target, draft, tok, tmp/'answers.npz', tmp/'questions.json', tmp/'record', time.monotonic(), said.append, lambda: None)
        report, models = train(cfg, target, tmp/'record', tmp, said.append, lambda: None)
        m = report['models']['w64']
        check('train: two models, kept at their best epoch', set(models) == {'w64', 'w64_words'} and 1 <= m['kept_epoch'] <= 3 and (tmp/'models/w64.pt').exists(), f"held-out loss {m['before_training']['loss']} -> {min(e['loss'] for e in m['epochs'])}")
        check('train: untrained, the first choice is the drafter\'s', m['before_training']['first_choice_right_pct'] <= m['before_training']['drafter_first_choice_right_pct'] + 1e-6)
        check('train: losses are finite', all(math.isfinite(e['loss']) and math.isfinite(e['last_training_loss']) for e in m['epochs']), f"last training loss {m['epochs'][-1]['last_training_loss']}")
        again, loaded = train(cfg, target, tmp/'record', tmp, said.append, lambda: None)
        check('train: a second call loads the saved models', all(torch.equal(a, b) for a, b in zip(models['w64'].state_dict().values(), loaded['w64'].state_dict().values())) and again['models'] == report['models'])
        (tmp/'short').mkdir()
        short, few = train(dict(cfg, train_start_by=-1, train_stop_by=-1), target, tmp/'record', tmp/'short', said.append, lambda: None, started=time.monotonic())
        check('train: out of time, the first model stops after an epoch and the others are skipped', set(few) == {'w64'} and short['models']['w64']['stopped_for_time_after_epoch'] == 1
              and len(short['models']['w64']['epochs']) == 1 and 'skipped' in short['models']['w64_words'])

        with torch.no_grad():                                       # saved answers and guesses, in the layout of the real ones
            pool, old, saved_rounds = {}, tmp/'old', {}
            old.mkdir()
            for q in (81, 82, 83):
                prompt = prompt_ids(tok, f'old prompt {q}', 'user_only')[0].tolist()
                T = write(prompt, 18 + q % 3)
                feats, _ = read(target, draft, prompt + T[:-1])
                torch.save({'question_id': q, 'prompt_ids': prompt, 'tokens': T, 'features': feats.cpu()}, old/f'{q}.pt')
                n = len(T) - 1
                cand = torch.stack([topk_with_argmax_first(draft_pass(draft, target, feats[:, :len(prompt) + o], T[o])[1], 16)[0] for o in range(n)])
                true = lambda o, k: T[o + k] if o + k < len(T) else int(torch.randint(3, V, ()))
                word = torch.tensor([[true(o, 1), true(o, 2), true(o, 3), *torch.randint(3, V, (4,)).tolist()] for o in range(n)])
                pool[q] = {'prompt': prompt, 'tokens': T, 'parent': torch.tensor([[-1, 0, 1, -1, 3, 0, 5]]*n, dtype=torch.int8), 'word': word.int(),
                           'depth': torch.tensor([[1, 2, 3, 1, 2, 2, 3]]*n, dtype=torch.int8), 'cand': cand.int()}
                both = [topk_with_argmax_first(draft_pass(draft, target, feats[:, :len(prompt) + o], T[o])[1], 32) for o in range(n)]
                saved_rounds[q] = {'ids': torch.stack([b[0] for b in both]).int(), 'lp': torch.stack([b[1] for b in both]).half()}
            saved_rounds[82]['lp'][0, 0, 0] += .5                   # one saved number that the recomputed lists must be seen to miss
            torch.save(pool, tmp/'pool.pt')
            torch.save(saved_rounds, tmp/'rounds.pt')
            try:
                quantizer = Quantizer(ROOT/'voyager_out/eagle3_search_20260907/quantization_maps.json', 'cpu')
                quantizer(torch.randn(2, 64).to(torch.bfloat16), 'int6', axis=-2, compiled=False), quantizer(torch.randn(2, 64).to(torch.bfloat16), 'nf4_6', compiled=False)
                real = True
            except Exception as e:                                  # the laptop's torch may lack an op the tables need; the wiring is still exercised
                print('note: the repo\'s quantizer did not run on this CPU, a stand-in is used:', repr(e))
                quantizer, real = (lambda x, kind='int6', axis=-1, compiled=True: (x.float()*16).round().to(x.dtype)/16), False
            got = score(cfg, target, draft, quantizer, models, tmp/'pool.pt', old, tmp, said.append, lambda: None, rounds=tmp/'rounds.pt')
            L = got['drafter_lists_against_the_saved_ones']
            check('score: the drafter lists come back as saved', L['same_top_16'] == L['slots'] == L['same_first_choice'] == L['same_top_16_in_any_order'] and L['saved_tokens_outside_the_128'] == 0, json.dumps(L))
            check('score: saved log chances are compared, and the one that was moved is caught', L['saved_log_chances_compared'] == L['saved_tokens'] and L['log_chance_gap_over_0_02'] == 1 and .45 < L['largest_log_chance_gap'] < .55)
            check('score: the one-pass target writes the saved answers', all(f['next_token_agreement'] == 1.0 and f['state_cosine_min'] > .999 and f['drafter_first_choice_same_from_one_pass_states'] == 1.0 and f['drafter_state_cosine_min'] > .999
                  for f in got['one_pass_target_against_token_by_token']))
            check('score: four versions, none failed', got['versions'] == ['w64', 'w64_4bit', 'w64_words', 'w64_words_4bit'] and not got['failed'], f'quantizer from the repo: {real}')
            check('score: as trained, a guess on the true branch scores as in a single branch', all(v < 1e-3 for k, v in got['largest_gap_between_tree_and_single_branch'].items() if not k.endswith('_4bit')),
                  json.dumps(got['largest_gap_between_tree_and_single_branch']) + '  (at 4 bits the rounding depends on which rows share a block, so a gap is expected there)')
            f, g, n = np.load(tmp/'scores/w64.npz'), np.load(tmp/'scores/w64_4bit.npz'), len(pool[81]['tokens']) - 1
            shapes = {k: f[f'{k}_81'].shape for k in ('true', 'after', 'own_ids', 'own_lp', 'ownt_ids', 'ownt_lp')}
            check('score: the bench\'s shapes', shapes == {'true': (n, 12, 16), 'after': (n, 7, 16), 'own_ids': (n, 7, 16), 'own_lp': (n, 7, 16), 'ownt_ids': (n, 12, 16), 'ownt_lp': (n, 12, 16)}
                  and f['true_81'].dtype == np.float16 and f['own_ids_81'].dtype == np.int32, str(shapes))
            check('score: the first guess of a round is scored after the first token alone', np.allclose(f['after_81'][:n - 1, 0], f['true_81'][:n - 1, 1], atol=2e-2) and np.exp(f['true_81'][:, 0].astype(np.float64)).sum(-1).max() <= 1.001)
            check('score: the tokens it would add are outside the drafter\'s 16', not any((f['own_ids_81'][o, i][:, None] == pool[81]['cand'][o, min(int(pool[81]['depth'][o, i]), 11)].numpy()[None]).any() for o in range(n) for i in range(7)))
            check('score: past the end of the answer nothing is scored', bool((f['true_81'][n - 1, 1:] == ck.LOW).all()) and bool((f['true_81'][n - 1, 0] > ck.LOW).any()))
            check('score: 4 bits move the scores', not np.allclose(f['after_81'], g['after_81'], atol=1e-3))
    print('dry run', 'passed' if ok else 'FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(dry() if '--dry' in sys.argv else print(__doc__))
