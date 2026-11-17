"""MT-Bench quality judging for the EAGLE-3 typical-acceptance runs (first turns only).

Typical acceptance is lossy, so its text has to be scored.  This stages the saved
token outputs of run_logs/eagle3_search_20261103 as FastChat answer files, judges
them with FastChat's canonical single-answer prompts (same prompts, reference
answers, temperature 0 and score parsing as scripts/judge_mtbench_canonical.sh),
and summarizes paired differences against plain greedy decoding.

Only turn 1 is judged: these runs generated first turns only, capped at 256 tokens,
so FastChat's own gen_judgment.py (which also builds turn-2 matches) cannot be used
directly.  Scores are comparable between the configs here, not with published
two-turn MT-Bench numbers.

    python tools/judge_typical_turn1.py stage
    ~/Desktop/FastChat/.venv/bin/python tools/judge_typical_turn1.py judge --limit 4    # smoke, 4 API calls
    ~/Desktop/FastChat/.venv/bin/python tools/judge_typical_turn1.py judge              # all, resumable
    python tools/judge_typical_turn1.py summarize

`judge` needs OPENAI_API_KEY and the FastChat clone (its venv has the legacy
openai==0.28.1 SDK the judge code uses).  It sends the questions and model answers
to the OpenAI API.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT/'run_logs/eagle3_search_20261103'
OUT = ROOT/'research/typical_quality_20261117'
FASTCHAT = Path(os.environ.get('FASTCHAT', Path.home()/'Desktop/FastChat'))
MTBENCH = FASTCHAT/'fastchat/llm_judge/data/mt_bench'
TOKENIZER = 'models--meta-llama--Llama-3.1-8B-Instruct'
CAP = 256                       # tokens per answer; longer runs are cut to this prefix

# model id -> list of (run folder, file, key): key 'baseline' reads baselines.json, else the config's records
SOURCES = {
    'llama31-bf16-plain': [('typsweep_greedy', 'baselines.json'), ('typval_greedy', 'baselines.json')],
    'eagle3-bf16-greedy-N64D7K10': [('typsweep_greedy', 'N64_D7_K10.json')],
    'eagle3-bf16-typical-N64D7K10': [('typsweep_1', 'N64_D7_K10.json'), ('typval_typical', 'N64_D7_K10.json')],
    'eagle3-bf16-typical-N32D7K4': [('typsweep_3', 'N32_D7_K4.json'), ('typval_typical', 'N32_D7_K4.json')],
    'llama31-nf4-plain': [('typval_nf4_greedy', 'baselines.json')],
    'eagle3-nf4-typical-N64D7K10': [('typval_nf4_typical', 'N64_D7_K10.json')],
    'eagle3-nf4-typical-N32D7K4': [('typval_nf4_typical', 'N32_D7_K4.json')],
}
LABEL = {
    'llama31-bf16-plain': 'BF16 plain greedy',
    'eagle3-bf16-greedy-N64D7K10': 'BF16 EAGLE-3 greedy, 64 rows d7 (control)',
    'eagle3-bf16-typical-N64D7K10': 'BF16 EAGLE-3 typical, 64 rows d7',
    'eagle3-bf16-typical-N32D7K4': 'BF16 EAGLE-3 typical, 32 rows d7',
    'llama31-nf4-plain': 'NF4/INT6 plain greedy',
    'eagle3-nf4-typical-N64D7K10': 'NF4/INT6 EAGLE-3 typical, 64 rows d7',
    'eagle3-nf4-typical-N32D7K4': 'NF4/INT6 EAGLE-3 typical, 32 rows d7',
}
# (model, reference it is compared with, on the questions both have)
PAIRS = [
    ('eagle3-bf16-greedy-N64D7K10', 'llama31-bf16-plain'),
    ('eagle3-bf16-typical-N64D7K10', 'llama31-bf16-plain'),
    ('eagle3-bf16-typical-N32D7K4', 'llama31-bf16-plain'),
    ('llama31-nf4-plain', 'llama31-bf16-plain'),
    ('eagle3-nf4-typical-N64D7K10', 'llama31-nf4-plain'),
    ('eagle3-nf4-typical-N32D7K4', 'llama31-nf4-plain'),
]
NF4_QUESTIONS = 16              # the NF4 runs cover the x7, x8 questions only


def tokenizer():
    from tokenizers import Tokenizer
    hub = Path(os.environ.get('HF_HOME', Path.home()/'.cache/huggingface'))/'hub'/TOKENIZER/'snapshots'
    files = sorted(hub.glob('*/tokenizer.json'))
    if not files:
        raise SystemExit(f'no cached tokenizer under {hub}')
    return Tokenizer.from_file(str(files[0]))


def read_tokens(folder, name):
    data = json.loads((RUNS/folder/name).read_text())
    if name == 'baselines.json':
        return {int(q): v['tokens'] for q, v in data.items()}
    return {int(r['question_id']): r['tokens'] for r in data['records']}


def stage(_):
    tok = tokenizer()
    nf4_q = set(read_tokens('typval_nf4_greedy', 'baselines.json'))
    (OUT/'answers').mkdir(parents=True, exist_ok=True)
    for model, sources in SOURCES.items():
        rows = {}
        for folder, name in sources:
            for q, ids in read_tokens(folder, name).items():
                # the 512-token validation runs are only needed on the questions the NF4 runs share
                if folder.startswith('typval') and q not in nf4_q:
                    continue
                rows[q] = {'question_id': q, 'answer_id': f'{model}-{q}', 'model_id': model,
                           'choices': [{'index': 0, 'turns': [tok.decode(ids[:CAP], skip_special_tokens=True).strip()]}],
                           'tokens': len(ids[:CAP]), 'source': f'{folder}/{name}', 'tstamp': time.time()}
        with open(OUT/'answers'/f'{model}.jsonl', 'w') as f:
            for q in sorted(rows):
                f.write(json.dumps(rows[q]) + '\n')
        print(f'{model}: {len(rows)} answers, {sum(r["tokens"] for r in rows.values())} tokens')


def load_answers():
    out = {}
    for path in sorted((OUT/'answers').glob('*.jsonl')):
        out[path.stem] = {r['question_id']: r for r in map(json.loads, path.read_text().splitlines())}
    return out


def judge(args):
    sys.path.insert(0, str(FASTCHAT))
    from fastchat.llm_judge.common import (NEED_REF_CATS, Judge, MatchSingle, load_judge_prompts, load_questions,
                                           play_a_match_single)
    if not os.environ.get('OPENAI_API_KEY'):
        raise SystemExit('OPENAI_API_KEY is not set')
    questions = {q['question_id']: q for q in load_questions(str(MTBENCH/'question.jsonl'), None, None)}
    refs = {r['question_id']: r for r in map(json.loads, (MTBENCH/'reference_answer/gpt-4.jsonl').read_text().splitlines())}
    prompts = load_judge_prompts(str(FASTCHAT/'fastchat/llm_judge/data/judge_prompts.jsonl'))
    plain = Judge(args.judge_model, prompts['single-v1'])
    with_ref = Judge(args.judge_model, prompts['single-math-v1'], ref_based=True)
    output = OUT/f'judgments_{args.judge_model}.jsonl'
    done = set()
    if output.exists():
        done = {(r['question_id'], r['model']) for r in map(json.loads, output.read_text().splitlines())}
    matches = []
    for model, answers in load_answers().items():
        for q, answer in answers.items():
            if (q, model) in done:
                continue
            needs_ref = questions[q]['category'] in NEED_REF_CATS
            matches.append(MatchSingle(dict(questions[q]), model, answer, with_ref if needs_ref else plain,
                                       ref_answer=refs[q] if needs_ref else None, multi_turn=False))
    random.Random(0).shuffle(matches)
    if args.limit:
        matches = matches[:args.limit]
    print(f'{len(done)} already judged, {len(matches)} to judge with {args.judge_model}')
    with concurrent.futures.ThreadPoolExecutor(args.parallel) as pool:
        list(pool.map(lambda m: play_a_match_single(m, str(output)), matches))


def bootstrap(values, rounds=10000, seed=0):
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(rounds))
    return means[int(0.025 * rounds)], means[int(0.975 * rounds)]


def summarize(args):
    path = OUT/f'judgments_{args.judge_model}.jsonl'
    scores, failed = {}, 0
    for r in map(json.loads, path.read_text().splitlines()):
        if r['score'] == -1:
            failed += 1
            continue
        scores.setdefault(r['model'], {})[r['question_id']] = float(r['score'])
    answers = load_answers()
    category = {q['question_id']: q['category'] for q in map(json.loads, (MTBENCH/'question.jsonl').read_text().splitlines())}
    lines = [f'# Typical-acceptance text quality, MT-Bench turn 1, judge {args.judge_model}', '',
             f'{sum(len(v) for v in scores.values())} scored answers, {failed} judge parse failures (excluded).', '',
             '## Mean score per configuration', '', '| configuration | questions | mean score | 95% CI |', '|---|---:|---:|---|']
    table = []
    for model in SOURCES:
        vals = list(scores.get(model, {}).values())
        if not vals:
            continue
        lo, hi = bootstrap(vals)
        mean = sum(vals) / len(vals)
        table.append({'model': model, 'n': len(vals), 'mean': mean, 'lo': lo, 'hi': hi})
        lines.append(f'| {LABEL[model]} | {len(vals)} | {mean:.2f} | {lo:.2f} to {hi:.2f} |')
    lines += ['', '## Paired difference on the same questions', '',
              '| configuration | compared with | questions | identical text | mean difference | 95% CI | wins / ties / losses |',
              '|---|---|---:|---:|---:|---|---|']
    paired = []
    for model, ref in PAIRS:
        common = sorted(set(scores.get(model, {})) & set(scores.get(ref, {})))
        if not common:
            continue
        diffs = [scores[model][q] - scores[ref][q] for q in common]
        same = sum(answers[model][q]['choices'][0]['turns'][0] == answers[ref][q]['choices'][0]['turns'][0] for q in common)
        lo, hi = bootstrap(diffs)
        mean = sum(diffs) / len(diffs)
        wins, ties, losses = sum(d > 0 for d in diffs), sum(d == 0 for d in diffs), sum(d < 0 for d in diffs)
        paired.append({'model': model, 'ref': ref, 'n': len(common), 'identical': same, 'mean': mean, 'lo': lo, 'hi': hi,
                       'wins': wins, 'ties': ties, 'losses': losses,
                       'model_mean': sum(scores[model][q] for q in common) / len(common),
                       'ref_mean': sum(scores[ref][q] for q in common) / len(common)})
        lines.append(f'| {LABEL[model]} | {LABEL[ref]} | {len(common)} | {same} | {mean:+.2f} | {lo:+.2f} to {hi:+.2f} | '
                     f'{wins} / {ties} / {losses} |')
    cats = sorted(set(category.values()), key=lambda c: min(q for q in category if category[q] == c))
    lines += ['', '## Mean score by category', '', '| configuration | ' + ' | '.join(cats) + ' |',
              '|---|' + '---:|' * len(cats)]
    for model in SOURCES:
        cells = []
        for c in cats:
            vals = [s for q, s in scores.get(model, {}).items() if category[q] == c]
            cells.append(f'{sum(vals) / len(vals):.1f} ({len(vals)})' if vals else '-')
        if model in scores:
            lines.append(f'| {LABEL[model]} | ' + ' | '.join(cells) + ' |')
    (OUT/'summary.md').write_text('\n'.join(lines) + '\n')
    (OUT/'summary.json').write_text(json.dumps({'judge': args.judge_model, 'failed': failed, 'means': table,
                                                'paired': paired}, indent=1))
    print('\n'.join(lines))
    figure(paired, args.judge_model)


def figure(paired, judge_model):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    surface, ink, ink2, grid, blue, orange, gray = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df', '#2a78d6', '#eb6834', '#b9b8b2'
    plt.rcParams.update({'figure.facecolor': surface, 'axes.facecolor': surface, 'savefig.facecolor': surface,
                         'axes.edgecolor': grid, 'axes.labelcolor': ink2, 'xtick.color': ink2, 'ytick.color': ink2,
                         'axes.grid': True, 'grid.color': grid, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.axisbelow': True, 'font.size': 10})
    fig, ax = plt.subplots(figsize=(10.6, 0.62 * len(paired) + 2.3))
    for i, p in enumerate(paired):
        y = len(paired) - 1 - i
        color = gray if 'greedy' in p['model'] or p['model'].endswith('plain') else (orange if 'nf4' in p['model'] else blue)
        ax.plot([p['lo'], p['hi']], [y, y], color=color, lw=3, solid_capstyle='round')
        ax.scatter([p['mean']], [y], s=70, color=color, zorder=3)
        ax.text(p['hi'] + 0.06, y, f"{p['mean']:+.2f}  ({p['ref_mean']:.2f} -> {p['model_mean']:.2f}, n={p['n']})",
                va='center', fontsize=8.8, color=ink)
    ax.axvline(0, color=ink2, lw=1, ls=(0, (3, 3)))
    ax.set_yticks(range(len(paired)), [f"{LABEL[p['model']]}\nvs {LABEL[p['ref']]}" for p in reversed(paired)], fontsize=8.6)
    ax.grid(axis='y', visible=False)
    span = max(max(abs(p['lo']), abs(p['hi'])) for p in paired)
    ax.set_xlim(-span - 0.3, span + 2.6)
    ax.set_xlabel(f'difference in judge score (1-10), paired by question; bars are bootstrap 95% intervals')
    fig.suptitle('Text quality of typical acceptance against plain greedy decoding', x=0.012, ha='left', fontsize=12.5,
                 fontweight='bold', color=ink)
    fig.text(0.012, 0.012, f'MT-Bench first turns, answers capped at {CAP} tokens, FastChat single-answer prompts, judge '
             f'{judge_model}, temperature 0. Gray = controls with no acceptance-rule change.', fontsize=7.6, color=ink2)
    fig.subplots_adjust(left=0.36, right=0.98, top=0.88, bottom=0.2)
    fig.savefig(OUT/'fig_quality_paired.png', dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('stage').set_defaults(run=stage)
    j = sub.add_parser('judge')
    j.add_argument('--judge-model', default='gpt-4')
    j.add_argument('--limit', type=int, default=0)
    j.add_argument('--parallel', type=int, default=4)
    j.set_defaults(run=judge)
    s = sub.add_parser('summarize')
    s.add_argument('--judge-model', default='gpt-4')
    s.set_defaults(run=summarize)
    args = parser.parse_args()
    args.run(args)


if __name__ == '__main__':
    main()
