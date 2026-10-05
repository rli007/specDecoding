"""Small, prefix-only searches for productive speculative token rows.

The offline lookup sweep needs no model. Neural configurations reuse
eagle3_search's pinned model, sequential references, and cost accounting.
Neither oracle replay nor compiler estimates establish deployed speedup.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.eagle3_search import TRAIN, HELDOUT, write_json
from tools.standard_sd_search import interpolate
from tools.summarize_eagle3_search import load_costs, price


def lookup_paths(prefix, *, span=32, branches=1, min_match=2, max_match=8):
    """Rank continuations using only earlier occurrences in this request.

    Longest suffix match first, then most recent occurrence. Do not wrap at
    the end of available history or inspect reference continuation tokens.
    Multiple matches with the same copied continuation are deduplicated.
    """
    if min(span, branches, min_match) < 1 or max_match < min_match:
        raise ValueError('Invalid lookup budget')
    result, seen = [], set()
    for width in range(min(max_match, len(prefix) - 1), min_match - 1, -1):
        suffix = prefix[-width:]
        for start in range(len(prefix) - width - 1, -1, -1):
            if prefix[start:start + width] != suffix:
                continue
            continuation = tuple(prefix[start + width:start + width + span])
            if continuation and continuation not in seen:
                seen.add(continuation)
                result.append(list(continuation))
                if len(result) == branches:
                    return result
    return result


def extend_paths(base_paths, proposals, row_budget):
    """Pack prefix-closed paths, sharing identical tokens/ancestors.

    Both inputs include the known pending root token. Proposal order is fixed
    before verification. Base paths are preserved, even when copies miss.
    """
    nodes = {tuple(path[:i]) for path in base_paths for i in range(1, len(path) + 1)}
    if len(nodes) > row_budget or not nodes:
        raise ValueError('Base tree does not fit the row budget')
    roots = {p[0] for p in base_paths}
    if len(roots) != 1 or any(not p or p[0] not in roots for p in proposals):
        raise ValueError('All paths must share the known root')
    result = [list(p) for p in base_paths]
    for path in proposals:
        kept = []
        for i, token in enumerate(path, 1):
            node = tuple(path[:i])
            if node not in nodes and len(nodes) == row_budget:
                break
            nodes.add(node)
            kept.append(token)
        if len(kept) > 1:
            result.append(kept)
    return result, len(nodes)


def matched_prefix(paths, reference, offset):
    """Verification oracle; never used to rank or allocate proposals."""
    best = 0
    for path in paths:
        count = 0
        for token in path:
            if offset + count >= len(reference) or token != reference[offset + count]:
                break
            count += 1
        best = max(best, count)
    return best


def select_spine(scores, parents, count, width):
    """Reserve the best deepest beam path, then fill by cumulative score.

    Pool nodes are zero based; parent 0 is the external root and parent j>0
    is pool node j-1, matching pinned EAGLE's representation. Sorting physical
    indices restores its expected topological layout.
    """
    import torch
    values, parent = scores.tolist(), parents.tolist()
    if not 1 <= count <= len(values) or len(parent) != len(values):
        raise ValueError('Invalid spine pool')
    if any(p < 0 or p > i for i, p in enumerate(parent)):
        raise ValueError('Parents must precede children')

    def ancestors(node):
        path = []
        while node >= 0:
            path.append(node)
            node = parent[node] - 1
        return list(reversed(path))

    # Last width**2 scores are the final expansion's children.
    last = max(0, len(values) - width * width)
    leaf = max(range(last, len(values)), key=lambda i: values[i])
    selected = set(ancestors(leaf)[:count])
    for node in sorted(range(len(values)), key=lambda i: (-values[i], i)):
        needed = set(ancestors(node)) - selected
        if len(selected) + len(needed) <= count:
            selected.update(needed)
        if len(selected) == count:
            break
    if len(selected) != count:
        raise AssertionError('Could not fill prefix-closed tree')
    return torch.tensor(sorted(selected), dtype=torch.long, device=scores.device)


def offline_lookup(references, config, costs):
    turns = []
    for qid, record in references.items():
        tokens, prompt = record['tokens'], record['prompt_ids']
        offset, steps, rows, matched, elapsed = 0, 0, 0, 0, 0.0
        while offset < len(tokens):
            # Pending root is available from the previous target pass. Include
            # it in lookup conditioning but count it only when its KV commits.
            prefix = prompt + tokens[:offset + 1]
            proposals = [[tokens[offset]] + p for p in lookup_paths(prefix, **config['lookup'])]
            paths, n = extend_paths([[tokens[offset]]], proposals, config['row_budget'])
            accepted = matched_prefix(paths, tokens, offset)
            assert accepted >= 1
            elapsed += interpolate(n, costs['target'])
            offset += accepted
            matched += accepted - 1
            steps += 1
            rows += n
        turns.append({'question_id': int(qid), 'tokens': len(tokens), 'steps': steps,
                      'copied_tokens': matched, 'rows': rows, 'target_ms': elapsed})

    def aggregate(ids):
        sums = Counter()
        for turn in turns:
            if turn['question_id'] in ids:
                sums.update({k: v for k, v in turn.items() if k != 'question_id'})
        return {**sums, 'tokens_per_step': sums['tokens'] / sums['steps'],
                'target_only_tps': 1000 * sums['tokens'] / sums['target_ms']}
    return {'config': config, 'training': aggregate(TRAIN), 'heldout': aggregate(HELDOUT),
            'all': aggregate(set(map(int, references))), 'turns': turns}


def neural_configs(lookup):
    configs = [{'name': 'N24_D5_K6_control', 'nodes': 24, 'depth': 5, 'width': 6}]
    for depth, width in ((9, 4), (13, 2), (13, 4)):
        for spine in (False, True):
            configs.append({'name': f'N24_D{depth}_K{width}' + ('_spine' if spine else ''),
                            'nodes': 24, 'depth': depth, 'width': width, 'spine': spine})
    configs.append({'name': 'N24_D5_K6_lookup60', 'nodes': 24, 'depth': 5, 'width': 6,
                    'lookup': lookup, 'row_budget': 60})
    configs.append({'name': 'N24_D5_K6_longcopy60', 'nodes': 24, 'depth': 5, 'width': 6,
                    'lookup': {'span': 32, 'branches': 2, 'min_match': 2, 'max_match': 8},
                    'row_budget': 60})
    configs.append({'name': 'N24_D9_K4_spine_lookup60', 'nodes': 24, 'depth': 9, 'width': 4,
                    'spine': True, 'lookup': lookup, 'row_budget': 60})
    return configs


def endpoint_bounds(records, slots=(2, 3, 4), horizon=12):
    """Length-only coverage is optimistic: branches/correction are unknown.

    Select lengths on tuning data, assess held-out data once. The oracle
    upper bound supplies a perfect extension on capped rounds; it says
    nothing about learnability, actual endpoint identity, or new trajectories.
    """
    train = Counter(s['appended'] for r in records if r['question_id'] in TRAIN
                    for s in r['steps'][:-1])
    held = Counter(s['appended'] for r in records if r['question_id'] in HELDOUT
                   for s in r['steps'][:-1])
    coverage = []
    for n in slots:
        selected = [k for k, _ in train.most_common(n)]
        coverage.append({'slots': n, 'lengths': selected,
                         'training_length_coverage': sum(train[k] for k in selected)/train.total(),
                         'heldout_length_coverage': sum(held[k] for k in selected)/held.total()})
    return {'length_only_coverage_upper_bounds': coverage,
            'perfect_extension_on_old_capped_rounds': {
                'new_horizon': horizon,
                'training_old_round_tau': sum(min(k, horizon) * v + max(0, horizon-k) * v * (k == 7)
                                              for k, v in train.items())/train.total(),
                'heldout_old_round_tau': sum(min(k, horizon) * v + max(0, horizon-k) * v * (k == 7)
                                             for k, v in held.items())/held.total()},
            'warning': 'Diagnostic on old nonfinal rounds, not a rollout or measured speedup.'}


def summarize_neural(stage, reference, costs, carry_anchor=None):
    if carry_anchor:
        anchor = json.loads(carry_anchor.read_text())
        if anchor['mode'] != 'carry' or anchor['qconfig'] != 'mxnf4_int6':
            raise ValueError('Expected a matched INT6 carry anchor')
        costs['carry'][str(anchor['width'])] = anchor['latency_ms'] + costs.get('carry_logsoftmax_delta_ms', 0)
    historical = json.loads((reference/'N24_D5_K6.json').read_text())
    control = json.loads((stage/'N24_D5_K6_control.json').read_text())
    if not all(a['steps'] == b['steps'] and a['tokens'] == b['tokens']
               for a, b in zip(historical['records'], control['records'], strict=True)):
        raise AssertionError('Control did not reproduce saved round traces')
    rows = []
    for path in sorted(stage.glob('N*.json')):
        data = json.loads(path.read_text())
        steps = [s for r in data['records'] for s in r['steps']]
        row = {'config': data['config'], 'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
               'all': price(data['records'], costs),
               'training': price([r for r in data['records'] if r['question_id'] in TRAIN], costs),
               'heldout': price([r for r in data['records'] if r['question_id'] in HELDOUT], costs),
               'diagnostics': {'max_appended': max(s['appended'] for s in steps),
                               'rounds_above_seven': sum(s['appended'] > 7 for s in steps),
                               'mean_base_tree_depth': sum(s['tree_max_depth'] for s in steps)/len(steps),
                               'lookup_extra_tokens_at_visited_prefixes': sum(s.get('lookup_added_tokens', 0) for s in steps)}}
        rows.append(row)
    rows.sort(key=lambda r: r['training']['tokens_per_second'], reverse=True)
    return {'status': 'complete', 'control_round_traces_identical': True,
            'raw_modal_volume': 'specdecoding-results',
            'raw_modal_path': '/eagle3_search_20260907/' + stage.name,
            'cost_basis': 'September 7: 32 GB/s, vector64, 1.75 MiB; compiler estimates',
            'carry_anchor': str(carry_anchor) if carry_anchor else None,
            'limitations': ['Oracle proposal acceptance, not quantized target verification.',
                           'Extra lookup CPU search and spine-selection overhead are not priced.'],
            'run_metadata': json.loads((stage/'run_metadata.json').read_text()),
            'provenance': control['provenance'], 'selected_on': list(TRAIN),
            'training_selected': rows[0]['config'], 'candidates': rows}


def summarize_jacobi(path):
    data = json.loads(path.read_text())
    if data['status'] != 'complete' or len(data['candidates']) != 3:
        raise ValueError('Jacobi sweep is incomplete')
    rows = []
    for candidate in data['candidates']:
        row = {'horizon': candidate['horizon']}
        for split, ids in [('training', TRAIN), ('heldout', HELDOUT), ('all', TRAIN+HELDOUT)]:
            records = [r for r in candidate['records'] if r['question_id'] in ids]
            tokens = sum(len(r['tokens']) for r in records)
            rounds = sum(len(r['steps']) for r in records)
            row[split] = {'tokens': tokens, 'rounds': rounds, 'tokens_per_round': tokens/rounds,
                          'greedy_equal_turns': sum(r['greedy_equal'] for r in records),
                          'turns': len(records)}
        rows.append(row)
    return {**{k: v for k, v in data.items() if k != 'candidates'}, 'candidates': rows,
            'raw_source_file': path.name,
            'raw_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'limitations': ['Some outputs differ from sequential BF16: do not claim exact acceleration.',
                           'Reported tokens/round describes actual emitted sequences, including divergent ones.',
                           'This single-chain baseline does not implement a Lookahead n-gram pool.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, default=ROOT/'run_logs/eagle3_search_20260907/eagle3_search_20260907/quant_final')
    parser.add_argument('--cost-root', type=Path, default=ROOT/'voyager_out/eagle3_search_20260907')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--neural-stage', type=Path)
    parser.add_argument('--carry-anchor', type=Path)
    parser.add_argument('--jacobi-trace', type=Path)
    args = parser.parse_args()
    if args.jacobi_trace:
        result = summarize_jacobi(args.jacobi_trace)
        write_json(args.output/'jacobi.json', result)
        print(json.dumps(result, indent=2))
        return
    costs = load_costs(args.cost_root)
    if args.neural_stage:
        result = summarize_neural(args.neural_stage, args.reference, costs, args.carry_anchor)
        write_json(args.output/'neural.json', result)
        for row in result['candidates']:
            print(row['config']['name'], round(row['all']['tokens_per_step'], 3),
                  round(row['all']['tokens_per_second'], 3))
        return
    source = args.reference/'baselines.json'
    references = json.loads(source.read_text())
    control = json.loads((args.reference/'N24_D5_K6.json').read_text())
    for record in control['records']:
        assert record['tokens'] == references[str(record['question_id'])]['tokens']
    candidates = []
    for span in (8, 16, 32, 48):
        for branches in (1, 2, 4):
            for min_match in (1, 2, 3, 4):
                config = {'row_budget': 60, 'lookup': {'span': span, 'branches': branches,
                          'min_match': min_match, 'max_match': 8}}
                candidates.append(offline_lookup(references, config, costs))
    candidates.sort(key=lambda c: c['training']['target_only_tps'], reverse=True)
    selected = candidates[0]
    baseline = {name: price([r for r in control['records'] if r['question_id'] in ids], costs)
                for name, ids in [('training', TRAIN), ('heldout', HELDOUT), ('all', TRAIN+HELDOUT)]}
    output = {'status': 'complete', 'kind': 'prefix_only_lookup_oracle_replay',
              'source': str(source.relative_to(ROOT) if source.is_relative_to(ROOT) else source),
              'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
              'cost_basis': 'September 7: 32 GB/s, vector64, 1.75 MiB; compiler estimates',
              'limitations': ['Lookup timing excludes CPU search, cache gather and controller costs.',
                             'Pending root is known; prefill and final pipeline drain follow the existing trace convention.',
                             'No new quantized target verification or trained forecaster is evaluated.'],
              'selected_on': list(TRAIN), 'heldout_ids': list(HELDOUT),
              'selected': selected, 'baseline': baseline, 'candidates': candidates,
              'endpoints': endpoint_bounds(control['records'])}
    write_json(args.output/'offline.json', output)
    write_json(args.output/'configs.json', neural_configs(selected['config']['lookup']))
    print(json.dumps({'selected': selected, 'endpoints': output['endpoints']}, indent=2))


if __name__ == '__main__':
    main()
