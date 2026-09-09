"""Rebuild local audit metrics without model loading, downloads, or cloud work."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.standard_sd_search import evaluate, interpolate, simulate_turn

OUT = ROOT / 'voyager_out/repo_efficiency_20260907'


def read(path):
    return json.loads(Path(path).read_text())


def schedule_metrics(folder):
    data = read(folder / 'schedule.json')
    summary = read(folder / 'summary.json')
    records = data['records']
    by_eid = {r['eid']: r for r in records}
    multiplicity = Counter({r['eid']: 1 for r in records})
    for skip in data['skips']:
        for eid in skip['template']:
            multiplicity[eid] += skip['repeats']
    # Fold traffic is recorded explicitly by the scheduler; reconcile it.
    traffic = sum(r['bytes'] for r in records) + sum(
        (s['bytes']['read'] + s['bytes']['write']) * s['repeats'] for s in data['skips'])
    assert traffic == data['dram_read_bytes'] + data['dram_write_bytes']
    layer_records = [r for r in records if any(f'layers_{i}_' in r['node_name'] + r['kernel']
                     for i in range(summary['probe_layers']))]
    start, end = min(r['start'] for r in layer_records), max(r['end'] for r in layer_records)
    layer_bytes = sum(r['bytes'] for r in records if start <= r['start'] and r['end'] <= end)
    layer_bytes += sum((s['bytes']['read'] + s['bytes']['write']) * s['repeats']
                       for s in data['skips'] if start <= s['start'] and s['start'] + s['shift']*s['repeats'] <= end)
    kernels = defaultdict(lambda: [float('inf'), 0])
    for r in records:
        bounds = kernels[r['kernel']]
        bounds[0], bounds[1] = min(bounds[0], r['start']), max(bounds[1], r['end'])
    ops = {r['key']: r for r in data['ops']}
    macs, layer_macs = 0, 0
    for eid, repeats in multiplicity.items():
        r = by_eid[eid]
        work = repeats * ops.get(r['op_key'], {}).get('detail', {}).get('macs', 0)
        macs += work
        if start <= r['start'] and r['end'] <= end:
            layer_macs += work
    extra_layers = summary['extrapolated_layers'] / summary['probe_layers'] - 1
    full_bytes = traffic + extra_layers * layer_bytes
    full_macs = macs + extra_layers * layer_macs
    ms = summary['extrapolated_full_model_ms']
    return {
        'extrapolated_full_model_ms': ms,
        'full_model_traffic_bytes': full_bytes,
        'full_model_payload_bandwidth_GBs': full_bytes / (ms * 1e6),
        'full_model_DRAM_payload_floor_ms': full_bytes / 32e6,
        'full_model_counted_macs': full_macs,
        'matrix_peak_equivalent_useful_work_fraction': full_macs / (ms * 1e6 * 4096),
        'probe_busy_compute_fraction': data['busy_compute']/data['total_latency'],
        'probe_busy_dram_fraction': data['busy_dram']/data['total_latency'],
        'probe_busy_either_fraction': data['busy_any']/data['total_latency'],
        'probe_layer_ms': (end-start)/1e6,
        'probe_layer_traffic_bytes': layer_bytes,
        'largest_kernel_spans_ms': sorted(
            [{'kernel': k, 'ms': (b-a)/1e6} for k, (a,b) in kernels.items()],
            key=lambda r: r['ms'], reverse=True)[:12],
        'interpretation': 'Payload rate is not hardware utilization. Busy intervals include stalls; '
                          'matrix peak equivalent work is not an independent free-capacity estimate. '
                          'Full-model traffic/work use the same one-layer extrapolation as latency.'
    }


def policy_metrics(key):
    source = ROOT / f'voyager_out/standard_sd_search_20260907/policy_search/{key}_mxnf4_int6/summary.json'
    data = read(source)
    records = read(data['source'])['records']
    base = data['training_selected']
    policy, costs = base['policy'], data['costs']
    counts, buckets = Counter(), defaultdict(Counter)
    hindsight_ms = 0
    for record in records:
        for conf, pred, target in zip(record['draft_confidence'], record['draft_argmax'], record['target_tokens']):
            bucket = '>=0.8' if conf >= .8 else '0.5-0.8' if conf >= .5 else '<0.5'
            buckets[bucket]['positions'] += 1
            buckets[bucket]['matches'] += pred == target
        for row in simulate_turn(record, policy):
            a, k = row['accepted'], row['k']
            counts['selected_guesses'] += k
            counts['accepted_guesses'] += a
            counts['unneeded_after_first_mismatch'] += max(0, k-a-1)
            counts['capped_steps'] += k < row['requested']
            counts['zero_k_steps'] += k == 0
            final = row['offset'] + row['appended'] == len(record['target_tokens'])
            catchup = 0 if final else (2 if a else 1)
            residual = record['draft_residual_length']
            sequential = catchup == 2 and (row['prefix_length']+a-1) % residual == residual-1
            hindsight_ms += interpolate(a+1, costs['target_ms']) + max(0,a-1)*costs['draft_ms']['1']
            if catchup:
                hindsight_ms += 2*costs['draft_ms']['1'] if sequential else interpolate(catchup, costs['draft_ms'])
    early = [dict(r, target_tokens=r['target_tokens'][:128]) for r in records]
    unlimited = [dict(r, target_residual_length=0) for r in records]
    return {
        'source': str(source.relative_to(ROOT)), 'policy': policy,
        'baseline_tok_s': base['tokens_per_second'],
        'tokens_per_step': base['tokens_per_step'],
        'target_fraction': base['target_ms']/base['total_ms'],
        'draft_fraction': base['draft_ms']/base['total_ms'],
        'half_draft_cost_tok_s_fixed_acceptance': 1000*base['tokens']/(base['target_ms']+.5*base['draft_ms']),
        'half_target_cost_tok_s_fixed_acceptance': 1000*base['tokens']/(.5*base['target_ms']+base['draft_ms']),
        'fixed_step_hindsight_truncation_tok_s': 1000*base['tokens']/hindsight_ms,
        'remove_target_boundary_guard_fixed_numerics_tok_s': evaluate(unlimited,policy,costs)['tokens_per_second'],
        'first128_tok_s': evaluate(early,policy,costs)['tokens_per_second'],
        'counts': dict(counts), 'confidence_buckets': dict(buckets),
        'caveat': 'Hindsight sees rejection before drafting; it is not executable and is not a global optimum bound. '
                  'Boundary-guard removal assumes a new transactional cache implementation and unchanged agreement.'
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    probes = {p.parent.name: schedule_metrics(p.parent) for p in OUT.glob('*/schedule.json')
              if (p.parent/'summary.json').exists()}
    eagle = next(r for r in read(ROOT/'voyager_out/eagle3_search_20260907/quant_final_summary.json')['candidates']
                 if r['config']['name'] == 'N24_D5_K6')
    e3 = eagle['all']
    result = {'probes': probes, 'policies': {key: policy_metrics(key) for key in ('jack160','llama1b')},
              'eagle3': {k:v for k,v in e3.items() if k != 'turns'},
              'eagle3_sensitivity_tok_s': eagle['sensitivity'], 'new_modal_spend_usd': 0}
    (OUT/'analysis.json').write_text(json.dumps(result, indent=2)+'\n')
    sources = [ROOT/'tools/profile_repo_efficiency.py', Path(__file__)]
    sources += list(OUT.glob('*/summary.json')) + list(OUT.glob('*/schedule.json'))
    (OUT/'manifest.json').write_text(json.dumps({str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                               for p in sources}, indent=2)+'\n')
    for name, row in probes.items():
        print(name, round(row['extrapolated_full_model_ms'],3), 'ms',
              round(row['full_model_payload_bandwidth_GBs'],2), 'GB/s payload')
    for name, row in result['policies'].items():
        print(name, json.dumps(row))


if __name__ == '__main__':
    main()
