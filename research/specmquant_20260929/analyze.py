"""Audit latency attribution, export tables and research figures."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent

def category(name, anchor=''):
    # HF tied embeddings can name the output projection embed_tokens.
    if ('lm_head' in name or re.search(r'(^|_)head(_|$)', name)
            or ('embed_tokens' in name and 'linear' in anchor) or 'log_softmax' in name):
        return 'Vocabulary head'
    if 'mlp_' in name:
        return 'FFN projections + fused tails'
    if any(f'{x}_proj' in name for x in ('q', 'k', 'v', 'o')):
        return 'Attention projections'
    if ('matmul_mx' in name or 'softmax' in name or name.startswith('bmm')
            or re.match(r'matmul_[12](_|$)', name)):
        return 'Attention products + softmax'
    if name.startswith('fc'):
        return 'Feature fusion'
    if any(x in name for x in ('quantize', 'transpose', 'index_copy', 'copy_', 'cat', 'slice_scatter')):
        return 'Quantize / layout / cache'
    return 'Norm / rotary / other'

def one(path):
    p = json.loads((path / 'operations.json').read_text())
    summary = json.loads((path / 'summary.json').read_text())
    manifest = json.loads((path / 'manifest.json').read_text())
    kernels = p['kernels']
    assert p['busy_any'] == p['total_cycles'], (path, 'idle time requires separate accounting')
    # Kernel spans include their own overlapped transfers and computation.
    # Add them only if they partition the complete scheduled timeline.
    assert sum(k['span'] for k in kernels) == p['total_cycles'], path
    for left, right in zip(kernels, kernels[1:]):
        assert left['end'] == right['start'], (path, left['kernel'], right['kernel'])
    layer_records = [r for r in p['records'] if re.search(r'layers_\d+_', r['node_name'] + r['kernel'])]
    layer_start = min((r['start'] for r in layer_records), default=0)
    layer_end = max((r['end'] for r in layer_records), default=0)
    factor = summary.get('extrapolated_layers', 1) / summary.get('probe_layers', 1)
    weighted = []
    components = Counter()
    compute_by_kernel, dram_by_kernel = Counter(), Counter()
    def add_event(r, count=1):
        if r['kind'] == 'compute':
            compute_by_kernel[r['kernel']] += (r['end'] - r['start']) * count
        if r['resource'] == ['dram']:
            dram_by_kernel[r['kernel']] += (r['end'] - r['start']) * count
    for r in p['records']:
        add_event(r)
    for skip in p['skips']:
        for eid in skip['template']:
            add_event(p['records'][eid], skip['repeats'])
    assert sum(compute_by_kernel.values()) == p['busy_compute'], path
    assert sum(dram_by_kernel.values()) == p['busy_dram'], path
    compute, dram, read, write = 0., 0., 0., 0.
    for k in kernels:
        inside = layer_end > layer_start and k['start'] >= layer_start and k['end'] <= layer_end
        scale = factor if inside else 1
        ms = k['span'] * scale / 1e6
        cat = category(k['kernel'], k['anchor'])
        components[cat] += ms
        compute += compute_by_kernel[k['kernel']] * scale / 1e6
        dram += dram_by_kernel[k['kernel']] * scale / 1e6
        read += k['read_bytes'] * scale
        write += k['write_bytes'] * scale
        weighted.append({'kernel': k['kernel'], 'component': cat, 'ms': ms,
                         'bound': k['bound'], 'layer_multiplier': scale})
    total = sum(components.values())
    expected = summary.get('extrapolated_full_model_ms', summary['latency_ms'])
    assert abs(total - expected) < 1e-5, (path, total, expected)
    return {'name': path.name, 'kind': manifest['kind'], 'precision': manifest['precision'],
            'tokens': manifest['tokens'], 'layers': manifest['layers'], 'layout': manifest['layout'],
            'total_ms': total, 'components_ms': dict(components), 'kernels': weighted,
            'compute_busy_ms': compute, 'dram_busy_ms': dram,
            'both_busy_ms': compute + dram - total,
            'compute_only_ms': total - dram, 'dram_only_ms': total - compute,
            'dram_read_bytes': read, 'dram_write_bytes': write,
            'hardware': p['hardware']}

def main():
    rows = []
    for path in sorted((ROOT / 'runs').iterdir()):
        if (path / 'operations.json').exists() and (path / 'summary.json').exists():
            rows.append(one(path))
    (ROOT / 'analysis.json').write_text(json.dumps(rows, indent=2))
    categories = list(dict.fromkeys(cat for r in rows for cat in r['components_ms']))
    with (ROOT / 'components.csv').open('w') as f:
        fields = ['name', 'total_ms', 'compute_busy_ms', 'dram_busy_ms', 'both_busy_ms', 'compute_only_ms', 'dram_only_ms', *categories]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({**{k: row[k] for k in fields if k in row}, **row['components_ms']})
    for row in rows:
        top = sorted(row['components_ms'].items(), key=lambda x: x[1], reverse=True)[:3]
        print(row['name'], round(row['total_ms'], 3), [(k, round(v, 2)) for k, v in top])
    return rows

if __name__ == '__main__':
    main()
