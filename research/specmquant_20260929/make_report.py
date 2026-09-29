"""Build exportable figures and a self-contained profile report from audited data."""
from collections import Counter
import json
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR', '/tmp/specmquant-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from analyze import main as analyze

ROOT = Path(__file__).resolve().parent
COLORS = ['#2864a0', '#ee9141', '#54a99b', '#9063af', '#d35d6e', '#8d9aa3', '#c5ad5e']

def main():
    rows = analyze()
    by = {r['name']: r for r in rows}
    out = []
    phase_data = []
    for prec in ('bf16', 'nf4'):
        get = lambda kind, n: by[f'{kind}_{prec}_n{n}']
        ar, verify, tree = [get('target', n) for n in (1, 7, 60)]
        draft, carry, frontier = get('draft', 1), get('carry', 4), get('frontier', 10)
        cases = [('AR', [(ar, 1)]), ('Standard SD, k=6', [(verify, 1), (draft, 6)]),
                 ('EAGLE-3, N=60', [(tree, 1), (carry, 1), (frontier, 5)])]
        for name, items in cases:
            components = Counter()
            for item, count in items:
                components.update({k: v * count for k, v in item['components_ms'].items()})
            total = sum(components.values())
            out.append({'precision': prec, 'method': name, 'round_ms': total,
                        'break_even_committed_tokens': total / ar['total_ms'],
                        'components_ms': dict(components)})
        phase_data.append({'precision': prec, 'target': [ar['total_ms'], verify['total_ms'], tree['total_ms']],
                           'draft': [0, 6 * draft['total_ms'], 5 * frontier['total_ms']],
                           'carry': [0, 0, carry['total_ms']]})
    (ROOT / 'rounds.json').write_text(json.dumps(out, indent=2))
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True, layout='constrained')
    for ax, row in zip(axes, phase_data):
        bottom = np.zeros(3)
        for key, label, color in [('target', 'Target forward / verification', COLORS[0]),
                                  ('draft', 'Sequential drafting / frontier expansions', COLORS[1]),
                                  ('carry', 'Accepted-feature carry (4 positions)', COLORS[2])]:
            ax.bar(np.arange(3), row[key], bottom=bottom, label=label, color=color, width=.62)
            bottom += np.array(row[key])
        for i, total in enumerate(bottom):
            ax.text(i, total + 7, f'{total:.1f}', ha='center')
        ax.set_xticks(range(3), ['AR', 'Standard SD\nk=6', 'EAGLE-3\nN=60, depth=5'])
        ax.set_title('BF16 reference' if row['precision'] == 'bf16' else 'Sphinx NF4 / INT6')
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('Modeled neural time per round (ms)')
    ymax = max(sum(row[key][i] for key in ('target', 'draft', 'carry'))
               for row in phase_data for i in range(3))
    axes[0].set_ylim(0, ymax * 1.16)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=1, frameon=False,
               title='Compiler estimates; acceptance, control and commit costs excluded', title_fontsize=9)
    fig.suptitle('Llama-3.1-8B: matched Voyager phase costs\n64×64 array · 128 vector lanes · 64 GB/s · 2 MiB scratchpad', fontsize=13)
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(ROOT / f'phase_breakdown.{ext}', dpi=180)
    plt.close(fig)

    categories = ['FFN projections + fused tails', 'Attention projections', 'Attention products + softmax',
                  'Vocabulary head', 'Quantize / layout / cache', 'Norm / rotary / other']
    names = [f'target_{prec}_n{n}' for prec in ('bf16', 'nf4') for n in (1, 7, 60)]
    fig, ax = plt.subplots(figsize=(11, 5.6), layout='constrained')
    bottom = np.zeros(len(names))
    for cat, color in zip(categories, COLORS):
        values = [by[name]['components_ms'].get(cat, 0) for name in names]
        ax.bar(range(len(names)), values, bottom=bottom, color=color, label=cat, width=.68)
        bottom += np.array(values)
    for i, total in enumerate(bottom):
        ax.text(i, total + 4, f'{total:.1f}', ha='center')
    ax.set_xticks(range(6), ['BF16\nN=1', 'BF16\nN=7', 'BF16\nN=60', 'NF4/INT6\nN=1', 'NF4/INT6\nN=7', 'NF4/INT6\nN=60'])
    ax.set_ylabel('Modeled full-target forward time (ms)')
    ax.set_title('Target operator latency: FFN projections dominate\nKernel spans include their overlapped DMA; decoder layer extrapolated to 32 layers')
    ax.grid(axis='y', alpha=.2)
    ax.set_axisbelow(True)
    fig.legend(loc='outside lower center', ncol=3, frameon=False, fontsize=9)
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(ROOT / f'operator_breakdown.{ext}', dpi=180)
    plt.close(fig)

    text = ['Fresh Voyager operation profiles, September 29, 2026.\n',
            'These are compiler schedule estimates for architecture-matched Llama-3.1-8B-Instruct and the complete one-layer EAGLE-3 adapter. They are **not GPU measurements, silicon measurements, trained-model acceptance results, or measured end-to-end SD speedups**. Standard SD uses a Llama-3.2-1B drafter.\n',
            'The same compiler and hardware configuration are used throughout: commit `67a0e907f02c8af29ec4061187e786fb89b97d23`, 64×64 matrix array, 128 vector lanes, 1 GHz, 2 MiB scratchpad, 64 GB/s assumed DRAM, 16 banks × 128-byte bank width, double buffering, and 512/1152/512 local buffer elements. See each `runs/*/summary.json` for the complete configuration. DRAM/bank parameters and buffer mapping are modeling assumptions. BF16 is Voyager’s reference schedule; NF4/INT6 is its Sphinx quantized path. Neither is GPU SmoothQuant W8A8.\n',
            'Weights are seeded random. Target linears use NF4 weights/activations and INT6 attention/head inputs; the EAGLE draft uses NF4 weights and INT6 activations. Norms/softmax and persistent KV storage are BF16. There is no KIVI. The prefix has 1,024 tokens and the static cache has 2,048 slots; dense attention processes the allocated extent even where masked. EAGLE carry concatenates three 4,096-wide target feature streams and uses a 32,000-token draft head; the target head has 128,256 outputs.\n',
            'Each ordinary Llama probe compiles one decoder layer plus the embedding/head. Full-model estimates multiply only the decoder-block span by the layer count (32 target, 16 draft). The complete EAGLE adapter is compiled directly. `analyze.py` verifies that kernel spans partition elapsed time exactly, expands folded loop event counts for resource accounting, and checks component sums against the extrapolated result. A separate two-layer run checks target extrapolation.\n',
            '![Phase costs](phase_breakdown.png)\n',
            '| Precision | Modeled work | Neural time/round (ms) | Break-even output tokens/round |\n|---|---|---:|---:|']
    for row in out:
        text.append(f"| {row['precision']} | {row['method']} | {row['round_ms']:.2f} | {row['break_even_committed_tokens']:.3f} |")
    text += ['\nA standard-SD row prices six warm one-token draft forwards plus seven target verification positions. Draft cache catch-up after rejection/bonus tokens is excluded and must be added in a complete decoder. An EAGLE row prices one four-position accepted-feature carry, five ten-wide frontier forwards and 60 target verification positions. The carry width is a defined profiling scenario, not a measured acceptance length. A binary dense tree mask is a cost surrogate for the target’s actual dynamic tree; the equal-size chain control checks this estimator assumption.\n',
             'Divide total round time by **measured committed output tokens**, including a correction/bonus token where applicable, before comparing throughput. The break-even column gives a lower bound on the required mean committed tokens because control/state costs are excluded. No acceptance trace from another precision/model is reused.\n',
             'All rows exclude initial prefill, target feature export, top-k/sampling, posterior checks, tree construction, accepted-path KV compaction and host/controller overhead. The EAGLE draft head log-softmax is included. End-to-end measurements must add the excluded work.\n',
             '![Target operator breakdown](operator_breakdown.png)\n',
             '| Target precision / positions | Total ms | FFN ms | Attention projection ms | Attention products + softmax ms | Head ms |\n|---|---:|---:|---:|---:|---:|']
    for name in names:
        row=by[name]; c=row['components_ms']
        text.append(f"| {row['precision']} / {row['tokens']} | {row['total_ms']:.2f} | {c.get(categories[0],0):.2f} | {c.get(categories[1],0):.2f} | {c.get(categories[2],0):.2f} | {c.get(categories[3],0):.2f} |")
    text += ['\n| 60-position target | Elapsed ms | Compute-unit busy ms | DRAM busy ms | Overlapping busy ms |\n|---|---:|---:|---:|---:|']
    for precision in ('bf16', 'nf4'):
        row=by[f'target_{precision}_n60']
        text.append(f"| {precision} | {row['total_ms']:.2f} | {row['compute_busy_ms']:.2f} | {row['dram_busy_ms']:.2f} | {row['both_busy_ms']:.2f} |")
    text += ['\nBusy times overlap and must not be added as latency. Compute-unit occupancy includes the compiler’s utilization and local data-movement cost; it is not a count of ideal arithmetic cycles alone. NF4 reduces DRAM service substantially while the modeled matrix-side service remains similar, explaining the limited verification gain.\n']
    text += ['\nRemaining time is quantization, layout/cache operations, normalization, rotary and other elementwise work. Fused tails are charged to their projection, so this is a kernel attribution, not an artificial separation of operations already fused in hardware.\n',
             '| NF4 modeled round | FFN share | Head share |\n|---|---:|---:|']
    for row in out:
        if row['precision']=='nf4':
            text.append(f"| {row['method']} | {100*row['components_ms'].get(categories[0],0)/row['round_ms']:.1f}% | {100*row['components_ms'].get('Vocabulary head',0)/row['round_ms']:.1f}% |")
    text += ['\nFor the NF4 EAGLE-3 scenario, target verification is 154.39 ms and draft/carry work is 39.53 ms: about 79.6% versus 20.4%. All vocabulary projections and draft log-softmax together occupy 10.5% of the modeled round. Even making that entire head work free could improve this fixed schedule by at most about 1.12x. Halving the target FFN spans alone would give about 1.31x under a fixed-schedule, unchanged-acceptance what-if. These are optimization budgets, not achieved speedups.\n',
             'Quantization accelerates AR by 260.99/77.43 = 3.37x, while the 60-position target verification improves by only 283.80/154.39 = 1.84x. Its verification/AR ratio therefore rises from 1.087 to 1.994. This explains a loss of relative SD gain in this Sphinx cost model even when the drafter is also quantized. It does not establish the A100 W8A8 mechanism; the formats and hardware differ.\n']
    text += ['\nThe NF4 gate projection illustrates the tile effect: at N=7 it has about 10.6% modeled matrix utilization; at N=60 it has about 90.9%. Its compute service time is approximately 0.946 ms per layer at both shapes. Consequently, changing proposal count within a tile has a very different cost from the ideal smoothly increasing FLOP model. This is compiler cost-model evidence, not an RTL validation.\n',
             '| NF4 control | Full target ms | Change vs matched reference |\n|---|---:|---:|']
    controls = [('target_nf4_n24','target_nf4_n60'), ('target_nf4_n60_chain','target_nf4_n60'),
                ('target_nf4_n60_bw256','target_nf4_n60'), ('target_nf4_n60_vu256','target_nf4_n60'),
                ('target_nf4_n7_array8x64','target_nf4_n7'), ('target_nf4_n7_layers2','target_nf4_n7')]
    for name, ref in controls:
        if name in by:
            row=by[name]; delta=100*(row['total_ms']/by[ref]['total_ms']-1)
            text.append(f"| {name} | {row['total_ms']:.3f} | {delta:+.2f}% |")
    text += ['\nThe 8×64 experiment has one eighth the matrix PEs; it is a geometry/cost-model diagnostic, not an equal-area architecture comparison. Hardware changes trigger retile/recompile. Reducing nominal array dimensions is not guaranteed to reduce elapsed time. The bandwidth and vector-width controls hold all other explicit hardware fields fixed.\n',
             'The wider-vector control is unexpectedly slower: 163.25 ms versus 154.39 ms (+5.7%). FFN and attention-projection costs stay unchanged; quantization/layout/cache and other vector work increase. This non-monotonic result calls for auditing padding, vector tiling and the utilization model before drawing an architectural conclusion. It is not evidence that a physically wider vector unit is intrinsically slower.\n',
             'The campaign completed 18 successful compiler profiles (including the separate geometry probe) and one failed MXINT8 diagnostic. MXINT8 fails with `ValueError: dtype is not a valid dtype: None` in tiling dtype handling. This is a compiler limitation, not a W8A8 timing result. Inspect `campaign.json` and individual logs; no successful NF4 result should be relabeled W8A8.\n',
             'The [research analysis and experiment plan](research_notes.md) explains the paper, derives the FP16/W8A8 invariance condition and evaluates research directions against related work. Raw operation records, per-kernel tables, Perfetto traces and compiler workbooks are in `runs/`; `components.csv`, `analysis.json` and `rounds.json` are the compact outputs. All new artifacts are isolated in this directory; the original research/compiler checkouts are read-only inputs.\n',
             'Reproduce with:\n\n```sh\n/opt/anaconda3/bin/python -B research/specmquant_20260929/run_campaign.py\n/opt/anaconda3/bin/python -B research/specmquant_20260929/make_report.py\n```\n',
             'The extra array-geometry probe was run with `run_profile.py --kind target --tokens 7 --precision nf4 --array 8,64 --output research/specmquant_20260929/runs/target_nf4_n7_array8x64`. Existing successful outputs are reused by the campaign; use a new output root for a changed implementation or environment.']
    (ROOT / 'profile_report.md').write_text('\n'.join(text)+'\n')

if __name__ == '__main__':
    main()
