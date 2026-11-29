"""Plot the EAGLE-3 greedy depth sweep from table.csv (run summarize.py first)."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader((HERE/'table.csv').open()))
COLORS = {32: '#2a78d6', 48: '#eb6834', 64: '#1baf7a'}
INK, MUTED, SURFACE = '#0b0b0b', '#52514e', '#fcfcfb'
PANELS = [('bf16', '64'), ('nf4', '64')]
PANELS = [p for p in PANELS if any(r['precision'] == p[0] and r['gb_s'] == p[1] for r in rows)]
NAME = {'bf16': 'BF16 target + drafter (6 questions, 692 tokens)',
        'nf4': 'Sphinx NF4/INT6 target + INT6 drafter (12 questions, 1,820 tokens)'}

fig, axes = plt.subplots(len(PANELS), 2, figsize=(10, 4.2*len(PANELS)), squeeze=False, facecolor=SURFACE)
for i, (p, bw) in enumerate(PANELS):
    sub = [r for r in rows if r['precision'] == p and r['gb_s'] == bw]
    for j, (key, label) in enumerate([('tokens_per_round', 'Tokens committed per round'),
                                      ('speedup', f'Speedup over plain decoding ({bw} GB/s)')]):
        ax = axes[i][j]
        ax.set_facecolor(SURFACE)
        ends = []
        for n, color in COLORS.items():
            pts = sorted((int(r['depth']), float(r[key])) for r in sub if int(r['N']) == n)
            if not pts:
                continue
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color=color, lw=2, marker='o', ms=7, mec=SURFACE, mew=1.5, label=f'{n} rows')
            ends.append((ys[-1], xs[-1]))
        lo, hi = ax.get_ylim()
        gap, last = (hi - lo)*0.055, None          # keep end labels from colliding
        for y, x in sorted(ends):
            at = y if last is None else max(y, last + gap)
            ax.annotate(f'{y:.2f}' + ('x' if key == 'speedup' else ''), (x, at), xytext=(8, 0),
                        textcoords='offset points', va='center', color=INK, fontsize=9)
            last = at
        depths = sorted({int(r['depth']) for r in sub})
        ax.set_xticks(depths)
        ax.set_xlim(depths[0] - 0.4, depths[-1] + 1.2)
        ax.set_xlabel('Depth (sequential drafter passes per round)', color=MUTED)
        ax.set_title(label, loc='left', fontsize=11, color=INK)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.2f' if key == 'speedup' else '%.1f'))
        if key == 'speedup':
            ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
        ax.grid(axis='y', color='#e4e3df', lw=0.8)
        ax.tick_params(colors=MUTED, length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        if j == 0:
            ax.legend(frameon=False, title='Tree size', loc='lower right', labelcolor=INK)
    axes[i][0].text(0, 1.14, NAME[p], transform=axes[i][0].transAxes, fontsize=12, fontweight='bold', color=INK).set_in_layout(False)
fig.suptitle('EAGLE-3 greedy depth sweep (offline oracle replay, top-K 10)', x=0.02, ha='left',
             fontsize=13, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.96), w_pad=3, h_pad=3)
fig.savefig(HERE/'depth_sweep.png', dpi=160, facecolor=SURFACE)
print('wrote', HERE/'depth_sweep.png')
