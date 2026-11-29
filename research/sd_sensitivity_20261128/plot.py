"""Figures for the speculative-decoding knob sensitivity (run sensitivity.py first).

fig1_response_curves.png   speedup as a share of each curve's best setting, three hardware bases
fig2_gain_vs_price.png     the two channels behind it on the Sphinx basis (NF4/INT6, 64 GB/s):
                           tokens per round (gain) and round time (price), both relative to baseline
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

HERE = Path(__file__).resolve().parent
SURFACE, INK, INK2, MUTED, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#8a8984', '#e4e3df'
# Hardware bases keep the repo's precision colours (BF16 blue, NF4 orange); aqua = the 32 GB/s basis.
BASES = [(('nf4', '64'), 'NF4/INT6, 64 GB/s (Sphinx)', '#eb6834'),
         (('bf16', '64'), 'BF16, 64 GB/s', '#2a78d6'),
         (('nf4', '32'), 'NF4/INT6, 32 GB/s', '#1baf7a')]
GAIN, PRICE = '#6250d6', '#eda100'          # figure 2: two measures, not bases, so two other hues
plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.spines.left': False, 'axes.axisbelow': True, 'font.size': 10,
    'legend.frameon': False, 'lines.linewidth': 2,
})

# (method, knob, title, x label, x ticks, log x?, baseline value)
PANELS = [
    ('EAGLE-3', 'N', 'EAGLE-3: tree size N', 'rows verified per round', [4, 8, 16, 32, 64, 128], True, 32),
    ('EAGLE-3', 'D', 'EAGLE-3: depth D', 'drafter passes in sequence per round', [1, 2, 3, 5, 7, 9], False, 5),
    ('EAGLE-3', 'K', 'EAGLE-3: width K', 'branches kept per level (top-K)', [1, 2, 3, 4, 5, 6, 8, 10], False, 10),
    ('DFlash + DDTree', 'N', 'DFlash + DDTree: tree size N', 'rows verified per round', [4, 8, 16, 32, 64, 128], True, 32),
    ('DFlash + DDTree', 'block', 'DFlash: block length', 'tokens drafted in one parallel pass', [5, 8, 10, 13, 17], False, 13),
    ('Chain SD (1B draft)', 'k', 'Chain SD: draft length k', '1B-model passes in sequence per round', [3, 4, 5, 6, 8, 12, 16], True, None),
]
ROWS = list(csv.DictReader((HERE/'curves.csv').open()))
SUMMARY = list(csv.DictReader((HERE/'summary.csv').open()))


def curve(method, knob, basis, xmin=None):
    pts = [r for r in ROWS if (r['method'], r['knob'], r['precision'], r['gb_s']) == (method, knob, *basis)]
    pts = sorted(pts, key=lambda r: float(r['value']))
    return [r for r in pts if xmin is None or float(r['value']) >= xmin]


def takeaway(method, knob, basis=('nf4', '64')):
    """One line per panel, computed from the Sphinx-basis curve."""
    pts = curve(method, knob, basis)
    best = max(pts, key=lambda r: float(r['speedup']))
    peak = float(best['speedup'])
    share = {int(float(r['value'])): 100*(1 - float(r['speedup'])/peak) for r in pts}
    ok = sorted(v for v, loss in share.items() if loss <= 3)
    if knob == 'N':
        return f'Sphinx: within 3% of the peak at {ok[0]} to {ok[-1]} rows'
    if knob == 'D':
        return f"Sphinx: peak at {best['value']}; 3 loses {share[3]:.0f}%, 7 loses {share[7]:.0f}%, 9 loses {share[9]:.0f}%"
    if knob == 'K':
        return f'Sphinx: within 3% of the peak from K = {ok[0]} up'
    if knob == 'block':
        return f'Sphinx: within 3% of the peak from {ok[0]} tokens up'
    return f"Sphinx: peak at k = {best['value']}; within 3% at {ok[0]} to {ok[-1]}"


def caveat(r):
    """Points that are not like-for-like with the rest of their curve (drawn hollow)."""
    return 'cannot fill' in r['flag'] or 'shallower than any exact replay' in r['flag']


def style_x(ax, ticks, log, label):
    if log:
        ax.set_xscale('log', base=2)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    pad = 1.18 if log else None
    ax.set_xlim(ticks[0]/pad, ticks[-1]*pad) if log else ax.set_xlim(ticks[0] - 0.5, ticks[-1] + 0.5)
    ax.set_xlabel(label)
    ax.tick_params(length=0)
    ax.grid(axis='x', visible=False)


def mark_baseline(ax, value, y_text):
    if value is None:
        return
    ax.axvline(value, color=MUTED, lw=0.9, zorder=1)
    ax.annotate('baseline', (value, y_text), xytext=(-4, 0), textcoords='offset points', ha='right', va='bottom',
                fontsize=8, color=MUTED)


def draw(ax, pts, y, color, lw=2.0, ms=6.5, zorder=3):
    xs = [float(r['value']) for r in pts]
    ax.plot(xs, y, color=color, lw=lw, zorder=zorder)
    for x, v, r in zip(xs, y, pts):
        hollow = caveat(r)
        ax.plot([x], [v], marker='o', ms=ms, color=SURFACE if hollow else color, mec=color if hollow else SURFACE,
                mew=1.6 if hollow else 1.4, zorder=zorder + 1)


def fig_response():
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 8.4), sharey=True)
    for ax, (method, knob, title, xlabel, ticks, log, base) in zip(axes.flat, PANELS):
        ax.axhspan(97, 100, color='#e9e8e3', zorder=0)
        for basis, _, color in reversed(BASES):                       # Sphinx basis drawn last, on top
            pts = curve(method, knob, basis, ticks[0])
            if not pts:
                continue
            best = max(float(r['speedup']) for r in pts)
            draw(ax, pts, [100*float(r['speedup'])/best for r in pts], color,
                 lw=2.4 if basis == BASES[0][0] else 1.6, ms=6.5 if basis == BASES[0][0] else 5.5,
                 zorder=5 if basis == BASES[0][0] else 3)
        ax.set_title(title, loc='left', fontsize=11, fontweight='bold', color=INK, pad=22)
        ax.text(0, 1.03, takeaway(method, knob), transform=ax.transAxes, fontsize=9, color=INK2).set_in_layout(False)
        style_x(ax, ticks, log, xlabel)
        ax.set_ylim(55, 102)
        mark_baseline(ax, base, 56)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.0f}%'))
    for ax in axes[:, 0]:
        ax.set_ylabel('Speedup, % of the best setting')
    axes[1, 1].text(0.03, 0.14, 'the three bases overlap', transform=axes[1, 1].transAxes, fontsize=8, color=MUTED)
    handles = [Line2D([], [], color=c, lw=2.4, marker='o', ms=6.5, mec=SURFACE, mew=1.4, label=name) for _, name, c in BASES]
    handles.append(Line2D([], [], color=INK2, lw=0, marker='o', ms=6.5, mfc=SURFACE, mec=INK2, mew=1.6,
                          label='not like-for-like (see note)'))
    handles.append(Patch(facecolor='#e9e8e3', edgecolor='none', label='within 3% of the best setting'))
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.045, 0.945), ncol=5, fontsize=9.5, labelcolor=INK,
               handlelength=2.2, columnspacing=2.0)
    fig.suptitle('Which speculative-decoding knob matters most? One knob moves, the others stay at baseline',
                 x=0.05, y=0.985, ha='left', fontsize=13.5, color=INK, fontweight='bold')
    fig.text(0.05, 0.012,
             'Hollow points: K = 1 and 2 cannot fill 32 rows, so they verify 7 and 23; D = 1 and 2 are re-scored from depth-3 replays (may read 1-3% low).\n'
             'EAGLE-3 N and K are re-scored from the saved candidate pools of seven exact replays (within about 1% of an exact replay).\n'
             'DFlash block length uses BF16 acceptance on every basis. Costs are compiled Voyager schedules. Greedy, lossless decoding.',
             fontsize=8.2, color=MUTED, va='bottom', linespacing=1.5)
    fig.tight_layout(rect=(0.03, 0.075, 0.99, 0.925), w_pad=2.2, h_pad=3.2)
    fig.savefig(HERE/'fig1_response_curves.png', dpi=160)
    plt.close(fig)


def fig_gain_price():
    basis = BASES[0][0]
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 8.4), sharey=True)
    for ax, (method, knob, title, xlabel, ticks, log, base) in zip(axes.flat, PANELS):
        pts = curve(method, knob, basis, ticks[0])
        ref = next((r for r in pts if float(r['value']) == base), None) if base else max(pts, key=lambda r: float(r['speedup']))
        gain = [float(r['tokens_per_round'])/float(ref['tokens_per_round']) for r in pts]
        price = [float(r['round_ms'])/float(ref['round_ms']) for r in pts]
        draw(ax, pts, price, PRICE)
        draw(ax, pts, gain, GAIN, zorder=5)
        ax.set_yscale('log')
        ax.yaxis.set_major_locator(FixedLocator([0.6, 0.8, 1.0, 1.25, 1.5, 2.0]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}x'))
        ax.set_ylim(0.55, 2.05)
        best = max(pts, key=lambda r: float(r['speedup']))
        ax.set_title(title, loc='left', fontsize=11, fontweight='bold', color=INK, pad=22)
        unit = {'N': 'row', 'D': 'level', 'K': 'branch', 'block': 'token', 'k': 'token'}[knob]
        lo, hi = PRICE_NOTE[(method, knob)]
        ax.text(0, 1.03, f'one more {unit} costs {lo}{hi}', transform=ax.transAxes, fontsize=9, color=INK2).set_in_layout(False)
        style_x(ax, ticks, log, xlabel)
        mark_baseline(ax, base if base else float(best['value']), 0.56)
        if not base:
            ax.texts[-1].set_text('best k')
    for ax in axes[:, 0]:
        ax.set_ylabel('Relative to the baseline setting (log scale)')
    handles = [Line2D([], [], color=GAIN, lw=2.2, marker='o', ms=6.5, mec=SURFACE, mew=1.4, label='tokens committed per round (gain)'),
               Line2D([], [], color=PRICE, lw=2.2, marker='o', ms=6.5, mec=SURFACE, mew=1.4, label='time per round (price)')]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.045, 0.945), ncol=2, fontsize=9.5, labelcolor=INK,
               handlelength=2.2, columnspacing=2.2)
    fig.suptitle('Why: every knob buys tokens with diminishing returns; what differs is the price of one more unit',
                 x=0.05, y=0.985, ha='left', fontsize=13.5, color=INK, fontweight='bold')
    fig.text(0.05, 0.012,
             'Sphinx basis: NF4/INT6 target and drafter, 64 GB/s. Speedup = tokens per round / time per round, so on this log scale the gap between the two\n'
             'lines is the speedup change against baseline: a setting wins where the gain line is above the price line. Hollow points as in figure 1.',
             fontsize=8.2, color=MUTED, va='bottom', linespacing=1.5)
    fig.tight_layout(rect=(0.03, 0.055, 0.99, 0.925), w_pad=2.2, h_pad=3.2)
    fig.savefig(HERE/'fig2_gain_vs_price.png', dpi=160)
    plt.close(fig)


def price_notes():
    """ms per unit on the Sphinx basis, read from marginal.csv (steps around the operating point)."""
    m = [r for r in csv.DictReader((HERE/'marginal.csv').open()) if (r['precision'], r['gb_s']) == ('nf4', '64')]

    def step(method, knob, a, b):
        return float(next(r['ms_per_unit'] for r in m if (r['method'], r['knob'], r['from'], r['to']) == (method, knob, str(a), str(b))))
    return {
        ('EAGLE-3', 'N'): (f"{step('EAGLE-3', 'N', 32, 40):.2f} ms up to 64 rows, ", f"{step('EAGLE-3', 'N', 64, 96):.1f} ms beyond"),
        ('EAGLE-3', 'D'): (f"{step('EAGLE-3', 'D', 5, 7):.1f} ms", ' (3.6% of a round)'),
        ('EAGLE-3', 'K'): (f"{step('EAGLE-3', 'K', 5, 6):.2f} ms", ' (0.04% of a round)'),
        ('DFlash + DDTree', 'N'): (f"{step('DFlash + DDTree', 'N', 32, 40):.2f} ms up to 64 rows, ",
                                   f"{step('DFlash + DDTree', 'N', 64, 80):.1f} ms beyond"),
        ('DFlash + DDTree', 'block'): (f"{step('DFlash + DDTree', 'block', 10, 13):.2f} ms", ' (still one pass)'),
        ('Chain SD (1B draft)', 'k'): (f"{step('Chain SD (1B draft)', 'k', 5, 6):.1f} ms", ' (7.5% of a round)'),
    }


if __name__ == '__main__':
    PRICE_NOTE = price_notes()
    fig_response()
    fig_gain_price()
    print('wrote fig1_response_curves.png, fig2_gain_vs_price.png')
