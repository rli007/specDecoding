"""Build the November 17 presentation figures from saved, local evidence only.

Run from any directory with a Python that provides matplotlib and numpy:
  MPLCONFIGDIR=/tmp/specdecoding-mpl /opt/anaconda3/bin/python \
      research/outline_20261116/make_presentation_assets.py

No GPU jobs, API requests, compiler runs, or model downloads. Source CSVs are
rounded exports; assertions deliberately allow their documented rounding.
"""
from pathlib import Path
import csv
import hashlib
import json
import os
import textwrap

os.environ.setdefault('MPLCONFIGDIR', '/tmp/specdecoding-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / 'figures_20261117'
OUT.mkdir(exist_ok=True)
BLUE, ORANGE, GREEN, GRAY = '#2563a6', '#d47632', '#20816e', '#66758b'
INK, MUTED = '#182c43', '#53657a'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.labelcolor': INK, 'text.color': INK, 'axes.edgecolor': '#c2cbd5',
    'axes.titleweight': 'bold', 'axes.titlesize': 14, 'figure.facecolor': 'white',
    'axes.axisbelow': True, 'grid.color': '#e3e8ee', 'legend.frameon': False,
    'savefig.facecolor': 'white', 'svg.fonttype': 'none'})
SOURCES = {}
NUMBERS = []
MANIFEST = []

def read(path):
    p = ROOT / path
    SOURCES[path] = hashlib.sha256(p.read_bytes()).hexdigest()
    if p.suffix == '.csv':
        return list(csv.DictReader(p.open()))
    return json.loads(p.read_text())

CSV = 'research/sphinx_vllm_methods_20261113/sphinx_numbers.csv'
ROWS = read(CSV)
FIELDS = ['tokens_per_step', 'verify_ms', 'step_ms', 'tok_s', 'plain_ms', 'speedup']
for row in ROWS:
    for field in FIELDS:
        row[field] = float(row[field])
    row['verify_rows'] = int(row['verify_rows'])
    assert abs(row['tok_s'] - 1000 * row['tokens_per_step'] / row['step_ms']) < .003
    assert abs(row['speedup'] - row['tokens_per_step'] * row['plain_ms'] / row['step_ms']) < .0005

def chosen(basis, method='DFlash + DDTree'):
    found = [r for r in ROWS if r['basis'] == basis and r['method'] == method and r['chosen'] == 'True']
    assert len(found) == 1, (basis, method)
    return found[0]

def save(fig, name, title, note, sources, purpose, numbers):
    fig.suptitle(title, x=.04, y=.97, ha='left', fontsize=19, weight='bold')
    fig.text(.04, .025, textwrap.fill(note, 156), fontsize=9, color=MUTED, va='bottom')
    fig.subplots_adjust(left=.09, right=.97, bottom=.20, top=.82, wspace=.32)
    if name == '06_quality_intervals':
        fig.subplots_adjust(left=.35, right=.98)
    if name == '05_negative_experiments':
        fig.subplots_adjust(left=.12, right=.97, wspace=.52)
    for ext in ['png', 'svg']:
        fig.savefig(OUT / f'{name}.{ext}', dpi=180)
    plt.close(fig)
    MANIFEST.append({'id':name, 'title':title, 'purpose':purpose,
                     'caption':note, 'sources':sources,
                     'png':str((OUT / f'{name}.png').relative_to(HERE)),
                     'svg':str((OUT / f'{name}.svg').relative_to(HERE))})
    for label, values in numbers:
        for metric, value in values.items():
            NUMBERS.append({'figure':name, 'row':label, 'metric':metric, 'value':value})

def current():
    fig, axs = plt.subplots(1, 2, figsize=(14, 7))
    labels=['DFlash\nchain', 'EAGLE-3\ntree', 'DFlash +\nDDTree']
    methods=['DFlash chain', 'EAGLE-3 greedy', 'DFlash + DDTree']
    numbers=[]
    for ax,basis,color in zip(axs,['BF16, 64 GB/s','NF4, 64 GB/s'],[GRAY,BLUE]):
        rs=[chosen(basis,m) for m in methods]
        verify=np.array([r['verify_ms']/r['tokens_per_step'] for r in rs])
        draft=np.array([(r['step_ms']-r['verify_ms'])/r['tokens_per_step'] for r in rs])
        ax.bar(range(3),verify,color=color,label='Target verification')
        ax.bar(range(3),draft,bottom=verify,color=ORANGE,label='Drafting + carry')
        ax.set_xticks(range(3),labels);ax.set_ylim(0,108)
        ax.set_title(basis.replace('NF4','NF4/INT6'));ax.set_ylabel('Modeled ms / committed token (lower is better)')
        for i,r in enumerate(rs):
            ax.text(i,verify[i]+draft[i]+2, f"{r['tok_s']:.1f} tok/s\n{r['speedup']:.2f}x",ha='center',fontsize=11)
            numbers.append((basis+' | '+r['method'], {k:r[k] for k in FIELDS}))
        ax.grid(axis='y');ax.legend(loc='upper right',fontsize=10)
    save(fig,'01_current_comparison','One-pass tree drafting gives the best modeled time per token',
         '16 shared MT-Bench first turns, <=160 tokens, user-only template; oracle replay + Voyager db08440. Each method uses its in-sample best tested shape. NF4 acceptance is fake-quant measured; no controller, tree build, or KV gather. These are projections, not chip timings.',
         [CSV],'Core: compare cost per output token; avoids ranking by acceptance alone.',numbers)

def factors():
    rs=[]
    for basis in ['BF16, 64 GB/s','NF4, 64 GB/s']:
        rs.append(next(r for r in ROWS if r['basis']==basis and r['method']=='DFlash + DDTree' and r['verify_rows']==40))
    b,q=rs
    factors=[q['tokens_per_step']/b['tokens_per_step'],q['plain_ms']/b['plain_ms'],b['step_ms']/q['step_ms']]
    heights=np.cumprod([1]+factors)*b['speedup']
    fig,ax=plt.subplots(figsize=(14,7))
    ax.plot(range(4),heights,marker='o',markersize=12,lw=3,color=BLUE)
    labels=['BF16 speedup','Change acceptance\nonly','Also change plain-\ndecode time','Also change complete\nround time = NF4']
    ax.set_xticks(range(4),labels);ax.set_ylim(0,4.9);ax.set_ylabel('Speculative speedup vs same-precision plain decode')
    ax.grid(axis='y')
    for i,h in enumerate(heights):ax.text(i,h+.14,f'{h:.2f}x',ha='center',weight='bold')
    for i,f in enumerate(factors):ax.text(i+.5,(heights[i]+heights[i+1])/2+.26,f'multiply by {f:.3f}',ha='center',fontsize=12,color=ORANGE)
    save(fig,'02_factor_decomposition','The faster plain-decode baseline explains most of the lost multiplier',
         'Exact algebra at a FIXED block-13, 40-row DFlash tree; intermediate points are accounting substitutions, not measured configurations or causal ablations. S = accepted tokens x plain ms / round ms. Same 16 prompts; each precision uses its own reference. Cost omissions are unchanged.',
         [CSV],'Core: separate acceptance, baseline, and round-cost contributions.',
         [('fixed_40_rows',dict(zip(['acceptance_ratio','plain_time_ratio','round_time_inverse_ratio'],factors))),('speedups',{'BF16':heights[0],'NF4':heights[-1]})])

def absolute():
    bases=['BF16, 64 GB/s','INT8, 64 GB/s','NF4, 64 GB/s','NF4, 32 GB/s','NF4, 64 GB/s, 2x feed*']
    labels=['BF16\n64 GB/s','INT8*\n64 GB/s','NF4\n64 GB/s','NF4\n32 GB/s','NF4, 2x feed*\n64 GB/s']
    rs=[chosen(b) for b in bases];fig,axs=plt.subplots(1,2,figsize=(14,7))
    for ax,key,title in zip(axs,['speedup','tok_s'],['Relative speedup (each own baseline)','Absolute throughput (common units)']):
        bars=ax.bar(range(5),[r[key] for r in rs],color=[GRAY,GREEN,BLUE,BLUE,ORANGE])
        for i in [1,4]:bars[i].set_hatch('//');bars[i].set_edgecolor('white')
        ax.set_xticks(range(5),labels,fontsize=10);ax.set_title(title)
        ax.set_ylim(0,4.6 if key=='speedup' else 47)
        ax.set_ylabel('Speedup vs same-precision plain' if key=='speedup' else 'Modeled committed tokens / second')
        ax.grid(axis='y')
        for i,r in enumerate(rs):ax.text(i,r[key]+(.1 if key=='speedup' else 1),f"{r[key]:.2f}"+('x' if key=='speedup' else ''),ha='center',fontsize=11)
    save(fig,'03_absolute_vs_relative','A larger speedup at lower bandwidth does not mean faster decoding',
         'DFlash block 13 + DDTree, best tested size on each basis; 16 prompts, oracle acceptance. INT8* borrows BF16 acceptance; 2x feed* is hypothetical, not RTL-calibrated. NF4 32 GB/s is slower in absolute terms despite its larger speculative multiplier. No end-to-end overhead.',
         [CSV],'Core: prevent misleading comparisons across different baselines.',[(b,{k:r[k] for k in ['speedup','tok_s','plain_ms','verify_rows']}) for b,r in zip(bases,rs)])

def tree():
    bases=['BF16, 64 GB/s','NF4, 64 GB/s','NF4, 32 GB/s']
    fig,axs=plt.subplots(1,2,figsize=(14,7));numbers=[]
    for basis,color in zip(bases,[GRAY,BLUE,GREEN]):
        rs=sorted([r for r in ROWS if r['basis']==basis and r['method']=='DFlash + DDTree'],key=lambda r:r['verify_rows'])
        rs=[r for r in rs if r['verify_rows']<=80]
        best=chosen(basis);label=basis.replace(', 64 GB/s, 2x feed*',' 64 GB/s + 2x feed*')
        for ax,key in zip(axs,['tokens_per_step','tok_s']):
            ax.plot([r['verify_rows'] for r in rs],[r[key] for r in rs],'.-',color=color,label=label)
        axs[1].scatter(best['verify_rows'],best['tok_s'],s=110,marker='*',color=color,zorder=4)
        axs[1].annotate(f"N={best['verify_rows']}",(best['verify_rows'],best['tok_s']),xytext=(8,6),textcoords='offset points',color=color,fontsize=11)
        numbers.extend((basis+f" | N={r['verify_rows']}",{k:r[k] for k in ['tokens_per_step','tok_s','speedup']}) for r in rs)
    axs[0].set_title('More rows keep improving proposal coverage');axs[1].set_title('But the throughput optimum moves')
    axs[0].set_ylabel('Committed tokens / round');axs[1].set_ylabel('Modeled committed tokens / second')
    for ax in axs:ax.set_xlabel('Target verification rows N (includes root)');ax.grid();ax.set_xlim(0,82)
    axs[0].legend(fontsize=10,loc='lower right');axs[0].set_ylim(2.7,5.5)
    save(fig,'04_tree_budget','Choose a tree for its cost curve, not for its acceptance alone',
         'Fixed block 13; same 16 prompts. BF16/64 chooses N=56; NF4/64 N=40; NF4/32 N=24. Stars are in-sample maxima among saved candidates, not statistically established unique optima. NF4 acceptance is fake-quant oracle replay. Overlapping acceptance curves are intentional.',
         [CSV],'Core: hardware-aware tree selection.',numbers)

def negatives():
    npath='research2/specmquant_20260929/experiments/spare_rows/neural.json'
    fpath='research2/specmquant_20260929/experiments/future_features/results.json'
    n=read(npath);f=read(fpath)
    keys=['N24_D5_K6_control','N24_D5_K6_longcopy60','N24_D9_K4','N24_D13_K4']
    ns=[next(c for c in n['candidates'] if c['config']['name']==k)['all'] for k in keys]
    runs=[f['runs'][k]['summary'] for k in ['grid_initial','grid_normalized','grid_distilled','bank_qv','bank_all']]
    native=runs[0]['native_heldout'];vals=[native]+[r['heldout'] for r in runs]
    fig,axs=plt.subplots(1,2,figsize=(14,7));numbers=[]
    axs[0].barh(range(4),[r['tokens_per_second'] for r in ns],color=[BLUE,GRAY,GRAY,GRAY])
    axs[0].set_yticks(range(4),['EAGLE control','+ copied spans','Depth 9','Depth 13']);axs[0].invert_yaxis()
    axs[0].set_xlim(0,25);axs[0].set_xlabel('Modeled tokens/s (historical cost basis)');axs[0].set_title('More accepted tokens can still be slower')
    for i,r in enumerate(ns):
        change=r['tokens_per_second']/ns[0]['tokens_per_second']-1
        axs[0].text(r['tokens_per_second']+.3,i,f"{change:+.1%}",va='center',fontsize=11)
        numbers.append((keys[i],{k:r[k] for k in ['tokens_per_second','tokens_per_step']}))
    axs[1].barh(range(6),vals,color=[BLUE]+[GRAY]*5)
    axs[1].set_yticks(range(6),['Frozen DFlash','Endpoint grid','Normalized grid','Distilled grid','Shared bank Q/V','Shared bank all']);axs[1].invert_yaxis()
    axs[1].set_xlabel('Held-out useful tokens / round');axs[1].set_xlim(0,4.2);axs[1].set_title('Spare rows need a capable predictor')
    for i,v in enumerate(vals):axs[1].text(v+.05,i,f'{v:.2f}',va='center',fontsize=11)
    for ax in axs:ax.grid(axis='x')
    numbers.extend((k,{'tokens_per_round':v}) for k,v in zip(['native','grid','normalized','distilled','bank_qv','bank_all'],vals))
    save(fig,'05_negative_experiments','Exploration narrowed the opportunity: useful predictions, not more work',
         'Separate studies: left, 12 quantized-reference prompts on the September 32 GB/s / vector64 basis (oracle, controller allowance included); right, BF16 proposal replay, 16 held-out prompts, 509 training cases. Do not compare absolute values across panels. Small adaptation studies do not disprove pretrained forecasting methods.',
         [npath,fpath],'Core: include negative results and the lessons they support.',numbers)

def quality():
    path='research/typical_quality_20261117/summary.json';data=read(path)
    rs=data['paired'];fig,ax=plt.subplots(figsize=(14,7))
    labels=['BF16 greedy control vs plain (48 q)','BF16 typical N64 vs plain (64 q)',
            'BF16 typical N32 vs plain (64 q)','NF4 plain vs BF16 plain (16 q)',
            'NF4 typical N64 vs NF4 plain (16 q)','NF4 typical N32 vs NF4 plain (16 q)']
    for i,r in enumerate(rs):
        c=BLUE if i<3 else ORANGE
        ax.errorbar(r['mean'],i,xerr=[[r['mean']-r['lo']],[r['hi']-r['mean']]],fmt='o',capsize=5,color=c,ms=8)
        ax.text(.82,i,f"{r['mean']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]",va='center',fontsize=10)
    ax.axvline(0,color=GRAY,lw=1);ax.set_yticks(range(6),labels);ax.invert_yaxis();ax.set_xlim(-1.6,1.65)
    ax.set_xlabel('Paired judge-score difference (1–10 scale), bootstrap 95% interval');ax.grid(axis='x')
    save(fig,'06_quality_intervals','The quality pilot is inconclusive; it does not establish equivalence',
         'Saved Nov 17 judgments, GPT-4o-2024-08-06; one pass, first turns truncated at 256 tokens. Intervals resample questions, not judge repetitions. NF4 has only two questions/category. BF16 typical N64 coding: -1.9 [-3.4,-0.5], exploratory among eight categories. Neither zero-crossing intervals nor similar means prove no loss.',
         [path],'Core: quality uncertainty and distinct numerical references.',[(r['model'],{k:r[k] for k in ['n','mean','lo','hi']}) for r in rs])

def mvu():
    q=chosen('NF4, 64 GB/s');b=chosen('BF16, 64 GB/s')
    plain=np.linspace(q['plain_ms'],140,150);speed=q['tokens_per_step']*plain/q['step_ms'];quant=b['plain_ms']/plain
    total=np.full_like(plain,b['plain_ms']*q['tokens_per_step']/q['step_ms'])
    fig,ax=plt.subplots(figsize=(14,7))
    ax.plot(plain,quant,label='Quantization speedup vs BF16 plain',color=GRAY,lw=3)
    ax.plot(plain,speed,label='Speculation speedup vs NF4 plain',color=BLUE,lw=3)
    ax.plot(plain,total,label='Product = total vs BF16 plain (held fixed)',color=GREEN,lw=3)
    ax.axvline(132.12,ls=':',color=ORANGE);ax.text(130.7,5.5,'Illustrative 132 ms anchor\nNOT a calibrated MVU result',ha='right',color=ORANGE,fontsize=12)
    ax.set_xlabel('Assumed NF4 sequential time (ms/token)');ax.set_ylabel('Speedup');ax.set_ylim(0,8);ax.grid();ax.legend(loc='center left')
    save(fig,'07_mvu_sensitivity','An uncertain baseline changes the split between the two speedups',
         'Sensitivity calculation only: hold DFlash N40 round time (173.142 ms), acceptance (4.6052), and BF16 baseline (261.695 ms) fixed; vary NF4 plain time. The fixed 6.96x product is an algebraic identity, not proof total performance survives hardware repricing. Reprice ALL affected kernels if the feed contract changes.',
         [CSV],'Core: identify precisely what the unresolved MVU feed assumption changes.',
         [('endpoints',{'plain_low':plain[0],'plain_high':plain[-1],'product':total[0],'spec_low':speed[0],'spec_high':speed[-1]})])

def overhead():
    d=chosen('NF4, 64 GB/s');e=chosen('NF4, 64 GB/s','EAGLE-3 greedy')
    cross=e['step_ms']*d['tokens_per_step']/e['tokens_per_step']-d['step_ms']
    x=np.linspace(0,30,151);y=1000*d['tokens_per_step']/(d['step_ms']+x)
    fig,ax=plt.subplots(figsize=(14,7));ax.plot(x,y,lw=3,color=BLUE,label='DFlash + DDTree with added omitted cost')
    ax.axhline(e['tok_s'],color=ORANGE,lw=2,label='EAGLE-3 (existing modeled cost held fixed)')
    ax.axvline(cross,color=GRAY,ls='--');ax.scatter([cross],[e['tok_s']],s=90,color=INK)
    ax.annotate(f'Tie at +{cross:.1f} ms / DFlash round\n(~{cross/d["tokens_per_step"]:.2f} ms/output token)',xy=(cross,e['tok_s']),xytext=(cross+3,e['tok_s']+1),arrowprops={'arrowstyle':'->','color':GRAY})
    ax.set_xlabel('Extra cost charged only to DFlash (ms / round)');ax.set_ylabel('Modeled committed tokens / second');ax.set_ylim(22,28);ax.set_xlim(0,30);ax.grid();ax.legend(loc='lower left')
    save(fig,'08_overhead_sensitivity','The current method lead is small enough that omitted work matters',
         'Analytic ranking sensitivity, NOT measured controller cost. NF4/64, 16 prompts; DFlash N40 and EAGLE d5/K10 N40. Real comparison must add each method\'s controller, selection, KV gather and state work, divided by its own output yield. This one-sided perturbation is a useful error budget, not an overhead estimate.',
         [CSV],'Core: motivate complete round accounting before declaring a winner.',
         [('tie',{'additional_dflash_round_ms':cross,'additional_ms_per_output':cross/d['tokens_per_step'],'dflash_tok_s':d['tok_s'],'eagle_tok_s':e['tok_s']})])

def ingest():
    path='research/fig2_sphinx_calibrated_20261103/bandwidth.csv';data=read(path)
    fig,axs=plt.subplots(1,2,figsize=(14,7));numbers=[]
    for p,bw,c,label in [('bf16',64,GRAY,'BF16 / 64 GB/s'),('nf4',64,BLUE,'NF4 / 64 GB/s'),('nf4',32,GREEN,'NF4 / 32 GB/s')]:
        rs=sorted([r for r in data if r['precision']==p and float(r['bandwidth'])==bw],key=lambda r:int(r['N']))
        rs=[r for r in rs if int(r['N'])<=64]
        axs[0].plot([int(r['N']) for r in rs],[float(r['target_ms']) for r in rs],'.-',color=c,label=label)
        for r in rs:numbers.append((label+f" N={r['N']}",{'target_ms':float(r['target_ms'])}))
    axs[0].set_xlabel('Target rows N');axs[0].set_ylabel('Modeled target pass (ms)');axs[0].set_title('The largest NF4 change occurs at dispatch');axs[0].legend(fontsize=10);axs[0].grid()
    axs[0].annotate('77.6 → 132.1 ms\nMVU → matrix array',xy=(2,132.12),xytext=(15,100),arrowprops={'arrowstyle':'->','color':BLUE},fontsize=12,color=BLUE)
    sizes={'bf16':2,'int8':1,'nf4':.5,'nvfp4':.5,'w4a16':.5}
    for p,bw in sorted({(r['precision'],float(r['bandwidth'])) for r in data}):
        rs={int(r['N']):float(r['target_ms']) for r in data if r['precision']==p and float(r['bandwidth'])==bw}
        if 1 not in rs or 2 not in rs:continue
        x=bw/sizes[p];y=rs[2]/rs[1];c=BLUE if p=='nf4' else GRAY
        axs[1].scatter(x,y,color=c,s=55)
        if p in ['nf4','bf16'] and bw==64:axs[1].annotate(f'{p.upper()} / 64', (x,y),xytext=(5,8),textcoords='offset points',fontsize=10)
        numbers.append((f'{p}/{bw}',{'nominal_weights_per_cycle':x,'N2_N1_ratio':y}))
    axs[1].axvline(64,color=ORANGE,ls='--');axs[1].axhline(1,color=GRAY,ls=':');axs[1].set_xscale('log',base=2)
    axs[1].set_xticks([16,32,64,128,256,512],[16,32,64,128,256,512]);axs[1].set_xlabel('Nominal DRAM weights/cycle (1 GHz)');axs[1].set_ylabel('Target N=2 time / N=1 time');axs[1].set_title('Rate mismatch organizes the saved cost points');axs[1].grid();axs[1].set_ylim(.85,2.15)
    save(fig,'09_ingest_mechanism','Compression can move the bottleneck from DRAM to array weight delivery',
         'Voyager db08440; full-model layer extrapolation, not silicon timing. Nominal weight rates omit scale/metadata bytes. The array model loads 64 weights/cycle; MVU sustained feed is unresolved. The threshold organizes these points but is not an exact universal law; packing, dequantization and scheduling change magnitudes.',
         [path],'Core: state the hardware mechanism conditionally and quantitatively.',numbers)

def main():
    for fn in [current,factors,absolute,tree,negatives,quality,mvu,overhead,ingest]:fn()
    with (HERE/'presentation_figure_numbers.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['figure','row','metric','value']);w.writeheader();w.writerows(NUMBERS)
    (HERE/'presentation_figure_manifest.json').write_text(json.dumps({'figures':MANIFEST,'source_sha256':SOURCES},indent=2)+'\n')
    print(f'Wrote {len(MANIFEST)} PNG/SVG pairs; {len(NUMBERS)} auditable values.')

if __name__=='__main__':main()
