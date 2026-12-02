"""Two cost-summary figures: Voyager projections and measured vLLM GPU decode.

Cost means milliseconds per committed output token, not dollars or energy.
Normalize ALL rows to plain BF16 on the same platform (Voyager at 64 GB/s).
Run: /opt/anaconda3/bin/python research/outline_20261116/make_cost_summary.py
"""
from pathlib import Path
import csv
import hashlib
import json
import os
import shutil

os.environ.setdefault('MPLCONFIGDIR','/tmp/specdecoding-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FuncFormatter
from matplotlib.patches import Patch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=HERE/'cost_summary'
OUT.mkdir(exist_ok=True)
VOYAGER=ROOT/'research/sphinx_vllm_methods_20261113/sphinx_numbers.csv'
SD=ROOT/'research/method_comparison_20261112/numbers.csv'
GPU=ROOT/'run_logs/vllm/sweep_20261113-101823/summary.csv'
GPU_COPY=OUT/'gpu_source_summary.csv'
COLORS={'BF16':'#6b7b91','FP8':'#9262b0','INT8':'#20816e','NF4/INT6':'#2563a6','NVFP4':'#2563a6'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'text.color':'#182c43',
    'axes.labelcolor':'#182c43','axes.spines.top':False,'axes.spines.right':False,
    'axes.spines.left':False,'axes.edgecolor':'#c8d2df','axes.axisbelow':True,
    'grid.color':'#e3e8ee','figure.facecolor':'white','savefig.facecolor':'white',
    'svg.fonttype':'none'})

def read(p):
    with p.open() as f:return list(csv.DictReader(f))

def record(platform,precision,method,ms,baseline,note='',source=''):
    return {'platform':platform,'precision':precision,'method':method,
            'ms_per_output_token':ms,'plain_bf16_ms_per_token':baseline,
            'relative_cost_vs_plain_bf16':ms/baseline,'decode_tokens_per_second':1000/ms,
            'note':note,'source':source}

def draw(rows,platform,methods,precisions,subtitle,notes,filename):
    baseline=rows[0]['plain_bf16_ms_per_token']
    fig,ax=plt.subplots(figsize=(14,9.2))
    fig.suptitle(f'{platform}: decode cost relative to plain BF16',x=.035,y=.975,
                 ha='left',fontsize=22,weight='bold')
    fig.text(.035,.925,subtitle,fontsize=12,color='#53657a')
    fig.text(.035,.888,f'1.00× = plain BF16 = {baseline:.2f} ms/output token   •   Lower is better',
             fontsize=13,weight='bold')
    step=.23 if len(precisions)==3 else .18
    group=1.12
    for i,(method,label) in enumerate(methods):
        for j,precision in enumerate(precisions):
            y=i*group+(j-(len(precisions)-1)/2)*step
            found=[r for r in rows if r['method']==method and r['precision']==precision]
            if not found:
                ax.text(.018,y,'not available',va='center',fontsize=10,color=COLORS[precision])
                continue
            assert len(found)==1
            r=found[0];v=r['relative_cost_vs_plain_bf16'];ms=r['ms_per_output_token']
            bar=ax.barh(y,v,height=step*.84,color=COLORS[precision],zorder=3)
            if 'typical' in method.lower():bar[0].set_hatch('///');bar[0].set_edgecolor('white')
            ax.text(v+.018,y,f'{v:.2f}×  |  {ms:.1f} ms',va='center',fontsize=11,color='#182c43')
    ax.set_yticks([i*group for i in range(len(methods))],[l for _,l in methods],fontsize=12)
    ax.tick_params(axis='y',length=0,pad=12)
    ax.set_ylim(-.6,(len(methods)-1)*group+.6);ax.invert_yaxis()
    ax.set_xlim(0,1.55);ax.xaxis.set_major_locator(MultipleLocator(.25))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,pos:f'{v:.2f}×'))
    ax.set_xlabel('Time per output token / plain BF16 time per output token',labelpad=12)
    ax.grid(axis='x');ax.axvline(1,color='#53657a',ls='--',lw=1.1,zorder=2)
    ax.legend(handles=[Patch(facecolor=COLORS[p],label=p) for p in precisions],
              loc='lower left',bbox_to_anchor=(0,1.015),ncol=len(precisions),
              frameon=False,title='Target precision',fontsize=11,title_fontsize=10)
    fig.text(.035,.023,notes,fontsize=9.2,color='#53657a',va='bottom',linespacing=1.5)
    fig.subplots_adjust(left=.215,right=.975,top=.775,bottom=.19)
    for ext in ['png','svg']:fig.savefig(OUT/f'{filename}.{ext}',dpi=200)
    plt.close(fig)

def main():
    v=read(VOYAGER);sd=read(SD)
    basis={'BF16':'BF16, 64 GB/s','INT8':'INT8, 64 GB/s','NF4/INT6':'NF4, 64 GB/s'}
    baseline=float(next(r for r in v if r['basis']==basis['BF16'])['plain_ms'])
    vr=[]
    methods=[('Plain decoding','Plain decoding'),('Standard SD','Standard SD †'),
             ('DFlash chain','DFlash chain'),('EAGLE-3 greedy','EAGLE-3 tree'),
             ('DFlash + DDTree','DFlash + DDTree'),('EAGLE-3 typical (lossy)','EAGLE-3 typical ‡\n(lossy)')]
    for precision,b in basis.items():
        rs=[r for r in v if r['basis']==b and r['chosen']=='True']
        vr.append(record('Voyager',precision,'Plain decoding',float(rs[0]['plain_ms']),baseline,source=str(VOYAGER.relative_to(ROOT))))
        for r in rs:
            ms=float(r['step_ms'])/float(r['tokens_per_step'])
            note=r['config']+'; oracle acceptance; modeled cost'
            if precision=='INT8':note+='; acceptance borrowed from BF16'
            if 'typical' in r['method']:note+='; different template; NF4 yield estimated if applicable'
            vr.append(record('Voyager',precision,r['method'],ms,baseline,note,str(VOYAGER.relative_to(ROOT))))
        if precision!='INT8':
            p='bf16' if precision=='BF16' else 'nf4'
            r=next(r for r in sd if r['method']=='Standard SD' and r['precision']==p)
            vr.append(record('Voyager',precision,'Standard SD',float(r['round_ms'])/float(r['tokens_per_round']),baseline,
                'k=7; five-question separate cohort; BF16 acceptance reused for NF4 costs',str(SD.relative_to(ROOT))))
    draw(vr,'Voyager',methods,list(basis),
         'Sphinx cost model • 64 GB/s • Llama-3.1-8B-Instruct • Saved best tested shapes',
         'Voyager db08440 estimates, not silicon timing; draft/verify/carry included. Controller, tree building and KV gather excluded.\n'
         'Core methods: 16 prompts, ≤160 tokens, shapes selected in-sample; NF4 fake-quant oracle acceptance. INT8 borrows BF16 acceptance.\n'
         '† Standard SD: separate five-question cohort, k=7; NF4 reuses BF16 yield; INT8 unavailable. ‡ Typical: lossy, different template; NF4 yield estimated.\n'
         'Labels: normalized latency | absolute ms/output token. These operating points are not a matched quality or exactness frontier.',
         'voyager_cost_relative_bf16')
    if GPU.exists():shutil.copyfile(GPU,GPU_COPY)
    g=read(GPU_COPY)
    baseline=1000/float(next(r for r in g if r['precision']=='bf16' and r['algo']=='baseline')['decode_tok_s'])
    pmap={'bf16':'BF16','fp8':'FP8','int8':'INT8','nvfp4':'NVFP4'}
    mmap={'baseline':'Plain decoding','sd':'Standard SD','eagle3':'EAGLE-3','dflash':'DFlash'}
    gr=[record('GPU',pmap[r['precision']],mmap[r['algo']],1000/float(r['decode_tok_s']),baseline,
               'Measured decode throughput; drafters BF16; INT8 backend confound' if r['precision']=='int8' else 'Measured decode throughput; drafters BF16',
               str(GPU_COPY.relative_to(ROOT))) for r in g]
    draw(gr,'GPU',[(k,k) for k in ['Plain decoding','Standard SD','EAGLE-3','DFlash']],list(pmap.values()),
         'Measured vLLM • NVIDIA RTX PRO 6000 • Llama-3.1-8B-Instruct • Batch 1 • All speculative methods use chains',
         'vLLM 0.33.0; five MT-Bench questions × 256 tokens; greedy. Standard SD k=5, EAGLE-3 k=5, DFlash k=9; all drafters BF16.\n'
         'FP8 / INT8 / NVFP4 targets use RedHatAI checkpoints. INT8 uses Triton linear kernels, which also affect drafter timing (confounded).\n'
         'Latency = 1000 / measured decode tokens/s; startup and prefill excluded. Greedy speculative outputs were not all identical to plain outputs.\n'
         'Labels: normalized latency | absolute ms/output token. GPU precision, workload and chain policies differ from the Voyager figure.',
         'gpu_cost_relative_bf16')
    rows=vr+gr
    with (OUT/'cost_summary_numbers.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [VOYAGER,SD,GPU_COPY]}
    (OUT/'provenance.json').write_text(json.dumps({'definition':'(ms/output token) / (same-platform plain BF16 ms/output token)',
        'voyager_bandwidth_gbs':64,'source_sha256':hashes,'rows':len(rows),'no_2x_feed':True},indent=2)+'\n')
    for platform in ['Voyager','GPU']:
        r=next(r for r in rows if r['platform']==platform and r['method']=='Plain decoding' and r['precision']=='BF16')
        assert r['relative_cost_vs_plain_bf16']==1
    print(f'Created two PNG/SVG figures and {len(rows)} auditable cost rows.')

if __name__=='__main__':main()
