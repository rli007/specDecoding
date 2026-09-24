"""Summarize and visualize research probes without upgrading evidence claims."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'voyager_out/research_directions_20260923'


def stats(rows):
    lengths=[]
    for r in rows:
        for i in range(len(r['match'])-7):
            w=r['match'][i:i+8]
            lengths.append(next((j for j,x in enumerate(w) if not x),8))
    return {'agreement':float(np.mean([x for r in rows for x in r['match']])),
            'target_nll':float(np.mean([x for r in rows for x in r['target_nll']])),
            'mean_prefix_length_window8':float(np.mean(lengths))}


def main():
    raw=json.loads((OUT/'layer_probe.json').read_text())
    rows={m:{s:stats([r for r in rr if r['split']==s]) for s in ['train','heldout']} for m,rr in raw['results'].items()}
    repairs=[m for m in rows if m.startswith('repair_')]
    selected=max(repairs,key=lambda m:rows[m]['train']['mean_prefix_length_window8'])
    baseline=[r for r in raw['results']['a4'] if r['split']=='heldout']
    candidate=[r for r in raw['results'][selected] if r['split']=='heldout']
    rng=np.random.default_rng(2309)
    deltas=[]
    for _ in range(5000):
        ids=rng.integers(0,len(baseline),len(baseline))
        a=stats([baseline[i] for i in ids])['mean_prefix_length_window8']
        b=stats([candidate[i] for i in ids])['mean_prefix_length_window8']
        deltas.append(b-a)
    summary={'metrics_by_mode':rows,'training_selected_single_layer':selected,
        'heldout_prefix_gain_percent':100*(rows[selected]['heldout']['mean_prefix_length_window8']/rows['a4']['heldout']['mean_prefix_length_window8']-1),
        'paired_question_bootstrap_95_delta_tokens':np.percentile(deltas,[2.5,97.5]).tolist(),
        'bootstrap_note':'Five-question descriptive interval, not token/window independence; first 64 target tokens only; no policy or kernel timing.'}
    (OUT/'layer_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    experiments=json.loads((OUT/'experiments.json').read_text())
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    axs=axs.ravel()
    modes=['a4',selected,'a8']
    axs[0].bar(['W4A4','W4A4 + layer 4 A8','W4A8'],[rows[m]['heldout']['mean_prefix_length_window8'] for m in modes],color=['#778899','#1d7c83','#b1ccd2'])
    axs[0].set(ylabel='Mean matching prefix in an 8-token window',title='Real-weight CPU diagnostic, five held-out questions\nGain interval includes zero; no latency claim')
    axs[0].tick_params(axis='x',labelrotation=15)
    bb=[x for x in experiments['boundary'] if x['split']=='heldout']
    axs[1].bar([x['model'] for x in bb],[x['gain_percent'] for x in bb],color='#1d7c83')
    axs[1].set(ylabel='Ideal throughput gain (%)',title='Remove target cache-boundary cap\nTrace replay; extra costs excluded')
    for bits,color in [(4,'#1d7c83'),(8,'#b25a36'),(16,'#666688')]:
        rr=[r for r in experiments['roofline']['rows'] if r['effective_weight_bits']==bits and r['compute_tops']==8.192]
        axs[2].plot([r['bandwidth_gbs'] for r in rr],[r['selected_k'] for r in rr],'-o',label=f'{bits}-bit cost',color=color)
    axs[2].set(xscale='log',xlabel='Assumed bandwidth (GB/s)',ylabel='Training-selected k',title='Ideal roofline, fixed acceptance\n8.192 TOPS; excludes attention/control')
    axs[2].legend(frameon=False)
    campaign=json.loads((OUT/'compiler/campaign.json').read_text())
    costs={r['name']:r['summary']['extrapolated_full_model_ms'] for r in campaign if 'summary' in r}
    names=['nf4_baseline_N8','nf4_bandwidth256_N8','nf4_array128_N8','nf4_vector64_N8','nf4_sram512k_N8','nf4_no_double_buffer_N8']
    labels=['Reference','4x bandwidth','2x array side','Half vector width','Quarter SRAM','L2 buffering off']
    axs[3].barh(labels,[costs[n]/costs[names[0]] for n in names],color=['#778899']+['#1d7c83']*4+['#b25a36'])
    axs[3].axvline(1,color='#667788',linestyle=':',linewidth=1)
    axs[3].invert_yaxis()
    axs[3].set(xlabel='Projected verification latency / reference',title='Fresh compiler probes at N=8\nNF4/INT6; one-layer extrapolation, not silicon')
    fig.savefig(OUT/'research_probes.png',dpi=180)
    fig.savefig(OUT/'research_probes.pdf')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
