"""Aggregate the novelty screens without promoting negative pilots to claims."""
from pathlib import Path
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'voyager_out/research_novelty_20260923'


def bootstrap(values):
    values = np.array(values, dtype=float)
    draws = np.random.default_rng(230923).choice(values, (10000, len(values))).mean(1)
    return [float(x) for x in np.quantile(draws, [.025, .975])]


def sum_field(rows, field):
    return sum(sum(r[field]) for r in rows)


def main():
    scale = json.loads((OUT/'scale_states.json').read_text())['cases']
    independent = sum(c['stats']['independent_codes'] for c in scale)
    incremental = sum(c['stats']['branch_incremental_codes'] for c in scale)
    shared = sum(c['stats']['shared_codes'] for c in scale)
    result = dict(scale=dict(cases=len(scale), nodes=sum(c['nodes'] for c in scale),
        exact_factor_logits=all(c['factor_max_logit_error']==0 for c in scale),
        unsafe_argmax_flips=sum(c['unsafe_argmax_flips'] for c in scale),
        independent_codes=independent, incremental_codes=incremental, shared_codes=shared,
        reduction_vs_incremental=1-shared/incremental, misleading_naive_ratio=independent/shared,
        saved_packed_int6_bytes=(incremental-shared)*.75,
        proposed_routing_bytes=sum(c['stats']['routing_bytes'] for c in scale),
        max_sequential_logit_error=max(c['sequential_max_logit_error'] for c in scale),
        max_permutation_logit_error=max(c['permutation_max_logit_error'] for c in scale),
        sequential_flips=sum(c['sequential_argmax_flips'] for c in scale),
        sequential_comparisons=sum(c['sequential_node_comparisons'] for c in scale),
        permutation_flips=sum(c['permutation_argmax_flips'] for c in scale)))
    branches = {}
    for model in ('jack160','qwama'):
        rows = json.loads((OUT/f'precision_branches_{model}.json').read_text())['rows']
        variants = list(rows[0]['variants'])
        # Ties favor the zero-extra-head baseline.
        variants.sort(key=lambda v: v!='extrapolate_0')
        train = [r for r in rows if r['split']=='train']
        selected = max(variants,key=lambda v:sum(sum(r['variants'][v]['covered']) for r in train))
        branches[model] = dict(selected=selected, splits={})
        for split in ('train','writing_eval','mixed_eval','all_eval'):
            rr = [r for r in rows if (r['split']!='train' if split=='all_eval' else r['split']==split)]
            base = sum_field(rr,'top2_covered')
            branches[model]['splits'][split] = dict(n=sum(len(r['target']) for r in rr), top2=base,
                variants={v:sum(sum(r['variants'][v]['covered']) for r in rr) for v in variants},
                selected_delta=sum(sum(r['variants'][selected]['covered']) for r in rr)-base,
                selected_delta_ci_percentage_points=bootstrap([
                    100*(sum(r['variants'][selected]['covered'])-sum(r['top2_covered']))/len(r['target']) for r in rr]))
    result['branches'] = branches
    for filename, key in [('precision_memory.json','memory'),('commit_refinement.json','late_pulse')]:
        payload = json.loads((OUT/filename).read_text())
        rows = payload['rows']
        pulse = payload['pulse_steps']
        result[key] = dict(pulse=pulse, future_steps=payload['total_steps']-pulse, splits={})
        for split in ('train','writing_eval','mixed_eval','all_eval'):
            rr = [r for r in rows if (r['split']!='train' if split=='all_eval' else r['split']==split)]
            summary = {}
            for policy in rr[0]['policies']:
                gains = [sum(r['policies'][policy]['match'][pulse:])-sum(r['policies']['a4']['match'][pulse:]) for r in rr]
                summary[policy] = dict(matches=sum(sum(r['policies'][policy]['match'][pulse:]) for r in rr),
                    delta=sum(gains), delta_per_question_ci=bootstrap(gains),
                    postpulse_argmax_changes=sum(sum(a!=b for a,b in zip(r['policies'][policy]['prediction'][pulse:],
                                                      r['policies']['a4']['prediction'][pulse:])) for r in rr))
            result[key]['splits'][split] = dict(n=len(rr)*result[key]['future_steps'], policies=summary)
    datasets = []
    for f in ('commit_refinement_sd.json','commit_refinement_sd_v8.json','commit_refinement_sd_k8.json'):
        d = json.loads((OUT/f).read_text())
        datasets += [dict(r, k=d['k']) for r in d['rows']]
    unique = {}
    for r in datasets:
        key = (r['question_id'],r['policy'],r['k'])
        if key in unique:
            assert unique[key] == r, 'conflicting duplicate rollout'
        unique[key] = r
    datasets = list(unique.values())
    assert len(datasets) == 120, 'campaign is incomplete'
    groups = sorted(set((r['policy'],r['k']) for r in datasets))
    # Analytic endpoints, NOT a calibrated performance model. In memory mode all
    # fixed-W4 draft steps have equal weight-read time, with replay weights extra.
    # In bitserial mode A8 costs twice A4 arithmetic; head is already A8.
    linear_params = 137822208
    head_params = 24576000
    base_bit_macs = linear_params + head_params
    def cost(row, regime, ratio):
        if regime == 'weight_bandwidth':
            draft = row['forward_calls'] + row['replayed_weight_elements']/linear_params
        else:
            draft = (row['forward_macs'] + row['forward_calls']*head_params + row['upgraded_macs'] + 2*row['replayed_macs'])/base_bit_macs
        return draft + ratio*len(row['rounds'])
    sd = {}
    for split in ('train','writing_eval','mixed_eval','all_eval'):
        rr = [r for r in datasets if (r['split']!='train' if split=='all_eval' else r['split']==split)]
        sd[split] = {f'{p}_k{k}':dict(tokens=sum(r['tokens'] for r in rr if (r['policy'],r['k'])==(p,k)),
            rounds=sum(len(r['rounds']) for r in rr if (r['policy'],r['k'])==(p,k)),
            calls=sum(r['forward_calls'] for r in rr if (r['policy'],r['k'])==(p,k))) for p,k in groups}
    result['sd_rollouts'] = sd
    result['hardware_sensitivity'] = []
    for regime in ('weight_bandwidth','bitserial_compute'):
        for ratio in (2,5,10,20,50):
            totals = {split:{g:sum(cost(r,regime,ratio) for r in datasets if (r['policy'],r['k'])==g and
                        (r['split']=='train' if split=='train' else r['split']!='train')) for g in groups} for split in ('train','eval')}
            totals['train'][('ar',0)] = 384*ratio
            totals['eval'][('ar',0)] = 896*ratio
            existing = [g for g in groups if not g[0].startswith('late_')] + [('ar',0)]
            novel = [g for g in groups if g[0].startswith('late_')]
            baseline = min(existing, key=totals['train'].get)
            candidate = min(novel, key=totals['train'].get)
            oracle = min(existing,key=totals['eval'].get)
            ids = sorted(set(r['question_id'] for r in datasets if r['split']!='train'))
            def by_question(g):
                if g==('ar',0):
                    return np.full(len(ids),128*ratio)
                return np.array([next(cost(r,regime,ratio) for r in datasets if r['question_id']==qid and
                                (r['policy'],r['k'])==g) for qid in ids])
            idx = np.random.default_rng(230923).integers(0,len(ids),(10000,len(ids)))
            ci = np.quantile(by_question(baseline)[idx].sum(1)/by_question(candidate)[idx].sum(1),[.025,.975]).tolist()
            result['hardware_sensitivity'].append(dict(regime=regime,target_verify_to_base_draft_ratio=ratio,
                train_selected_baseline=list(baseline),train_selected_refinement=list(candidate),
                heldout_refinement_speedup=totals['eval'][baseline]/totals['eval'][candidate],
                heldout_speedup_ci=ci, posthoc_best_existing=list(oracle),
                speedup_vs_posthoc_best_existing=totals['eval'][oracle]/totals['eval'][candidate],
                train_refinement_speedup=totals['train'][baseline]/totals['train'][candidate]))
    result['scope'] = 'Question bootstrap intervals are exploratory; 3 train and 7 previously used evaluation questions; teacher forcing except explicit greedy rollout experiment. Hardware costs idealized, exclude vector/control/stash costs; target cost fixed across k and AR for ideal flat verification amortization. AR included. Posthoc best existing is a diagnostic envelope, not a selected policy. No GPU/native low-bit timings.'
    (OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')

    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42})
    fig, ax = plt.subplots(2,2,figsize=(11,7.5),layout='constrained')
    ax[0,0].bar(['Branch-local reuse','Cross-branch sharing'],[1,shared/incremental],color=['#9aa8b5','#197c80'])
    ax[0,0].set(ylabel='Encoded values / strong baseline',ylim=(0,1.12),title='A. Exact scale sharing: only a small extra saving')
    ax[0,0].text(1,shared/incremental+.025,f'{100*(1-shared/incremental):.2f}% fewer',ha='center')
    labels=['160M','Qwama 0.5B']
    vals=[100*branches[m]['splits']['all_eval']['selected_delta']/branches[m]['splits']['all_eval']['n'] for m in ('jack160','qwama')]
    ax[0,1].bar(labels,vals,color='#ba6251')
    ax[0,1].axhline(0,color='black',lw=.7)
    ax[0,1].set(ylabel='Coverage change vs top-2 (percentage points)',title='B. Train-selected precision branches do not improve')
    memory=json.loads((OUT/'precision_memory.json').read_text())
    rr=[r for r in memory['rows'] if r['split']!='train']
    for policy,label in [('pulse_all8','All layers'),('pulse_kv8','K/V only'),('pulse_layer4','Layer 4 only')]:
        gains=np.array([[int(a)-int(b) for a,b in zip(r['policies'][policy]['match'][8:],r['policies']['a4']['match'][8:])] for r in rr])
        ax[1,0].plot(np.arange(1,57),gains.sum(0).cumsum(),label=label)
    ax[1,0].axhline(0,color='black',lw=.7)
    ax[1,0].set(xlabel='Steps after the A8 pulse ends (all now A4)',ylabel='Cumulative extra matches across 7 questions',title='C. Precision has a persistent cache-mediated effect')
    ax[1,0].legend(fontsize=8)
    for regime,label in [('weight_bandwidth','Weight bandwidth endpoint'),('bitserial_compute','Bit-serial compute endpoint')]:
        rows=[r for r in result['hardware_sensitivity'] if r['regime']==regime]
        ax[1,1].plot([r['target_verify_to_base_draft_ratio'] for r in rows],
                     [r['heldout_refinement_speedup'] for r in rows],marker='o',label=label)
    ax[1,1].axhline(1,color='black',lw=.7,ls='--')
    ax[1,1].set(xscale='log',xlabel='Assumed target verify / baseline draft-step cost',ylabel='Refinement / train-selected baseline throughput',title='D. Charge repair and retune k before claiming a win')
    ax[1,1].legend(fontsize=8)
    fig.suptitle('Novelty screening: real CPU model probes; no measured accelerator speedup',fontsize=12)
    fig.savefig(OUT/'novelty_screen.png',dpi=180)
    fig.savefig(OUT/'novelty_screen.pdf')
    plt.close(fig)
    files=[p for p in OUT.iterdir() if p.suffix in ('.json','.png','.pdf') and p.name!='manifest.json']
    files += [ROOT/p for p in ['docs/sd_quant_hardware_novelty_followup_2026-09-23.md',
        'docs/sd_quant_hardware_novelty_brief_2026-09-23.md',
        'deliverables/sd_quant_hardware_novelty_brief_2026-09-23.pdf',
        'tools/research_scale_state_sharing.py','tools/test_research_scale_state_sharing.py',
        'tools/research_precision_branches.py','tools/research_precision_memory.py',
        'tools/research_commit_refinement_sd.py','tools/report_research_novelty.py',
        'tools/render_research_novelty_brief.py'] if (ROOT/p).exists()]
    (OUT/'manifest.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2)+'\n')
    print(json.dumps({'scale':result['scale'],'hardware_sensitivity':result['hardware_sensitivity']},indent=2))


if __name__=='__main__':
    main()
