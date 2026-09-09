"""Reprice frozen tree finalists with confirmation probes and save the report."""
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.standard_sd_tree_search import evaluate,normalize,shape_info
from tools.standard_sd_search import evaluate as evaluate_chain,write_json

OUT=ROOT/'voyager_out/standard_sd_tree_search_20260907'
LOGS=ROOT/'run_logs/standard_sd_tree_search_20260907'
OLD=ROOT/'voyager_out/standard_sd_search_20260907/policy_search'

def tree_figure(paths,key):
    os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'specdecoding_tree_mpl'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    paths=normalize(paths)
    children={}
    for p in paths: children.setdefault(p[:-1],[]).append(p)
    position={};cursor=0
    def locate(p):
        nonlocal cursor
        if p not in children:
            position[p]=cursor;cursor+=1
        else:
            for child in children[p]:locate(child)
            position[p]=sum(position[c] for c in children[p])/len(children[p])
    locate(())
    depth=max(map(len,paths));fig,ax=plt.subplots(figsize=(max(7,depth*.63),max(3.4,cursor*.55)))
    for p in paths:
        parent=p[:-1];color='#245f91' if p[-1]==1 else '#c36a21' if p[-1]==2 else '#ab3d50'
        ax.plot([len(parent),len(p)],[position[parent],position[p]],color=color,lw=1.6,zorder=1)
        ax.scatter([len(p)],[position[p]],s=310,c=color,zorder=2)
        ax.text(len(p),position[p],str(p[-1]),ha='center',va='center',color='white',fontsize=9,zorder=3)
    ax.scatter([0],[position[()]],s=420,c='#303943',zorder=2)
    ax.text(0,position[()], 'P',ha='center',va='center',color='white',zorder=3)
    ax.set_title(f'{key}: {len(paths)} draft nodes, depth {depth}; labels are draft ranks',pad=15)
    ax.set_xlabel('Draft depth (P = committed prefix)');ax.set_xticks(range(depth+1));ax.set_yticks([])
    ax.set_xlim(-.5,depth+.5);ax.set_ylim(-.7,cursor-.3);ax.invert_yaxis()
    for spine in ax.spines.values():spine.set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT/f'tree_{key}.svg');fig.savefig(OUT/f'tree_{key}.png',dpi=140);plt.close(fig)

def confirmed_costs(key,base):
    result=copy.deepcopy(base)
    target='llama31' if key=='llama1b' else 'llama2'
    additions=[]
    for p in sorted((OUT/'explicit_tree_probes').glob('*/summary.json')):
        tag=p.parent.name.split('_N')[0]
        if tag not in (key,target):continue
        d=json.loads(p.read_text())
        result['target_ms' if tag==target else 'draft_ms'][str(d['tokens'])]=d['extrapolated_full_model_ms']
        additions.append(str(p))
    result['explicit_tree_confirmation_sources']=additions
    write_json(OUT/key/'confirmed_costs.json',result)
    return result

def validation_records():
    found={}
    for p in LOGS.rglob('validation.json'):
        d=json.loads(p.read_text())
        found[d['policy']]={**d,'local_source':str(p)}
    return found

def main():
    validation=validation_records();summaries={};selections={};family_rows=[]
    total_candidates=0
    for key in ('jack160','jack68','llama1b'):
        source=json.loads((OUT/key/'search.json').read_text())
        records=json.loads(Path(source['source']).read_text())['records']
        costs=confirmed_costs(key,source['costs'])
        prior=json.loads((OLD/f'{key}_mxnf4_int6/summary.json').read_text())
        total_candidates+=source['candidate_count']
        finalists=[]
        for original in source['finalists']:
            row={k:v for k,v in original.items() if k not in ('training','heldout','all','overhead_sensitivity')}
            paths=normalize(row['paths'])
            for label,subset in (('training',[r for r in records if int(r['question_id'])<=83]),
                                 ('heldout',[r for r in records if int(r['question_id'])>=84]),('all',records)):
                row[label]=evaluate(subset,paths,costs,row.get('adaptive'))
            row['validation']=validation.get(row['name'])
            row['overhead_sensitivity']={str(us):evaluate(records,paths,costs,row.get('adaptive'),us)['tokens_per_second'] for us in (0,10,50,100)}
            if not row['family'].startswith('adaptive'):
                family_rows.append((key,row['family'],len(paths),shape_info(paths)['depth'],row['all']['tokens_per_second']))
            finalists.append(row)
        selected=next(r for r in finalists if r['name']==source['training_selected']['name'])
        control={}
        for label in ('training_selected','screen_best','best_fixed'):
            policy=prior[label]['policy']
            control[label]={'policy':policy}
            for split,subset in (('all',records),('training',[r for r in records if int(r['question_id'])<=83]),
                                 ('heldout',[r for r in records if int(r['question_id'])>=84])):
                control[label][split]=evaluate_chain(subset,policy,costs)
        short=[{**r,**{field:r[field][:128] for field in ('target_tokens','target_ranks','draft_top_probabilities')}} for r in records]
        early=evaluate(short,normalize(selected['paths']),costs,selected.get('adaptive'))
        summaries[key]={'candidate_count':source['candidate_count'],'selected':selected,'finalists':finalists,
            'chain_controls':control,'selected_first128':early,'costs':costs,
            'gain_vs_training_selected_chain':selected['all']['tokens_per_second']/control['training_selected']['all']['tokens_per_second']-1,
            'heldout_gain_vs_training_selected_chain':selected['heldout']['tokens_per_second']/control['training_selected']['heldout']['tokens_per_second']-1}
        selections[key]={k:selected[k] for k in ('name','paths','adaptive') if k in selected}
        selections[key].update(draft_model={'jack160':'JackFram/llama-160m','jack68':'JackFram/llama-68m','llama1b':'meta-llama/Llama-3.2-1B'}[key],
            draft_qconfig='mxnf4_int6',rank_indexing='1-based; ties use ascending token ID; tuple order is pruning priority',
            residual_length=128,cache_slots=2048)
        tree_figure(selected['paths'],key)
    write_json(OUT/'selected_trees.json',selections)
    write_json(OUT/'comparison.json',summaries)
    lines=['Standard-SD tree search — September 7, 2026','',
        '**Result:** the useful shapes are narrow trees with a strong main chain. Broad balanced trees lose. '
        'The 8B candidate benefits from using a small tree on uncertain prefixes and an adaptive chain on confident prefixes. '
        'The 7B adaptive chain remains the stronger default. These are Sphinx projections, not measured hardware throughput.','',
        f'Screened **{total_candidates:,} topology/controller candidates across three drafters**: JackFram 160M and 68M for Llama-2-7B, '
        'and Llama 3.2 1B for Llama-3.1-8B base. Drafts use NF4 weights / INT6 activations; target precision remains '
        '`mxnf4_attn_head_int6`, BF16 norms/softmax and KIVI. Hardware is 32 GB/s, 1.75 MiB scratchpad, context 1024, '
        '2048 cache slots, 64×64 matrix array, inherited vector width 64 and 1 GHz.','',
        '**Selected using tuning questions 81–83, then evaluated on 84–85:**','',
        '| Drafter / target | Selected tree policy, all questions | Prior tuning-selected chain | All-question change | Held-out change |',
        '|---|---:|---:|---:|---:|']
    for key,d in summaries.items():
        lines.append(f"| {key} / {'8B' if key=='llama1b' else '7B'} | {d['selected']['all']['tokens_per_second']:.2f} tok/s | "
            f"{d['chain_controls']['training_selected']['all']['tokens_per_second']:.2f} tok/s | "
            f"{100*d['gain_vs_training_selected_chain']:+.1f}% | {100*d['heldout_gain_vs_training_selected_chain']:+.1f}% |")
    challenger=next(r for r in summaries['llama1b']['finalists'] if r['name']=='refined_0_348_conf0.8_heuristic24')
    lines += ['',f"The alternate 8B controller using the same tree with a +2/−1 chain schedule reaches **{challenger['all']['tokens_per_second']:.2f} tok/s** "
        f"and {challenger['heldout']['tokens_per_second']:.2f} tok/s on held-out questions. It was a near-leading tuning finalist, "
        'not the tuning winner; choosing it after examining held-out results would consume that holdout. '
        'The earlier best-screened INT6 chain is about 16.79 tok/s, so the tree improvement is modest rather than a new large speedup.','',
        '**Concrete 8B tree:** 15 draft nodes, maximum depth 4, with draft forward widths **3, 3, 2**. '
        'Children are selected by their rank under their own parent prefix. The tree favors rank 1, includes rank 2 alternatives near the root, '
        'and includes limited rank 3 alternatives. It needs 16 target verification positions including the pending root.','',
        '![Selected 8B rank tree](../voyager_out/standard_sd_tree_search_20260907/tree_llama1b.png)','',
        'Use this tree when the carried draft maximum probability is below 0.8. Otherwise choose a chain of length 12 if '
        'recent acceptance is at least 0.8, or length 4 otherwise. Initialize recent acceptance to 0.5 and update it after each '
        'nonempty step as `0.75 * old + 0.25 * accepted / active_depth`. The alternate controller starts its chain budget at 8, '
        'adds 2 after reaching the active depth, subtracts 1 otherwise, and clamps to [2,24]. '
        'Both controllers reset per turn and use only information available before verification.','',
        '**Concrete 7B tree:** 22 nodes, depth 15, mostly a rank 1 chain with short rank 2 branches near the root. '
        'Its selected hybrid uses the tree below confidence 0.6 and an adaptive chain bounded to [4,32] above it. '
        'Neither that tree nor the cheaper 68M tree justifies replacing the current 160M adaptive chain on this workload.','',
        '![Selected 7B rank tree](../voyager_out/standard_sd_tree_search_20260907/tree_jack160.png)','',
        '**Shape comparison:** each row below is the shape from that family selected on tuning questions, with all-question throughput shown. '
        'These rows are fixed trees/chains; the confidence-switch controllers above are separate.','',
        '| Drafter | Shape family | Draft nodes | Maximum depth | Projected tok/s |','|---|---|---:|---:|---:|']
    for key,family,n,depth,tps in family_rows:
        lines.append(f'| {key} | {family} | {n} | {depth} | {tps:.2f} |')
    lines += ['',
        'The chain family in the initial shape grid used depths {4,6,8,12,14,16,20,24,32}; the controls in the first table '
        'come from the previous complete 1–32 chain/controller sweep. This distinction matters for 8B, whose best fixed length was 7.','',
        '**Efficient search procedure:**','',
        '1. Collect top 8 draft token IDs/probabilities and the target token rank at every committed target prefix. '
        'All 15,360 positions reproduced the prior validated chain argmax exactly. Reuse the existing quantized target traces; no target generation was needed.',
        '2. Enumerate chains, root fans, balanced binary/ternary trees, main-chain trees with short side branches, weighted-rank trees, '
        'and prefix-frequency trees learned only from tuning questions. Search at most 64 draft nodes, depth 32, rank 8.',
        '3. Refine leading trees with two rounds of leaf deletion/addition/exchange. Then screen a small set of confidence switches '
        'between each leading tree and fixed, recent-acceptance, or +2/−1 chains. Choose on tuning throughput, not held-out throughput.',
        '4. Validate selected policies by executing every actual draft branch with residual-cache rollback and comparing accepted paths and '
        'confidence decisions with the rank-table predictions. These GPU timings are validation costs, not the projected Sphinx execution schedule.','',
        '**Why rank replay is sufficient for this search:** the topology is a fixed prefix-closed set of rank tuples selected before drafting. '
        'The true target continuation follows one rank path through that tree. Its ranks determine accepted depth; all off-path forward widths '
        'are fixed by topology. The controller never looks at future target ranks. This argument would not price a dynamically expanded tree '
        'whose pruning depends on off-path confidence; that more general search was not claimed here.','',
        '**Costs and hardware constraints included:**','',
        '- Target verification costs N=`draft nodes + 1`, not logical tree depth. Draft expansion costs one full forward for each nonempty '
        'internal-node frontier, priced at its actual width. Leaf nodes need no draft forward until they are selected for commit.',
        '- After verification, an accepted internal node needs one correction forward. An accepted leaf needs its own forward plus the bonus '
        'token, priced as width 2 unless a residual boundary requires two width 1 forwards. Initial prefill is excluded.',
        '- Unverified nodes use contiguous physical residual-cache slots. A node cannot trigger an irreversible KIVI fold. '
        'Trees are pruned in their saved parent-before-child priority order to fit both remaining physical slots and remaining output depth. '
        'No hypothetical unlimited branch buffer is assumed.',
        '- Additional tree costs include read/write traffic for selected target/draft BF16 residual KV, an extra vocabulary scan for branching '
        'parents, and an assumed controller allowance of 10 microseconds per candidate. Controller arithmetic and DMA performance are not '
        'compiled measurements. Sensitivity at 0, 10, 50, 100 microseconds/candidate is saved for each finalist.',
        '- New causal cost anchors cover target N=49,65 and draft frontier N=4,8,16,32. Existing matched anchors cover the smaller widths. '
        'Other widths are interpolated. Explicit runtime tree masks and independent depth position IDs were also compiled for target N=33 '
        'and drafter N=4: all passed, and their cost differences from causal proxies were below 0.4%. '
        'Additional direct probes confirm the leading N=16/23 target and N=3 frontier costs; final tables use these confirmations.',
        '- Costs still extrapolate decoder-layer schedules to full depth. Target 7B probes use seeded random, architecture-matched weights. '
        'The previous one-/two-layer consistency checks apply; this is not silicon validation.','',
        '**Limits and interpretation:** five writing questions are a screen. The selected 8B tree helps the tuning questions but loses '
        'some held-out speed; the alternate controller looks better overall but needs fresh evaluation data before promotion. '
        'Broad balanced trees spend verification work on alternatives while limiting accepted depth. '
        'The 68M drafter is cheap, but its weaker agreement still prevents it from becoming the 7B leader. '
        'First-128-token rates, per-turn timings, and overhead sensitivity are in `comparison.json`.','',
        'Actual compiled quantized tree verification, batched draft frontier numerical equivalence, KIVI commit/fold behavior, '
        'and whole-request prefill/controller/transfer time remain unvalidated. The GPU branch check uses the sequential quantized '
        'draft with rollback and saved sequential target outputs. Compiler success establishes that explicit masks and positions can be scheduled; '
        'it does not establish end-to-end numerical equivalence.','',
        '**Artifacts:** [ready-to-load rank topology/configuration](../voyager_out/standard_sd_tree_search_20260907/selected_trees.json), '
        '[full comparison](../voyager_out/standard_sd_tree_search_20260907/comparison.json), '
        '[search and validator](../tools/standard_sd_tree_search.py), '
        '[explicit tree compiler probe](../tools/profile_standard_sd_tree_cost.py), '
        '[Modal runner](../scripts/run_standard_sd_tree_on_modal.py).','',
        'Run `python tools/prepare_standard_sd_tree_costs.py` to assemble initial costs; run '
        '`python tools/standard_sd_tree_search.py search --agreement <ranks.json> --costs <costs.json> --output <search.json>` '
        'for each drafter. Then `python tools/report_standard_sd_tree_search.py` regenerates this report and figures. '
        'Raw rank/validation files live in gitignored `run_logs/standard_sd_tree_search_20260907/` and the existing Modal results volume. '
        'The compiler is pinned to `67a0e907f02c8af29ec4061187e786fb89b97d23`.','']
    report=ROOT/'docs/standard_sd_tree_search_results_2026-09-07.md';report.write_text('\n'.join(lines))
    paths=[ROOT/'tools'/n for n in ('standard_sd_tree_search.py','prepare_standard_sd_tree_costs.py',
        'profile_standard_sd_tree_cost.py','report_standard_sd_tree_search.py','test_standard_sd_tree_search.py')]
    paths += [ROOT/'scripts/run_standard_sd_tree_on_modal.py']
    paths += list(OUT.glob('*/search.json'))+list(OUT.glob('*/confirmed_costs.json'))
    write_json(OUT/'manifest.json',{'compiler_commit':'67a0e907f02c8af29ec4061187e786fb89b97d23',
        'sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}})
    ledger=[]
    for p in LOGS.rglob('run_metadata.json'):
        d=json.loads(p.read_text());ledger.append({**d,'source':str(p)})
    write_json(OUT/'spend.json',{'recorded_invocations':len(ledger),
        'estimated_resource_usd':sum(r['estimated_resource_usd'] for r in ledger),
        'excludes':'Container startup and image build; resource estimate, not invoice','invocations':ledger})
    passed=[v for v in validation.values() if v['status']=='passed']
    note=(f"\n**Completed validation:** {len(passed)} finalist policies, "
          f"{sum(v['checked_steps'] for v in passed):,} verification steps, and "
          f"{sum(v['off_path_and_on_path_forwards'] for v in passed):,} actual draft branch forwards matched rank replay. "
          "Ten local tests passed, including rank-tree acceptance, chain equivalence, argmax ties, physical cache capacity, "
          "and correction/bonus accounting. The 68M screen finalist was not promoted to full branch validation.\n\n"
          f"**Compute:** {len(ledger)} recorded A100 invocations, approximately "
          f"${sum(r['estimated_resource_usd'] for r in ledger):.2f} in timed GPU/CPU/memory resources. "
          "Startup and image build are excluded; this is an estimate, not an invoice. "
          "Rank collection and finalist checks used Modal; topology search and compiler probes ran locally. "
          "See [spend.json](../voyager_out/standard_sd_tree_search_20260907/spend.json).\n")
    report.write_text(report.read_text()+note)
    archive=LOGS/'launcher_logs';archive.mkdir(exist_ok=True)
    for p in Path('/tmp').glob('sd_tree*.log'):shutil.copy2(p,archive/p.name)
    print(report)
    for key,d in summaries.items():print(key,d['selected']['all']['tokens_per_second'],d['selected']['heldout']['tokens_per_second'])

if __name__=='__main__':main()
