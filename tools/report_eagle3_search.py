"""Rebuild the completed EAGLE-3 report without selecting on held-out data."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.summarize_eagle3_search import summarize
from tools.eagle3_search import write_json

OUT=ROOT/'voyager_out/eagle3_search_20260907'
LOGS=ROOT/'run_logs/eagle3_search_20260907/eagle3_search_20260907'


def main():
    import numpy as np
    frozen=json.loads((OUT/'frozen_selection.json').read_text())
    for path,digest in frozen['cost_sha256'].items():
        p=Path(path)
        if not p.is_absolute():p=ROOT/p
        assert hashlib.sha256(p.read_bytes()).hexdigest()==digest, f'Frozen cost changed: {p}'
    stages={name:summarize(LOGS/name,OUT) for name in
            ('quant_oracle_screen','quant_refine','quant_bound','bf16_oracle_screen',
             'bf16_draft_check','quant_final','quant_tree_validation')}
    for name,data in stages.items():write_json(OUT/(name+'_summary.json'),data)
    selected_name=frozen['selected']['name']
    final={r['config']['name']:r for r in stages['quant_final']['candidates']}
    assert set(final)=={c['name'] for c in frozen['finalists']}
    selected,baseline=final[selected_name],final['N60_D5_K10']
    held_base={t['question_id']:t for t in baseline['heldout']['turns']}
    a=np.array([t['total_ms'] for t in selected['heldout']['turns']])
    b=np.array([held_base[t['question_id']]['total_ms'] for t in selected['heldout']['turns']])
    draws=np.random.default_rng(42).integers(0,len(a),(10000,len(a)))
    low,high=np.quantile(b[draws].sum(1)/a[draws].sum(1)-1,[.025,.975])
    gain=lambda split:selected[split]['tokens_per_second']/baseline[split]['tokens_per_second']-1

    full_checks=[]
    for path in (LOGS/'quant_tree_validation').glob('N*.json'):
        data=json.loads(path.read_text())
        for record in data['records']:
            full_checks.append({'policy':data['config']['name'],'question_id':record['question_id'],
                                'greedy_equal':record['greedy_equal'],'matching_prefix':record['matching_prefix'],
                                'generated_tokens':len(record['tokens'])})
    bound_checks=bound_savings=bound_steps=0
    for path in (LOGS/'quant_bound').glob('*_bound.json'):
        data=json.loads(path.read_text())
        name=data['config']['name'].removesuffix('_bound')
        original=next(LOGS/s/(name+'.json') for s in ('quant_oracle_screen','quant_refine')
                      if (LOGS/s/(name+'.json')).exists())
        old=json.loads(original.read_text())
        for x,y in zip(data['records'],old['records']):
            assert x['question_id']==y['question_id'] and x['tokens']==y['tokens']
            assert [r['appended'] for r in x['steps']]==[r['appended'] for r in y['steps']]
            bound_steps+=len(x['steps'])
            bound_checks+=sum(r['bound_tree_verified'] for r in x['steps'])
            bound_savings+=sum(r['configured_depth']-r['depth'] for r in x['steps'])
    old_ref=json.loads((LOGS/'quant_oracle_screen/baselines.json').read_text())
    new_ref=json.loads((LOGS/'quant_final/baselines.json').read_text())
    assert all(v['tokens']==new_ref[q]['tokens'][:len(v['tokens'])] for q,v in old_ref.items())

    spend=[]
    for path in sorted(LOGS.glob('*/run_metadata.json')):
        data=json.loads(path.read_text());spend.append({'stage':path.parent.name,**data})
    total=sum(row['estimated_resource_usd'] for row in spend)
    write_json(OUT/'spend.json',{'recorded_invocations':len(spend),'estimated_resource_usd':total,
        'excludes':'Container startup, image build, volume storage; resource estimate, not invoice',
        'pricing_source':'https://modal.com/pricing','invocations':spend})
    write_json(OUT/'validation.json',{'full_tree':full_checks,'bound_tensor_comparisons':bound_checks,
        'bound_verified_steps':bound_steps,'bound_saved_rounds':bound_savings,
        'all_bound_accepted_blocks_equal':True,'recollected_training_prefixes_equal':True,
        'local_quantizer_oracle_comparisons':12,'compiled_cuda_quantizer_comparisons_per_run':6})
    write_json(OUT/'comparison.json',{'selected_before_holdout':selected_name,'stages':stages,
        'all_gain':gain('all'),'heldout_gain':gain('heldout'),
        'heldout_paired_bootstrap_95_percent':[float(low),float(high)]})
    write_json(OUT/'selected_config.json',{'target_model':'meta-llama/Llama-3.1-8B-Instruct',
        'eagle_model':'yuhuili/EAGLE3-LLaMA3.1-Instruct-8B',
        'eagle_commit':'cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b',
        'parameters':{'total_token':24,'depth':5,'top_k':6},'early_stop':False,
        'target_precision':'NF4 weights/activations; INT6 attention and head input',
        'draft_precision':'NF4 weights / INT6 activations and attention',
        'cache':'BF16; no KIVI','status':'Projected candidate; full quantized tree output fidelity failed',
        'alternate_parameters':{'total_token':28,'depth':5,'top_k':6}})

    os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'eagle3_search_mpl'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    ordinary=stages['quant_oracle_screen']['candidates']+stages['quant_refine']['candidates']
    points=[r for r in ordinary if 'adaptive' not in r['config']]
    plot=axes[0].scatter([r['config']['nodes'] for r in points],
        [r['training']['tokens_per_second'] for r in points],
        c=[r['config']['depth'] for r in points],cmap='viridis',s=44,alpha=.85)
    axes[0].set(xlabel='Verification positions (including root)',ylabel='Projected tokens/s',
                title='Tuning: tree size alone does not determine speed')
    fig.colorbar(plot,ax=axes[0],label='Expansion rounds')
    names=['N60_D5_K10','N24_D5_K6','N28_D5_K6']
    values=[final[name]['heldout']['tokens_per_second'] for name in names]
    bars=axes[1].bar(['Existing 60/5/10','Selected 24/5/6','Alternate 28/5/6'],values,
                     color=['#8b98a5','#147d92','#82b1bd'])
    axes[1].bar_label(bars,fmt='%.2f',padding=3)
    axes[1].set(ylim=(0,24),ylabel='Projected tokens/s',title='Held-out: a small improvement')
    axes[1].tick_params(axis='x',labelsize=9)
    for ax in axes:ax.spines[['top','right']].set_visible(False)
    fig.savefig(OUT/'search_results.png',dpi=160)
    fig.savefig(OUT/'search_results.svg')
    plt.close(fig)

    lines=[
        'EAGLE-3 optimization — September 7, 2026','',
        f'**Result:** the tuning-selected configuration is **24 verification positions, depth 5, width 6**, '
        f'with a nearly tied 28-position alternative. On the longer evaluation, it projects '
        f'**{selected["all"]["tokens_per_second"]:.2f} tok/s**, versus '
        f'**{baseline["all"]["tokens_per_second"]:.2f} tok/s** for the existing 60/5/10 configuration '
        f'(**{gain("all"):+.1%}**). Held-out improvement is **{gain("heldout"):+.1%}**. '
        'This is a modest candidate improvement, not a demonstrated lossless hardware speedup.','',
        '**Crucial finding:** full quantized tree verification failed exact sequential-greedy agreement in '
        f'**{sum(not x["greedy_equal"] for x in full_checks)}/{len(full_checks)} runs**. A separate numerical '
        'counterexample proves that a fully masked speculative value can change a committed value when INT6 '
        'scales are shared across token positions. The output changed from **0.96875 to 0**. '
        'This establishes a cache-scale isolation problem independently of ordinary BF16 rounding differences; '
        'the contribution of each issue to individual rollout divergences has not been isolated. '
        'See [diagnostic](../voyager_out/eagle3_search_20260907/mask_isolation_diagnostic.json).','',
        '**Scope:** user-approved Llama-3.1-8B-Instruct with its trained EAGLE-3 adapter; '
        '32 GB/s DRAM, 1.75 MiB scratchpad, 64×64 array, inherited vector width 64, 1 GHz, '
        'fixed cost-model context 1024 and 2048 cache slots. Target linears use NF4 weights/activations, '
        'with INT6 attention/head inputs; the drafter uses NF4 weights and INT6 activations/attention. '
        'Norm outputs are BF16. **The runtime and costs here use a BF16 KV cache, not native KIVI.** '
        'Do not directly rank these rates against the base-model standard-SD/KIVI results. '
        'The [official adapter](https://huggingface.co/yuhuili/EAGLE3-LLaMA3.1-Instruct-8B) is trained for this Instruct checkpoint.','',
        '**Longer evaluation, maximum 256 output tokens:**','',
        '| Configuration: positions / rounds / width | All 12 (tok/s) | Tuning (tok/s) | Held-out (tok/s) |',
        '|---|---:|---:|---:|']
    for name in names:
        r=final[name];c=r['config']
        lines.append(f'| {c["nodes"]} / {c["depth"]} / {c["width"]} | '
                     f'{r["all"]["tokens_per_second"]:.2f} | {r["training"]["tokens_per_second"]:.2f} | '
                     f'{r["heldout"]["tokens_per_second"]:.2f} |')
    lines += ['',f'All rows replay the same **{selected["all"]["tokens"]:,} target tokens**. '
        'The original 128-token tuning stage chose 24/5/6; the 28-position candidate leads the longer combined sample slightly, '
        'but does not replace the frozen selection. Six held-out questions are small: a descriptive paired-question '
        f'bootstrap gives a 95% gain interval of **{low:+.1%} to {high:+.1%}**. '
        'The data do not establish a reliable general improvement.','',
        '![Search and held-out comparison](../voyager_out/eagle3_search_20260907/search_results.png)','',
        '**What was screened and learned:**','',
        '- **Verification size, expansion depth and width:** 19 initial quantized configurations, then 22 local/shallow '
        'neighbors and six recent-acceptance controllers. Sizes 24–28 form the strongest ordinary-tree region. '
        'Extremely shallow trees lose too much accepted depth; narrow deep chains pay too many sequential draft forwards.',
        '- **Recent-acceptance switching:** the best switch was close to the fixed-tree leader. It did not justify '
        'a more complicated default on the tuning sample.',
        '- **Drafter precision:** three BF16-drafter checks reused the same quantized target features. At 16/3/4, '
        'BF16 drafting accepted about 3.76 tokens/step versus 3.72 for the quantized drafter, but projected throughput '
        'fell from about 19.55 to 14.26 tok/s. Its small agreement gain did not pay for the extra weight traffic. '
        'A separate 19-configuration BF16 target/draft screen provides context, not the primary ranking.',
        '- **Exact early stopping:** 11 candidates used a conservative frontier-probability bound. A descendant cannot '
        'exceed its parent’s cumulative probability, so expansion may stop below the selection cutoff. A strict gap at '
        'the cutoff avoids unstable top-k ties. This preserved all accepted blocks; '
        f'**{bound_checks} direct comparisons of tokens, paths, masks and positions were exact**. Across '
        f'{bound_steps:,} replay steps it skipped {bound_savings} expansion rounds. It helped deeper trees, '
        'but the added control allowance outweighed the small saving at the selected depth 5. The saved default keeps it off.','',
        '**Efficient procedure:** six first-turn tuning questions (81, 91, 101, 111, 121, 131) span writing, roleplay, '
        'reasoning, math, coding and extraction. Six separate questions (82, 92, 102, 112, 122, 132) were reserved '
        'for the final 256-token evaluation. Sequential target tokens and the three target-layer feature streams were '
        'collected once and reused. Every candidate still ran the actual EAGLE neural draft expansions: its recurrent '
        'features depend on the accepted block, so the standard-SD rank-table shortcut does not apply directly. '
        'The recollected tuning references matched their earlier prefixes exactly. The '
        '[selection and cost hashes](../voyager_out/eagle3_search_20260907/frozen_selection.json) were frozen before held-out evaluation.','',
        '**Costs included:** target verification at every selected position; one accepted-feature carry; every actual '
        'draft frontier, including discarded candidates; target-feature export, KV gathering, embedding and logit scans; '
        'and a 10 µs controller allowance per candidate/verification item, plus N+1 items per bound check. '
        'Sensitivity at 0, 10, 50 and 100 µs is saved. Direct probes cover the leading target widths 20, 24 and 28, '
        'alongside widths 1, 8, 16, 32 and 60; draft carry widths 1, 2, 4, 8, 12 and frontier widths 1, 2, 4, 6, 8, 10 '
        'are compiled. Other widths are interpolated.','',
        'Carry uses a causal mask and FC(3H→H); frontier forwards use runtime sibling masks and independent logical positions. '
        'The draft head’s log-softmax also compiled: at frontier width 6 it adds about 0.025 ms, and the carry-head probe '
        'adds about 0.004 ms. These increments are included, with frontier normalization scaled by row count. '
        'Target costs extrapolate a decoder-layer schedule to 32 layers; draft costs compile the whole one-layer adapter. '
        'The architecture-matched probes use seeded random weights. Initial target/draft prefill and full request latency '
        'are excluded. Controller arithmetic, indexed DMA and complete silicon execution are not measured.','',
        '**What should happen before deployment:** isolate speculative/residual cache values from committed-cache scale '
        'groups, implement verified-path commit and any KIVI fold boundaries, then compare actual tree execution with the '
        'same sequential quantized target. The current floating-cache prototype has no native KIVI capacity pruning. '
        'A fresh acceptance measurement is required after that change. Compiler success for neural shapes does not '
        'establish these cache semantics. Until then, use the saved 24/5/6 configuration as a tuning candidate, not a '
        'validated lossless decoder.','',
        '**Validation and provenance:** five local search/accounting/bound tests passed. Twelve tensor comparisons '
        'matched the pinned Voyager fake quantizer exactly; each checked CUDA run passed six compiled-versus-eager '
        'comparisons. The early-stop patch derives from the '
        '[pinned official EAGLE-3 loop](https://github.com/SafeAILab/EAGLE/blob/cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b/eagle/model/cnets.py). '
        'Voyager is pinned to `67a0e907f02c8af29ec4061187e786fb89b97d23`. Two early precision attempts failed on '
        'PyTorch’s specialization-cache limit; no acceptance results from those attempts enter the ranking.','',
        f'**Compute:** {len(spend)} recorded A100 invocations, approximately **${total:.2f}** in timed GPU/CPU/memory '
        'resources, including the failed precision attempts. Startup, image build and storage are excluded. '
        'This is an estimate using [Modal’s resource rates](https://modal.com/pricing), not an invoice. '
        'All compiler probes and cost ranking ran locally. See [spend.json](../voyager_out/eagle3_search_20260907/spend.json).','',
        '**Artifacts:** [configuration](../voyager_out/eagle3_search_20260907/selected_config.json), '
        '[comparison](../voyager_out/eagle3_search_20260907/comparison.json), '
        '[validation](../voyager_out/eagle3_search_20260907/validation.json), '
        '[runner](../tools/eagle3_search.py), [exact stopping rule](../tools/eagle3_early_stop.py), '
        '[Modal entry point](../scripts/run_eagle3_search_on_modal.py).','',
        'Run `python tools/report_eagle3_search.py` to rebuild this report from saved traces. '
        'To reproduce the frozen evaluation with the already cached public models:', '',
        '```sh',
        'modal run scripts/run_eagle3_search_on_modal.py --stage quant_final --oracle \\',
        '  --precision sphinx_mixed --max-tokens 256 \\',
        '  --question-ids 81,82,91,92,101,102,111,112,121,122,131,132 \\',
        '  --configs-file voyager_out/eagle3_search_20260907/final_configs.json',
        '```','']
    (ROOT/'docs/eagle3_search_results_2026-09-07.md').write_text('\n'.join(lines))
    launcher=LOGS/'launcher_logs';launcher.mkdir(exist_ok=True)
    for path in Path(tempfile.gettempdir()).glob('eagle3_*.log'):shutil.copy2(path,launcher/path.name)
    source_paths=[ROOT/'tools'/name for name in ('eagle3_search.py','eagle3_quantization.py',
        'eagle3_early_stop.py','profile_eagle3_cost.py','profile_eagle3_target_cost.py',
        'run_eagle3_cost_sweep.py','summarize_eagle3_search.py','report_eagle3_search.py','test_eagle3_search.py',
        'check_eagle3_quantized_mask.py')]
    source_paths += [ROOT/'scripts/run_eagle3_search_on_modal.py',OUT/'frozen_selection.json',OUT/'quantization_maps.json']
    write_json(OUT/'manifest.json',{'sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}})
    print('Selected:',selected_name,'all gain:',gain('all'),'held-out gain:',gain('heldout'),'resource USD:',total)


if __name__=='__main__':main()
