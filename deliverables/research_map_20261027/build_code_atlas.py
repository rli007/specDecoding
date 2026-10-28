"""Quote exact current-source excerpts; generate only documentation."""
from pathlib import Path
import json,hashlib

ROOT=Path('/Users/rli7/Desktop/specDecoding')
OUT=Path(__file__).resolve().parent
sections=json.loads((OUT/'atlas_sections.json').read_text())
ledger=json.loads((OUT/'experiment_ledger.json').read_text())
manifest=[]
md=['# Code and tensor-shape atlas','','These are exact excerpts from the source files present on October 27, 2026. '
    'The associated manifest records line ranges, whole-file hashes and excerpt hashes. '
    'They explain the current implementation; historical reproducibility requires each '
    'run’s recorded source snapshot. No code below was executed as an experiment.',
    '', 'Notation: B=request batch; N=physical verification rows including the root; '
    'k=chain guesses (N=k+1); C=live context; S=allocated cache slots; '
    'K=EAGLE frontier width; D=expansions; P=carry rows. See '
    '[the shape table](current_testbench.md#symbols-and-actual-shapes).', '',
    '| Section | Related ledger entries |','| --- | --- |']
for key,title,desc,snips in sections:
    ids=[r['id'] for r in ledger if r['code_section']==key]
    links=', '.join(f'[{i}](experiment_ledger.md#{i.lower()})' for i in ids) or 'Proposed X05–X06; hardware reading'
    md.append(f'| [{title}](#{key}) | {links} |')
for key,title,desc,snips in sections:
    md += ['',f'<a id="{key}"></a>',f'## {title}','',desc]
    for path,start,end,label in snips:
        p=Path(path)
        if not p.is_absolute(): p=ROOT/p
        lines=p.read_text().splitlines()
        if not (1<=start<=end<=len(lines)): raise ValueError((p,start,end,len(lines)))
        excerpt='\n'.join(lines[start-1:end])
        lang='cpp' if p.suffix in {'.h','.cc','.cpp'} else 'python'
        md += ['',f'**{label}.** [{p.name}:{start}]({p}:{start})', '',
               '```'+lang,excerpt,'```']
        manifest.append({'section':key,'label':label,'path':str(p),'start':start,'end':end,
            'source_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
            'excerpt_sha256':hashlib.sha256(excerpt.encode()).hexdigest()})
md += ['', '## What the saved artifacts look like', '',
       '| Artifact | Contents / granularity | How to use it |',
       '| --- | --- | --- |',
       '| agreement.json | Per prompt/turn: target tokens, draft argmax/confidence and cache metadata | Replay chain policies; does not recover all branch ranks |',
       '| ranks.json | Per-position target rank and draft top probabilities | Replay rank-path trees with explicit depth/frontier accounting |',
       '| answers*.jsonl / traces*.jsonl / steps.csv | One answer or detailed decode round, depending on file | Check prompt identity, actual output cap, EOS, accepted/committed counts |',
       '| summary.json | Hardware object, qconfig, C/S, probe layers, latency and extrapolation | Establish the hardware/numerical basis before reading a headline rate |',
       '| *.perfetto.json / operations.json / *.xlsx | Scheduled operations, timing, resource/traffic detail | Expand folded records; timestamps may be cycles, not microseconds |',
       '| comparison.json / results.json | Aggregates, selected configurations and per-case results | Reproduce selection; distinguish tuning winner from final test |',
       '| campaign.json / manifest.json / *.log | Invocations, status, identities and errors | Find partial/failed runs and source provenance |',
       '| deliverables/*/data/*.csv | Derived round/node/plot tables | Inspect analysis without rerunning neural inference |',
       '', 'A real saved target summary (selected fields only):', '']
p=ROOT/'research2/specmquant_20260929/experiments/future_features/target_N37.json'
d=json.loads(p.read_text())
keys=['status','model','tokens','qconfig','kivi','context','cache_slots','probe_layers',
      'extrapolated_layers','latency_ms','decoder_layer_ms','rest_ms','extrapolated_full_model_ms','weights']
md += [f'[target_N37.json]({p})','','```json',json.dumps({k:d[k] for k in keys},indent=2),'```',
       '', 'Here 37 is the physical row count; 14.249859 ms is the one-layer-plus-output probe, '
       'and 176.487615 ms is the 32-layer extrapolation. Neither is a measured GPU call. '
       'The full file also records DRAM bytes and the exact hardware object.',
       '', 'The [file inventory](file_inventory.json) resolves every indexed artifact to an absolute path. '
       'For example, the [standard-SD raw folder]('+str(ROOT/'run_logs/standard_sd_search_20260907')+') '
       'contains nested agreement files; the [tree raw folder]('+str(ROOT/'run_logs/standard_sd_tree_search_20260907')+') '
       'contains rank traces. The ledger links each campaign’s report and raw folders.',
       '', 'Use [the hardware reading guide](hardware_reading_guide.md) to follow these graphs down to '
       'controllers, packed memory transactions, array timing and the CPU boundary.']
(OUT/'code_and_shapes.md').write_text('\n'.join(md)+'\n')
(OUT/'snippet_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps({'sections':len(sections),'exact_source_excerpts':len(manifest)}))

