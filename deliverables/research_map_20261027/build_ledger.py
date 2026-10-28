"""Render a curated ledger and verify local evidence paths. No experiments run."""
from pathlib import Path
import json

ROOT = Path('/Users/rli7/Desktop/specDecoding')
OUT = Path(__file__).resolve().parent
rows = json.loads((OUT/'experiment_ledger.json').read_text())
groups = json.loads((OUT/'folder_inventory.json').read_text())
coverage = {g: [] for g in groups}
unmatched = []
missing = []
md = ['# Experiment ledger', '',
      'Snapshot: October 27, 2026. The 49 entries are campaign families or derived analyses, '
      'not 49 independent trials. All numbers below are transcribed from the linked saved '
      'reports/summaries; this audit did not rerun experiments. Approximate values retain '
      'the source report’s rounding. The file census provides finer-grained discoverability.',
      '', '“Projection” means acceptance joined with a compiler schedule, not measured chip '
      'or GPU serving throughput. “Counterfactual” and “bound” denote work not implemented '
      'as a complete decoder. A failed correctness check is retained as a result.', '',
      'See [current configurations](current_testbench.md), [source excerpts](code_and_shapes.md), '
      'and [folder coverage](ledger_coverage.md).', '',
      '| ID | Campaign | Evidence |', '| --- | --- | --- |']
for r in rows:
    md.append(f"| [{r['id']}](#{r['id'].lower()}) | {r['title']} | {r['evidence_type']} |")
for r in rows:
    md += ['', f'<a id="{r["id"].lower()}"></a>', f'## {r["id"]}. {r["title"]}',
           '', f"**When / evidence:** {r['date']} · {r['evidence_type']}.",
           '', '**Setup:** '+r['setup'], '', '**Result:** '+r['result'],
           '', '**Interpretation and limits:** '+r['limitations'], '',
           '**Saved report(s):**', '']
    for rel in r['reports']:
        p=ROOT/rel
        if not p.exists(): missing.append(str(p))
        md.append(f'- [{rel}]({p})')
    paths=set()
    for pat in r['artifact_patterns']:
        found=list(ROOT.glob(pat))
        if not found: unmatched.append({'id':r['id'],'pattern':pat})
        paths.update(found)
    md += ['', '**Data / schedules / traces:**', '']
    for p in sorted(paths):
        md.append(f'- [{p.relative_to(ROOT)}]({p})')
        for g in groups:
            gp=ROOT/g
            # Each top-level inventory group may contain many nested runs.
            if p==gp or gp in p.parents or p in gp.parents:
                if r['id'] not in coverage[g]: coverage[g].append(r['id'])
    if r.get('remote_artifacts'):
        md += ['', '**Reported remote artifacts (not fetched or independently inventoried):**', '']
        md += ['- '+x for x in r['remote_artifacts']]
    md += ['', f"**Under the hood:** [code and shapes: {r['code_section']}](code_and_shapes.md#{r['code_section']})."]
(OUT/'experiment_ledger.md').write_text('\n'.join(md)+'\n')
cov=['# Result-folder coverage','','Every folder in the local inventory maps to at least one ledger entry. '
     'Broad raw-suite mappings preserve partial/unsummarized evidence; they do not certify success.',
     '', '| Indexed folder | Ledger entries |', '| --- | --- |']
for g,ids in sorted(coverage.items()):
    cov.append(f"| [{g}]({ROOT/g}) | "+', '.join(f'[{x}](experiment_ledger.md#{x.lower()})' for x in ids)+' |')
(OUT/'ledger_coverage.md').write_text('\n'.join(cov)+'\n')
checks={'campaigns':len(rows),'missing_reports':missing,'unmatched_patterns':unmatched,
        'unmapped_groups':[g for g,ids in coverage.items() if not ids],
        'covered_groups':sum(bool(v) for v in coverage.values()),'total_groups':len(groups)}
(OUT/'ledger_validation.json').write_text(json.dumps(checks,indent=2)+'\n')
print(json.dumps(checks,indent=2))

