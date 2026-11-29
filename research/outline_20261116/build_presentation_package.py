"""Build a self-contained reading copy, full figure gallery, and portable ZIP.

Requires Markdown + Pillow (available in /opt/anaconda3/bin/python).
Preserves old figures and labels their interpretation instead of rewriting data.
"""
from pathlib import Path
import base64
import csv
import hashlib
import html
import io
import json
import os
import re
import zipfile
from collections import Counter

import markdown
from PIL import Image, ImageDraw, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
manifest = json.loads((HERE/'presentation_figure_manifest.json').read_text())
new = {str((HERE/r['png']).resolve()):r for r in manifest['figures']}
SCOPE = ['research','deliverables','docs/plots','research2','voyager_out']
EXCLUDE = {'viewer_preview.png','viewer_gate_preview.png','statement_page_1.png','statement_page_2.png'}
CORE = {'figE_bf16_premise.png'}

def rel(p): return os.path.relpath(p,HERE)
def esc(s): return html.escape(str(s),quote=True)
def data_uri(p):
    return 'data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()

def classify(p):
    s=p.as_posix();name=p.name
    if str(p.resolve()) in new:
        v=new[str(p.resolve())]
        return ('Core · new', v['purpose'], v['caption'])
    if '/outline_20261116/' in s:
        descriptions={
            'figA_project_arc.png':('Historical','Mixed models, compiler eras and acceptance conventions; exploration history, not a matched leaderboard.'),
            'figB_ingest_law.png':('Backup · current','Read as a model trend, not a universal law; nominal rates omit metadata and MVU feed is unresolved.'),
            'figC_speedups_do_not_multiply.png':('Backup · current','Matched speedups do multiply. The BF16 speculative multiplier does not transfer unchanged. Baselines differ with bandwidth.'),
            'figD_retention_gpu_vs_sphinx.png':('Caution · unmatched','GPU and Sphinx differ in workload, checkpoints, precision, chain/tree execution and cost measurement; not a causal architecture comparison.'),
            'figE_bf16_premise.png':('Core · existing','BF16 premise: cost flatness and yield; acceptance cohort differs from the new matched 16-prompt method chart.'),
            'figF_drafter_cost_vs_yield.png':('Backup · mixed','Equal-speedup lines assume a common verification cost; standard SD has five questions, typical differs in template/contract and NF4 is estimated.')}
        level,caveat=descriptions[name]
        return level,name.replace('_',' ').replace('.png',''),caveat
    if '/typical_quality_' in s:
        return 'Backup · current','Target / typical quality pilot','Paired question bootstrap; single judge, truncated answers. Not equivalence. Overview speed/quality joins are not a complete matched feasible frontier.'
    if '/sphinx_vllm_' in s:
        if 'vllm' in name:
            return 'Backup · GPU','Measured vLLM execution check','Five questions, chains, RTX PRO 6000 despite stale L4 label; BF16 drafters. Different checkpoints from Sphinx; INT8 kernel confound.'
        return 'Backup · current','Matched November methods and bases','Sixteen shared prompts; in-sample shape choice. Oracle fake-quant NF4; INT8 borrows BF16; typical uses different prompt template and estimated NF4 yield. State/control costs excluded.'
    if '/dflash_ddtree_opt_' in s:
        caveat='Separate 80-prompt cross-validated DFlash search and 16-prompt method/template comparisons. Check actual table/cohort; not a unique universal optimum.'
        if 'ladder' in name:caveat+=' Saved ladder and current generator use measured NF4 oracle acceptance for NF4 groups; the README description of a BF16-only ladder is stale.'
        if 'speedup_by_basis' in name:caveat+=' Original caption may retain stale borrowed-NF4 wording; README/table specify updated NF4 oracle acceptance.'
        return 'Backup · current','DFlash policy, block-size, precision and template study',caveat
    if '/dflash_tree_replay_' in s or '/method_comparison_' in s:
        return 'Caution · superseded','Early November method comparison','Pre-matched update: some NF4 rows borrow BF16 acceptance and method prompt templates/cohorts differ. Use the Nov 13 matched table for current ranking.'
    if '/dflash_cost_sweep_' in s:
        return 'Backup · current','Parallel drafter cost and bandwidth','Compiler projection; any projected speedup needs its own acceptance source. Not live accelerator throughput.'
    if '/fig2_sphinx_calibrated_' in s:
        if 'isoarea' in s:
            return 'Backup · hypothetical','Array geometry / area sensitivity','Area scaling proxy and modeled architecture; not synthesized silicon or a validated physical equal-area comparison.'
        if 'out_acceptance' in s or 'out_typical' in s:
            return 'Backup · behavior','Acceptance anatomy / depth / precision','Check original cohort and live versus oracle status; typical is lossy. Do not silently substitute these yields into the 16-prompt current comparison.'
        return 'Backup · current','Calibrated-compiler cost and precision sweeps','Compiler db08440, layer extrapolation; MVU feed unresolved. Original acceptance sources vary; use cost curves for mechanism and matched November table for ranking.'
    if '/eagle_branch_analysis_' in s:
        return 'Backup · historical','Branch coverage, waste and budget','Twelve quantized-reference prompts; approximate CPU replay (87.5% round-length match); historical cost basis.'
    if '/eagle_acceptance_' in s or '/sd_acceptance_' in s:
        return 'Backup · historical','Acceptance and proposal-cost anatomy','Historical workload/hardware basis. Distinguish accepted drafts from committed tokens; oracle checks do not certify live exactness.'
    if '/specmquant_20260929/' in s:
        return 'Historical','Operator, phase, utilization and schedule diagnosis','Pre-calibration compiler/basis. Resource reservation is not useful utilization; old occupancy alone does not demonstrate feasible overlap.'
    return 'Historical','Earlier algorithm / quantization exploration','Historical model, workload and compiler basis; consult neighboring report and the experiment ledger before comparing numbers.'

STYLE = '''
:root{--ink:#172b43;--muted:#596b80;--blue:#2563a6;--line:#dbe3ec}
*{box-sizing:border-box}body{font:16px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:var(--ink);margin:0;background:#f4f7fa}
main{max-width:1120px;margin:36px auto;background:white;padding:42px 54px;border-radius:12px}
h1{font-size:36px;line-height:1.2}h2{font-size:26px;margin-top:48px;padding-top:12px;border-top:1px solid var(--line)}h3{font-size:21px;margin-top:32px}
p{max-width:100%}a{color:var(--blue)}img{max-width:100%;height:auto}table{width:100%;border-collapse:collapse;font-size:14px;margin:24px 0}
th,td{padding:10px 12px;text-align:left;border-bottom:1px solid var(--line);vertical-align:top}th{background:#edf3f9}
code{font-size:.9em;background:#edf3f9;padding:2px 4px}nav{display:flex;gap:16px;flex-wrap:wrap;margin-bottom:24px}
.meta,.caption{color:var(--muted);font-size:14px}.card{margin:30px 0;padding:22px;border:1px solid var(--line);border-radius:8px}
.badge{font-size:12px;font-weight:700;background:#e9f0f8;border-radius:12px;padding:4px 9px}.hidden{display:none}
input,select{font:inherit;padding:10px;border:1px solid #9aafc6;border-radius:5px;max-width:100%}.controls{position:sticky;top:0;background:#fff;padding:12px 0;z-index:2;border-bottom:1px solid var(--line)}
.figure-link{overflow-wrap:anywhere;font-size:12px}section{scroll-margin-top:20px}
@media(max-width:700px){main{margin:0;padding:22px}table{font-size:12px}th,td{padding:5px}h1{font-size:28px}}
@media print{body{background:white}main{margin:0;padding:0;max-width:none}nav,.controls{display:none}h2,h3{break-after:avoid}img,.card,table{break-inside:avoid}a{color:inherit}h2{break-before:page}}
'''

def page(title,body):
    return '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>'+esc(title)+'</title><style>'+STYLE+'</style></head><body><main>'+body+'</main></body></html>'

def md_html(path):
    rendered=markdown.markdown(path.read_text(),extensions=['tables','fenced_code','toc'])
    def img(m):
        target=(path.parent/m.group(1)).resolve()
        assert target.exists(),target
        return 'src="'+data_uri(target)+'"'
    return re.sub(r'src="([^\"]+\.png)"',img,rendered)

def main():
    figures=sorted({p.resolve() for scope in SCOPE for p in (ROOT/scope).rglob('*.png')
                    if p.name not in EXCLUDE and 'contact_sheets' not in p.parts})
    figures.sort(key=lambda p:(0 if str(p) in new else 1 if p.name in CORE else 2,str(p)))
    records=[]
    for i,p in enumerate(figures,1):
        status,point,caution=classify(p)
        companions=[q for ext in ['.svg','.pdf'] if (q:=p.with_suffix(ext)).exists()]
        records.append({'number':i,'path':str(p.relative_to(ROOT)),'relative_path':rel(p),
            'status':status,'point':point,'caution':caution,'companions':[rel(c) for c in companions],
            'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
    trace_paths=sorted(p for p in (ROOT/'voyager_out').rglob('*.svg') if not p.with_suffix('.png').exists())
    catalog=['# Figure catalog — November 17 revision','',
        f'{len(figures)} research/report charts ({len(new)} new) plus {len(trace_paths)} compiler schedule SVGs. PNG/SVG/PDF versions of the same chart are grouped. Viewer screenshots and rendered prose pages are excluded.',
        '', 'Open [FIGURE_GALLERY.html](FIGURE_GALLERY.html) for searchable previews. The nine new figures are selected for the main talk; older figures remain available with interpretation labels.', '',
        '| # | Figure | Use | Point / caveat |','|---:|---|---|---|']
    for r in records:
        variants=' '.join(f'[{Path(q).suffix[1:].upper()}]({q})' for q in r['companions'])
        catalog.append(f"| {r['number']} | [{Path(r['path']).name}]({r['relative_path']}) {variants} | {r['status']} | {r['point']}. {r['caution']} |")
    catalog+=['','## Raw compiler schedules','',
        'These are operation schedules rather than presentation-level result plots. Retain their run-specific hardware basis; a busy-unit trace is not physical useful utilization. They are included in the portable ZIP for inspection.','']
    catalog += [f'- [{p.relative_to(ROOT)}]({rel(p)})' for p in trace_paths]
    (HERE/'FIGURE_CATALOG.md').write_text('\n'.join(catalog)+'\n')
    (HERE/'figure_catalog.json').write_text(json.dumps({'charts':records,'raw_schedule_svgs':[str(p.relative_to(ROOT)) for p in trace_paths]},indent=2)+'\n')

    options=sorted({r['status'] for r in records})
    body=f'<nav><a href="PRESENTATION.html">Presentation outline</a><a href="FIGURE_CATALOG.md">Source index</a></nav><h1>Research figure gallery</h1><p>{len(figures)} charts, including {len(new)} new presentation figures. Images are embedded for offline viewing. Each card retains a path to its original export and any vector/PDF version.</p><p class="meta">Current projections, historical results, hypothetical hardware and unmatched comparisons are labeled separately. Use the slide outline to choose core figures.</p>'
    body+='<div class="controls"><input id="search" aria-label="Search figures" placeholder="Search method, topic, filename…"> <select id="status" aria-label="Filter evidence status"><option value="">All evidence types</option>'+''.join(f'<option>{esc(s)}</option>' for s in options)+'</select> <span id="count"></span></div>'
    for r,p in zip(records,figures):
        body+=f'<article class="card" data-status="{esc(r["status"])}"><span class="badge">{esc(r["status"])}</span><h3>{r["number"]}. {esc(p.stem.replace("_"," "))}</h3><p>{esc(r["point"])}</p><img loading="lazy" alt="{esc(r["point"])}" src="{data_uri(p)}"><p class="caption">{esc(r["caution"])}</p><p class="figure-link"><a href="{esc(rel(p))}">{esc(r["path"])}</a>'
        body+=''.join(f' · <a href="{esc(c)}">{Path(c).suffix[1:].upper()}</a>' for c in r['companions'])+'</p></article>'
    body+=f'<details><summary>{len(trace_paths)} raw compiler schedule SVGs</summary><ul>'+''.join(f'<li><a href="{esc(rel(p))}">{esc(p.relative_to(ROOT))}</a></li>' for p in trace_paths)+'</ul></details>'
    body+='''<script>
const cards=[...document.querySelectorAll('.card')], search=document.querySelector('#search'), status=document.querySelector('#status');
function filter(){let n=0;for(const c of cards){const show=c.textContent.toLowerCase().includes(search.value.toLowerCase())&&(!status.value||c.dataset.status===status.value);c.classList.toggle('hidden',!show);n+=show;}document.querySelector('#count').textContent=n+' charts';}
search.addEventListener('input',filter);status.addEventListener('change',filter);filter();
</script>'''
    (HERE/'FIGURE_GALLERY.html').write_text(page('Research figure gallery',body))

    body='<nav><a href="#research-outline">Research story</a><a href="#speaker-outline">Slide-by-slide notes</a><a href="FIGURE_GALLERY.html">All figures</a><a href="SLIDES.md">Editable Markdown</a></nav><p class="meta">November 17, 2026 · 24 slides · 35 minutes + 5 discussion · Based on saved repository evidence</p>'
    body+='<section id="research-outline">'+md_html(HERE/'OUTLINE.md')+'</section>'
    body+='<section id="speaker-outline">'+md_html(HERE/'SLIDES.md')+'</section>'
    (HERE/'PRESENTATION.html').write_text(page('When is speculation worth it? — research presentation outline',body))

    # Contact sheets are temporary review artifacts, not another set of user-facing figures.
    review=Path('/tmp/specdecoding-presentation-review');review.mkdir(exist_ok=True)
    for start in range(0,len(figures),20):
        sheet=Image.new('RGB',(1600,1100),'#e8edf3');draw=ImageDraw.Draw(sheet)
        for j,p in enumerate(figures[start:start+20]):
            x=(j%4)*400;y=(j//4)*220
            im=Image.open(p).convert('RGB');im.thumbnail((394,190))
            sheet.paste(im,(x+(394-im.width)//2,y))
            draw.text((x+4,y+191),f'{start+j+1}: {p.stem[:50]}',fill='#182c43')
            draw.text((x+4,y+205),classify(p)[0],fill='#53657a')
        sheet.save(review/f'contact_{start//20+1:02d}.png')

    # Validate all Markdown local links before packing. Directory links are allowed.
    checked=[];missing=[]
    for name in ['OUTLINE.md','SLIDES.md','FIGURE_CATALOG.md']:
        for link in re.findall(r'\]\(([^)]+)\)',(HERE/name).read_text()):
            if '://' in link or link.startswith('#'):continue
            dest=(HERE/link.split('#')[0]).resolve()
            (checked if dest.exists() else missing).append(str(dest))
    # Package script/link appears in OUTLINE and must exist at this point.
    assert not missing, missing
    slide_text=(HERE/'SLIDES.md').read_text()
    assert len(re.findall(r'^### \d+\.',slide_text,re.M))==24
    minutes=[]
    for line in slide_text.splitlines():
        m=re.match(r'^\| (\d+) \| .* \| ([0-9.]+) \| ([0-9.]+) \|$',line)
        if m:minutes.append(float(m[2]))
    assert len(minutes)==24 and abs(sum(minutes)-35)<1e-8,minutes
    for r in manifest['figures']:
        for kind in ['png','svg']:assert (HERE/r[kind]).exists()

    # Preserve repo-relative source structure, so references work after unzipping.
    pack=set(figures+trace_paths)
    for p in figures:
        for ext in ['.svg','.pdf']:
            if p.with_suffix(ext).exists():pack.add(p.with_suffix(ext))
    pack.update(HERE/p for p in ['OUTLINE.md','SLIDES.md','FIGURE_CATALOG.md','figure_catalog.json',
        'PRESENTATION.html','FIGURE_GALLERY.html','make_presentation_assets.py','build_presentation_package.py',
        'presentation_figure_numbers.csv','presentation_figure_manifest.json'])
    pack.update(ROOT/p for p in manifest['source_sha256'])
    # Include linked Markdown reports recursively, but not remote weights or raw logs.
    queue=[p for p in pack if p.suffix=='.md'];seen=set()
    while queue:
        p=queue.pop()
        if p in seen:continue
        seen.add(p)
        for link in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            if '://' in link or link.startswith('#'):continue
            dest=(p.parent/link.split('#')[0]).resolve()
            if dest.exists() and dest.is_file() and ROOT in dest.parents and dest.suffix in ['.md','.csv']:
                pack.add(dest)
                if dest.suffix=='.md':queue.append(dest)
    # Figures in imported reports remain separately discoverable; only essential input
    # JSONs are packed to avoid copying giant logs or trained weights.
    result={'charts':len(figures),'new_figures':len(new),'raw_schedule_svgs':len(trace_paths),
        'checked_local_links':len(checked),'missing_local_links':missing,'slides':24,
        'speaking_minutes':sum(minutes),'discussion_minutes':5,
        'source_hashes_verified':all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in manifest['source_sha256'].items()),
        'package_files':len(pack)+2}
    assert result['source_hashes_verified']
    (HERE/'validation.json').write_text(json.dumps(result,indent=2)+'\n');pack.add(HERE/'validation.json')
    with zipfile.ZipFile(HERE/'research_presentation_40min.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        z.writestr('START_HERE.html','<!doctype html><meta charset="utf-8"><title>Research presentation</title><h1>When is speculation worth it?</h1><p><a href="research/outline_20261116/PRESENTATION.html">Read the research outline and slide notes</a></p><p><a href="research/outline_20261116/FIGURE_GALLERY.html">Browse all figures</a></p><p>24 slides; 35 minutes plus 5 minutes discussion. New plots include PNG and editable SVG exports. See validation.json and the figure manifest for provenance.</p>')
        for p in sorted(pack):z.write(p,str(p.relative_to(ROOT)))
    print(json.dumps(result,indent=2))
    print('Package MB:',round((HERE/'research_presentation_40min.zip').stat().st_size/1e6,2))

if __name__=='__main__':main()
