"""Validate report structure, local links, ledger coverage, and quoted-source hashes."""
from pathlib import Path
import hashlib,json,re,ast

OUT=Path(__file__).resolve().parent
errors=[]
link_count=0
for p in OUT.glob('*.md'):
    s=p.read_text()
    # Code fences are examples, not navigable Markdown.
    prose=re.sub(r'```[^\n]*\n.*?\n```','',s,flags=re.S)
    for match in re.finditer(r'\]\(([^)]+)\)',prose):
        url=match.group(1).strip().strip('<>')
        if url.startswith(('https://','http://','mailto:')): continue
        target,sep,anchor=url.partition('#')
        target=re.sub(r':\d+$','',target)
        dest=(p.parent/target).resolve() if target else p
        link_count+=1
        if not dest.exists():
            errors.append(f'{p.name}: missing {url}')
        elif anchor and dest.suffix=='.md':
            ds=dest.read_text()
            explicit=set(re.findall(r'<a id="([^"]+)"',ds))
            headings=set()
            for h in re.findall(r'^#+ (.+)$',ds,re.M):
                h=re.sub(r'[^\w\- ]','',h.lower()).replace(' ','-')
                headings.add(h)
            if anchor not in explicit|headings:
                errors.append(f'{p.name}: missing anchor {url}')
manifest=json.loads((OUT/'snippet_manifest.json').read_text())
for r in manifest:
    p=Path(r['path'])
    if hashlib.sha256(p.read_bytes()).hexdigest()!=r['source_sha256']:
        errors.append('changed source: '+str(p))
    text='\n'.join(p.read_text().splitlines()[r['start']-1:r['end']])
    if hashlib.sha256(text.encode()).hexdigest()!=r['excerpt_sha256']:
        errors.append('changed excerpt: '+str(p))
for p in OUT.glob('*.py'):
    ast.parse(p.read_text())
for p in OUT.glob('*.json'):
    json.loads(p.read_text())
check=json.loads((OUT/'ledger_validation.json').read_text())
for key in ['missing_reports','unmatched_patterns','unmapped_groups']:
    errors.extend(str(x) for x in check[key])
sections={x[0] for x in json.loads((OUT/'atlas_sections.json').read_text())}
rows=json.loads((OUT/'experiment_ledger.json').read_text())
for r in rows:
    if r['code_section'] not in sections: errors.append('Missing atlas section for '+r['id'])
result={'local_links_checked':link_count,'source_excerpts_checked':len(manifest),
        'campaigns':len(rows),'folder_groups_covered':check['covered_groups'],
        'errors':errors,'experiments_rerun':False}
(OUT/'report_validation.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
if errors: raise SystemExit(1)

