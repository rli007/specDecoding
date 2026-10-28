"""Read-only audit of saved research inputs; writes only this report directory.

No model inference, compiler jobs, downloads, or cloud calls are launched.
The inventory is file-level evidence, not an assertion that every run succeeded.
"""
from pathlib import Path
import ast
import hashlib
import json
import subprocess

ROOT = Path('/Users/rli7/Desktop/specDecoding')
OUT = Path(__file__).resolve().parent
RESULT_ROOTS = ['voyager_out', 'run_logs', 'research', 'research2']
REPORT_DIRS = ['docs', 'research', 'research2', 'voyager_out',
               'deliverables/eagle_acceptance_20261013',
               'deliverables/eagle_branch_analysis_20261014',
               'deliverables/sd_acceptance_20261013']
SKIP = {'.git', '__pycache__', 'node_modules', '.venv'}
KEYS = {'status', 'model', 'target', 'draft', 'precision', 'qconfig', 'kivi',
        'context', 'context_length', 'cache_slots', 'tokens', 'width', 'kind',
        'mode', 'layers', 'probe_layers', 'extrapolated_layers', 'hardware',
        'voyager_commit', 'compiler_identity', 'weights', 'latency_ms',
        'extrapolated_full_model_ms', 'error', 'extrapolation', 'norm_softmax'}

def dump(name, obj):
    (OUT/name).write_text(json.dumps(obj, indent=2, ensure_ascii=False)+'\n')

def scalars(value, prefix='', depth=0):
    """Bounded index of aggregate fields; never copy prompt or output text."""
    if depth > 5 or not isinstance(value, dict):
        return {}
    result = {}
    excluded = {'prompt', 'text', 'output_text', 'answer', 'messages', 'argv',
                'command', 'environment', 'env', 'source', 'source_text'}
    for k,v in value.items():
        if k.lower() in excluded:
            continue
        key = f'{prefix}.{k}' if prefix else k
        if v is None or isinstance(v, (int,float,bool)):
            result[key] = v
        elif isinstance(v, str) and len(v)<300 and not k.lower().endswith('token'):
            result[key] = v
        elif isinstance(v, dict):
            result.update(scalars(v,key,depth+1))
    return result

files=[]
summaries=[]
groups={}
for dirname in RESULT_ROOTS:
    for p in sorted((ROOT/dirname).rglob('*')):
        if not p.is_file() or SKIP.intersection(p.parts):
            continue
        rel=p.relative_to(ROOT)
        group='/'.join(rel.parts[:2]) if len(rel.parts)>2 else dirname
        stat=p.stat()
        files.append({'path':str(p),'relative_path':str(rel),'group':group,
                      'bytes':stat.st_size,'suffix':p.suffix})
        g=groups.setdefault(group,{'path':str(ROOT/group),'files':0,'bytes':0,
                                   'metadata_files':[], 'recorded_statuses':{}})
        g['files']+=1;g['bytes']+=stat.st_size
        wanted = (p.name in {'manifest.json','run_config.json','summary.json',
                    'comparison.json','campaign.json','results.json','validation.json',
                    'analysis.json','experiments.json','verification.json'}
                  or p.name.endswith('_summary.json'))
        if wanted and stat.st_size < 4_000_000:
            try: data=json.loads(p.read_text())
            except (ValueError,UnicodeError,OSError): continue
            record={'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
                    'top_level_keys':list(data)[:80] if isinstance(data,dict) else [],
                    'identity':{k:v for k,v in data.items() if k in KEYS} if isinstance(data,dict) else {},
                    'aggregate_fields':scalars(data)}
            summaries.append(record);g['metadata_files'].append(str(p))
            status=data.get('status') if isinstance(data,dict) else None
            if isinstance(status,str):
                g['recorded_statuses'][status]=g['recorded_statuses'].get(status,0)+1
dump('file_inventory.json',files)
dump('artifact_metadata.json',summaries)
dump('folder_inventory.json',groups)

sources=[]
for directory in ['tools','scripts','decoders','research/specmquant_20260929']:
    for p in sorted((ROOT/directory).glob('*.py')):
        try: tree=ast.parse(p.read_text())
        except (ValueError,SyntaxError): continue
        sources.append({'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
            'symbols':[{'name':n.name,'start':n.lineno,'end':n.end_lineno,
                        'kind':type(n).__name__} for n in ast.walk(tree)
                       if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef))]})
dump('source_index.json',sources)

reports=[]; seen=set()
for directory in REPORT_DIRS:
    for p in sorted((ROOT/directory).rglob('*.md')):
        if SKIP.intersection(p.parts) or p in seen: continue
        seen.add(p)
        lines=p.read_text().splitlines()
        excerpts=[{'line':i+1,'text':line} for i,line in enumerate(lines)
                  if i<18 or line.startswith('|') or line.startswith('#')]
        reports.append({'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
                        'lines':len(lines),'excerpts':excerpts})
dump('report_index.json',reports)

cached=[]
cache=Path.home()/'.cache/huggingface/hub'
fields=['model_type','hidden_size','intermediate_size','num_hidden_layers',
        'num_attention_heads','num_key_value_heads','head_dim','vocab_size','tie_word_embeddings']
for pattern in ['models--meta-llama*','models--JackFram*','models--amd*',
                'models--*qwama*','models--*Qwama*','models--lmsys*','models--yuhuili*']:
    for d in cache.glob(pattern):
        for p in sorted(d.glob('snapshots/*/config.json')):
            try: cfg=json.loads(p.read_text())
            except (ValueError,OSError): continue
            cached.append({'path':str(p),'model_cache':d.name,
                           **{k:cfg[k] for k in fields if k in cfg}})
dump('cached_model_shapes.json',cached)

md=['# Saved artifact inventory','',
    'Snapshot: October 27, 2026. File presence is not evidence of a successful run. '
    'Status counts are manifest counts, not independent experiments. Raw outputs may '
    'be gitignored; remote-only artifacts are outside this filesystem inventory.','',
    '| Saved folder | Files | Size (MiB) | Recorded status fields |',
    '| --- | ---: | ---: | --- |']
for name,g in sorted(groups.items()):
    statuses=', '.join(f'{k}: {v}' for k,v in sorted(g['recorded_statuses'].items())) or 'Not recorded in indexed metadata'
    md.append(f"| [{name}]({g['path']}) | {g['files']} | {g['bytes']/2**20:.1f} | {statuses} |")
(OUT/'artifact_inventory.md').write_text('\n'.join(md)+'\n')
dump('inventory_manifest.json',{'date':'2026-10-27','repo':str(ROOT),
    'result_roots':RESULT_ROOTS,'file_count':len(files),'folder_count':len(groups),
    'metadata_records':len(summaries),'reports':len(reports),'source_files':len(sources),
    'repo_status':subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),
    'method':'Filesystem metadata and bounded saved summaries only; no experiments rerun.'})
print(json.dumps({'files':len(files),'folders':len(groups),'metadata':len(summaries),
                  'reports':len(reports),'sources':len(sources),'cached_configs':len(cached)}))
