"""Resumable local compiler anchors for the EAGLE-3 screen."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'voyager_out/eagle3_search_20260907'


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--bf16',action='store_true')
    p.add_argument('--target-widths',default='1,8,16,32,60')
    args=p.parse_args()
    jobs=[]
    for mode,widths in [('carry',[1,2,4,8,12]),('frontier',[1,2,4,6,8,10])]:
        for n in widths:
            output=OUT/'draft_int6'/f'{mode}{n}'
            jobs.append((output,[sys.executable,'tools/profile_eagle3_cost.py','--mode',mode,
                                 '--width',str(n),'--output',str(output)]))
    for n in map(int,args.target_widths.split(',')):
        output=OUT/'target_mixed'/f'N{n}'
        jobs.append((output,[sys.executable,'tools/profile_eagle3_target_cost.py',
            '--model','meta-llama/Meta-Llama-3.1-8B','--tokens',str(n),
            '--random-weights','--no-kivi','--output',str(output)]))
    if args.bf16:
        for mode,widths in [('carry',[1,12]),('frontier',[1,10])]:
            for n in widths:
                output=OUT/'draft_bf16'/f'{mode}{n}'
                jobs.append((output,[sys.executable,'tools/profile_eagle3_cost.py','--mode',mode,
                    '--width',str(n),'--qconfig','bf16','--output',str(output)]))
        for n in (1,16,60):
            output=OUT/'target_bf16'/f'N{n}'
            jobs.append((output,[sys.executable,'tools/profile_eagle3_target_cost.py',
                '--model','meta-llama/Meta-Llama-3.1-8B','--tokens',str(n),'--qconfig','bf16',
                '--random-weights','--no-kivi','--output',str(output)]))
    failures=[]
    for output,command in jobs:
        if (output/'summary.json').exists():
            print('REUSE',output,flush=True)
            continue
        output.mkdir(parents=True,exist_ok=True)
        print('START',output,flush=True)
        with (output/'compile.log').open('w') as log:
            process=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        print('DONE',output,process.returncode,flush=True)
        if process.returncode:
            failures.append(str(output))
            print((output/'compile.log').read_text()[-2000:],flush=True)
    (OUT/'cost_sweep_status.json').write_text(json.dumps({'failures':failures,'jobs':len(jobs)},indent=2))
    if failures:raise SystemExit(1)


if __name__=='__main__':main()
