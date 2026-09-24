"""Sequential, offline compiler probes; never report simulator costs as silicon."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'voyager_out/research_directions_20260923/compiler'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    cases=[
        ('nf4_baseline_N8',8,[]),
        ('nf4_baseline_N1',1,[]),
        ('nf4_bandwidth256_N8',8,['--dram-bandwidth','256']),
        ('nf4_array128_N8',8,['--pe-array-size','128,128']),
        ('nf4_vector64_N8',8,['--vector-unit-width','64']),
        ('nf4_sram512k_N8',8,['--scratchpad-size','524288']),
        ('nf4_no_double_buffer_N8',8,['--no-double-buffered-l2']),
        ('mxint8_baseline_N8',8,['--qconfig','mxint8','--no-kivi']),
    ]
    env={**os.environ,'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','MPLCONFIGDIR':'/tmp/sd_research_mpl'}
    results=[]
    for name,n,extra in cases:
        cmd=[sys.executable,str(ROOT/'tools/profile_standard_sd_cost.py'),
             '--model','meta-llama/Meta-Llama-3.1-8B','--tokens',str(n),
             '--qconfig','mxnf4_attn_head_int6','--context','512','--random-weights',
             '--dram-bandwidth','64','--scratchpad-size','2097152','--vector-unit-width','128',
             '--output',str(OUT/name),*extra]
        summary=OUT/name/'summary.json'
        start=time.monotonic()
        if summary.exists():
            status='cached_complete';code=0
        else:
            with (OUT/f'{name}.log').open('w') as log:
                try:
                    code=subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=300).returncode
                    status='complete' if code==0 and summary.exists() else 'failed'
                except subprocess.TimeoutExpired:
                    status='timeout';code=None
        result={'name':name,'command':cmd,'status':status,'exit_code':code,'wall_seconds':time.monotonic()-start}
        if summary.exists():
            result['summary']=json.loads(summary.read_text())
            actual=result['summary']['hardware']
            for option,field,convert in [('--dram-bandwidth','dram_bandwidth',float),
                    ('--scratchpad-size','scratchpad_size',int),('--vector-unit-width','vector_unit_width',int)]:
                index=max(i for i,value in enumerate(cmd) if value==option)
                assert actual[field]==convert(cmd[index+1]), (name,field,actual[field])
            assert actual['double_buffered_l2']==('--no-double-buffered-l2' not in extra), name
        else:
            result['error_tail']=(OUT/f'{name}.log').read_text()[-3000:]
        results.append(result)
        (OUT/'campaign.json').write_text(json.dumps(results,indent=2)+'\n')
        print(name,status,result.get('summary',{}).get('extrapolated_full_model_ms'),flush=True)


if __name__=='__main__':main()
