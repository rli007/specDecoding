"""Compile the portable controller on the host and compare it to neural-trace replay.

This validates controller decisions, not the Sphinx runtime or target verifier.
"""
import ctypes
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.standard_sd_stopping import branch_statistics,simulate
from tools.standard_sd_search import cap_budget,write_json


def main():
    work=ROOT/'scratch/standard_sd_stopping_20260907'
    source=work/'controller_check.c';library=work/'controller_check.so'
    source.write_text('''#include "decoders/sd_stopping_controller.h"
unsigned check(unsigned requested, unsigned prefix, unsigned remaining,
               uint64_t mask, float threshold, const float *gaps, unsigned n) {
    unsigned guarded = sd_guarded_budget(requested, prefix, remaining);
    sd_stopping_state s = sd_stopping_begin(mask, guarded, threshold);
    for (unsigned i=0; i<n && s.limit; ++i)
        if (!sd_stopping_observe(&s, gaps[i])) break;
    return s.proposed;
}
unsigned guard(unsigned requested,unsigned prefix,unsigned remaining) {
    return sd_guarded_budget(requested,prefix,remaining);
}
''')
    cmd=['cc','-std=c11','-Wall','-Wextra','-Werror','-shared','-fPIC','-I',str(ROOT),str(source),'-o',str(library)]
    subprocess.run(cmd,check=True)
    lib=ctypes.CDLL(str(library))
    lib.check.argtypes=[ctypes.c_uint,ctypes.c_uint,ctypes.c_uint,ctypes.c_uint64,ctypes.c_float,ctypes.POINTER(ctypes.c_float),ctypes.c_uint]
    lib.check.restype=ctypes.c_uint
    lib.guard.argtypes=[ctypes.c_uint]*3;lib.guard.restype=ctypes.c_uint
    boundary_cases=0
    for prefix in range(1,400):
        for remaining in (1,2,5,32,100):
            for requested in (1,4,12,24,32):
                assert lib.guard(requested,prefix,remaining)==cap_budget(requested,prefix,remaining)
                boundary_cases+=1
    output={}
    for key in ('jack160','llama1b'):
        data=json.loads((ROOT/f'voyager_out/standard_sd_stopping_20260907/{key}.json').read_text())
        chosen=next(r for r in data['finalists'] if r['policy']['rule']=='margin')
        policy=chosen['policy'];mask=sum(1<<k for k in policy['checkpoints'])
        records=json.loads((ROOT/f'run_logs/standard_sd_stopping_20260907/{key}/branches.json').read_text())['records']
        checks=0
        for r in records:
            for row in simulate(r,policy):
                remaining=len(r['target_tokens'])-row['offset']
                cap=cap_budget(policy['max_k'],row['prefix_length'],remaining)
                limit=max([0]+[k for k in policy['checkpoints'] if k<=cap])
                gaps=[s['margin'] for s in branch_statistics(r,row['offset'],limit)]
                values=(ctypes.c_float*len(gaps))(*gaps)
                actual=lib.check(policy['max_k'],row['prefix_length'],remaining,mask,policy['threshold'],values,len(gaps))
                assert actual==row['k'],(key,row,actual)
                checks+=1
        output[key]={'policy':policy,'checkpoint_mask_hex':hex(mask),'checked_steps':checks,'status':'exact',
                     'scope':'Host C controller equals actual-neural-statistic replay; not a chip execution test'}
    write_json(ROOT/'voyager_out/standard_sd_stopping_20260907/controller_validation.json',
               {'compiler_command':cmd,'boundary_cases':boundary_cases,'models':output})
    print(json.dumps(output,indent=2))


if __name__=='__main__':main()
