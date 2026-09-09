"""EAGLE target shape with floating cache and uniformly quantized attention.

Matches the portable search arithmetic; no native KIVI or residual exception
is claimed. Layer schedules are extrapolated using the existing profiler.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools import profile_standard_sd_tree_cost as tree

original = tree.cost.common.build_quantizer
tree.cost.common.build_quantizer = lambda qconfig, decode, kivi: original(qconfig,False,False)
tree.split_kv_cache = lambda *args, **kwargs: None

if __name__ == '__main__':
    import json
    tree.main()
    p = Path(sys.argv[sys.argv.index('--output')+1])/'summary.json'
    result=json.loads(p.read_text())
    result['cache']='BF16 full cache; no KIVI or residual precision exception'
    p.write_text(json.dumps(result,indent=2)+'\n')
