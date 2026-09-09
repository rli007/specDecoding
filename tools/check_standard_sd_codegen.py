"""Emit actual Voyager protobuf IR for a representative SD profile.

This is stronger than producing a schedule report, but is not execution of the
C++ backend, SystemC, RTL, or the physical chip. Tensor payloads are not dumped.
"""
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import profile_standard_sd_cost as cost
from tools import profile_repo_efficiency as audit
from google.protobuf import text_format
from voyager_compiler import fake_like
from voyager_compiler.codegen.transform.bufferize import gen_code_bufferized

original=cost.report


def report(graph,config,**kwargs):
    result=original(graph,config,**kwargs)
    output=Path(kwargs['output_dir'])
    inputs=[fake_like(n.value) for n in graph.graph.nodes if n.op=='placeholder']
    try:
        model=gen_code_bufferized(graph,inputs,output_dir=None)
        (output/'model.txt').write_text(text_format.MessageToString(model))
        (output/'model.pb').write_bytes(model.SerializeToString())
        status={'status':'IR emitted','binary_bytes':(output/'model.pb').stat().st_size,
                'scope':'Voyager protobuf emission only; no tensor dump or backend execution'}
    except Exception as error:
        status={'status':'IR emission failed','error_type':type(error).__name__,'error':str(error)}
        (output/'codegen_status.json').write_text(json.dumps(status,indent=2)+'\n')
        raise
    (output/'codegen_status.json').write_text(json.dumps(status,indent=2)+'\n')
    return result


if __name__=='__main__':
    cost.report=report
    audit.main()
