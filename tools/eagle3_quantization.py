"""Portable fake quantization for the official EAGLE runtime's older PyTorch.

Lookup maps are exported from pinned Voyager. The kernel reproduces its
block-64 microscaling, including BF16 intermediates and unsigned E5M3 scales.
Floating caches are retained; this is explicitly not native KIVI execution.
"""
import base64
import json
from pathlib import Path
import types
import zlib

import torch
import torch.nn.functional as F


def lookup(x, table):
    indices = x.to(torch.bfloat16).contiguous().view(torch.int16).to(torch.int32) & 65535
    return table[indices].to(x.dtype)


def quantize_last(x, table, scale_table):
    width = x.shape[-1]
    padded = F.pad(x, (0, (-width) % 64))
    blocks = padded.reshape(*x.shape[:-1], -1, 64)
    scale = lookup(blocks.abs().amax(-1, keepdim=True) / 31.0, scale_table)
    scale = torch.where(scale > 0, scale, 1.0)
    result = lookup(blocks / scale, table) * scale
    return result.reshape(*x.shape[:-1], -1)[..., :width]


class Quantizer:
    def __init__(self, path, device, compile_kernel=False):
        payload = json.loads(Path(path).read_text())
        self.tables = {}
        for name, data in payload['maps'].items():
            raw = bytearray(zlib.decompress(base64.b64decode(data)))
            self.tables[name] = torch.frombuffer(raw, dtype=torch.bfloat16).clone().to(device)
        if compile_kernel:
            # Fused CUDA kernels must retain the BF16 rounding points used by
            # Voyager's eager fake quantizer; otherwise codes can change.
            import torch._inductor.config as inductor_config
            inductor_config.emulate_precision_casts = True
            import torch._dynamo.config as dynamo_config
            dynamo_config.cache_size_limit = 128
            dynamo_config.accumulated_cache_size_limit = 256
        self.kernel = torch.compile(quantize_last, dynamic=True, fullgraph=True) if compile_kernel else quantize_last
        if compile_kernel:
            for kind in ('nf4_6','int6'):
                for shape,axis in [((3,128),-1),((1,4,7,129),-1),((1,4,129,7),-2)]:
                    sample = torch.randn(shape,device=device,dtype=torch.bfloat16)*.07
                    expected = self(sample,kind,axis,compiled=False)
                    actual = self(sample,kind,axis)
                    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
            print('Compiled/eager CUDA fake-quant: 6 exact comparisons passed',flush=True)

    def __call__(self, x, kind='int6', axis=-1, compiled=True):
        moved = x.movedim(axis, -1)
        kernel = self.kernel if compiled else quantize_last
        return kernel(moved, self.tables[kind], self.tables['fp8_e5m3']).movedim(-1, axis)


class AttentionTorch:
    """Override only the two matmuls in one attention forward's globals."""
    def __init__(self, quantizer):
        self.quantizer = quantizer

    def __getattr__(self, name):
        return getattr(torch, name)

    def matmul(self, a, b):
        return torch.matmul(self.quantizer(a, axis=-1), self.quantizer(b, axis=-2))


def install(module, quantizer, activation='int6'):
    counts = {'linears':0,'attention_modules':0,'weight_elements':0}
    for name, child in module.named_modules():
        if isinstance(child, torch.nn.Linear):
            with torch.no_grad():
                for start in range(0, child.weight.shape[0], 128):
                    weight = child.weight[start:start+128]
                    weight.copy_(quantizer(weight, 'nf4_6', compiled=False))
            if activation is not None:
                kind = 'int6' if name.endswith('lm_head') else activation
                child.register_forward_pre_hook(lambda _, args, kind=kind: (quantizer(args[0], kind),) + args[1:])
            counts['linears'] += 1
            counts['weight_elements'] += child.weight.numel()
        # activation=None quantizes weights only: no input hooks, unquantized attention.
        if activation is not None and name.endswith('self_attn'):
            original = child.forward.__func__
            namespace = dict(original.__globals__)
            namespace['torch'] = AttentionTorch(quantizer)
            replacement = types.FunctionType(original.__code__, namespace, original.__name__,
                                             original.__defaults__, original.__closure__)
            replacement.__kwdefaults__ = original.__kwdefaults__
            child.forward = types.MethodType(replacement, child)
            counts['attention_modules'] += 1
    return counts


def prepare_maps(output):
    # This branch runs locally where the pinned compiler is installed.
    from tools import profile_standard_sd_cost
    from voyager_compiler.quantization.fake_quantize import get_quantization_map
    maps = {}
    for kind in ('nf4_6','int6','fp8_e5m3'):
        table = get_quantization_map(kind)
        if isinstance(table, tuple):
            table = table[1][table[0]]
        raw = table.contiguous().view(torch.uint8).numpy().tobytes()
        maps[kind] = base64.b64encode(zlib.compress(raw)).decode()
    payload = {'voyager_commit':'67a0e907f02c8af29ec4061187e786fb89b97d23','maps':maps}
    Path(output).parent.mkdir(parents=True,exist_ok=True)
    Path(output).write_text(json.dumps(payload,indent=2)+'\n')
    q = Quantizer(output, 'cpu')
    from voyager_compiler.quantization.qconfig import get_qconfig
    checks = []
    torch.manual_seed(42)
    for kind in ('nf4_6','int6'):
        for shape,axis in [((3,128),-1),((1,4,7,129),-1),((1,4,129,7),-2)]:
            spec = f'{kind},qs=microscaling,bs=64,ax={axis},scale=fp8_e5m3'
            oracle = get_qconfig(spec,None,None).activation()
            for dtype in (torch.bfloat16,torch.float32):
                x = torch.randn(shape,dtype=dtype)*.07
                x.reshape(-1)[:64] = 0
                actual,expected = q(x,kind,axis),oracle(x)
                torch.testing.assert_close(actual,expected,rtol=0,atol=0)
                checks.append({'kind':kind,'shape':shape,'axis':axis,'dtype':str(dtype),'exact':True})
    Path(output).with_suffix('.validation.json').write_text(json.dumps(checks,indent=2)+'\n')
    print('Exact Voyager fake-quant comparisons:', len(checks))


if __name__ == '__main__':
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    prepare_maps(sys.argv[1])
