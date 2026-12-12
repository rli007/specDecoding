"""Portable fake quantization for the official EAGLE runtime's older PyTorch.

Lookup maps are exported from pinned Voyager. The kernel reproduces its
microscaling fake-quantizer (``quantize_mx``): block amax scales, BF16
intermediates, scales snapped to an FP8 table or rounded down to a power of
two, and NVFP4's per-tensor global scale. Floating caches are retained; this
is explicitly not native KIVI execution.

Kinds (``KINDS``) name one element format plus its scaling rule:

    nf4_6     NormalFloat-4 codebook in INT6 entries, block 64, E5M3 scale  (Sphinx)
    int6      INT6, block 64, E5M3 scale                                   (Sphinx activations)
    int8_pot  INT8, block 64, power-of-two scale        = compiler ``mxint8_pot``
    fp8_pot   FP8 E4M3, block 64, power-of-two scale    (``uniform_config("fp8_e4m3", pot)``)
    fp4_pot   FP4 E2M1, block 64, power-of-two scale    = compiler ``mxfp4_pot``
    nvfp4     FP4 E2M1, block 16, E4M3 scale, global     = compiler ``nvfp4``
"""
import base64
import json
import math
from pathlib import Path
import types
import zlib

import torch
import torch.nn.functional as F

# kind -> (lookup table, block size, quant_max, scale table or None,
#          power-of-two scale, per-tensor global scale)
KINDS = {
    'nf4_6': ('nf4_6', 64, 31.0, 'fp8_e5m3', False, False),
    'int6': ('int6', 64, 31.0, 'fp8_e5m3', False, False),
    'int8_pot': ('int8', 64, 127.0, None, True, False),
    'fp8_pot': ('fp8_e4m3', 64, 448.0, None, True, False),
    'fp4_pot': ('fp4_e2m1', 64, 6.0, None, True, False),
    'nvfp4': ('fp4_e2m1', 16, 6.0, 'fp8_e4m3', False, True),
}
# Voyager dtype names behind each table (``nf4_6`` predates ``lut4_to_int6``).
TABLE_DTYPES = {'nf4_6': 'lut4_to_int6', 'int6': 'int6', 'fp8_e5m3': 'fp8_e5m3',
                'fp8_e4m3': 'fp8_e4m3', 'fp4_e2m1': 'fp4_e2m1', 'int8': 'int8'}
SCALE_MAX = {'fp8_e4m3': 448.0, 'fp8_e5m3': 57344.0}


def lookup(x, table):
    indices = x.to(torch.bfloat16).contiguous().view(torch.int16).to(torch.int32) & 65535
    return table[indices].to(x.dtype)


def global_scale_of(x, qmax, scale_table_name):
    """NVFP4's per-tensor scale, as Voyager's ``calculate_global_scale``."""
    ratio = x.abs().amax() / (qmax * SCALE_MAX[scale_table_name])
    return ratio.clamp_min(torch.finfo(torch.float32).tiny)


def quantize_last(x, table, scale_table, block=64, qmax=31.0, pot=False, global_scale=None):
    """Fake-quantize blocks along the last axis, as ``quantize_mx`` does."""
    width = x.shape[-1]
    padded = F.pad(x, (0, (-width) % block))
    blocks = padded.reshape(*x.shape[:-1], -1, block)
    amax = blocks.abs().amax(-1, keepdim=True)
    if pot:
        # ``_shared_exponents``: floor(log2(amax)) in the input dtype, then
        # offset by the element format's largest exponent (rounds the scale
        # down, so a block's largest elements can saturate).
        tiny = torch.finfo(torch.float32).tiny
        exponent = torch.floor(torch.log2(amax + tiny * (amax == 0).to(amax.dtype)))
        scale = 2 ** (exponent - math.floor(math.log2(qmax)))
    else:
        scale = amax / qmax
        if global_scale is not None:
            scale = scale / global_scale
        if scale_table is not None:
            scale = lookup(scale, scale_table)
    scale = torch.where(scale > 0, scale, 1.0)
    element_scale = scale if global_scale is None else scale * global_scale
    result = lookup(blocks / element_scale, table) * scale
    if global_scale is not None:
        result = result * global_scale
    return result.reshape(*x.shape[:-1], -1)[..., :width]


class Quantizer:
    def __init__(self, path, device, compile_kernel=False):
        payload = json.loads(Path(path).read_text())
        self.tables = {}
        for name, data in payload['maps'].items():
            raw = bytearray(zlib.decompress(base64.b64decode(data)))
            self.tables[name] = torch.frombuffer(raw, dtype=torch.bfloat16).clone().to(device)
        self.kinds = {k: v for k, v in KINDS.items() if v[0] in self.tables
                      and (v[3] is None or v[3] in self.tables)}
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
            checks = 0
            for kind in self.kinds:
                for shape,axis in [((3,128),-1),((1,4,7,129),-1),((1,4,129,7),-2)]:
                    sample = torch.randn(shape,device=device,dtype=torch.bfloat16)*.07
                    expected = self(sample,kind,axis,compiled=False)
                    actual = self(sample,kind,axis)
                    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
                    checks += 1
            print(f'Compiled/eager CUDA fake-quant: {checks} exact comparisons passed',flush=True)

    def __call__(self, x, kind='int6', axis=-1, compiled=True, global_scale=None):
        table, block, qmax, scale_name, pot, uses_global = self.kinds[kind]
        if uses_global and global_scale is None:
            global_scale = global_scale_of(x, qmax, scale_name)
        moved = x.movedim(axis, -1)
        kernel = self.kernel if compiled else quantize_last
        scale_table = None if scale_name is None else self.tables[scale_name]
        return kernel(moved, self.tables[table], scale_table, block, qmax, pot, global_scale).movedim(-1, axis)


class AttentionTorch:
    """Override only the two matmuls in one attention forward's globals."""
    def __init__(self, quantizer, kind='int6'):
        self.quantizer = quantizer
        self.kind = kind

    def __getattr__(self, name):
        return getattr(torch, name)

    def matmul(self, a, b):
        return torch.matmul(self.quantizer(a, self.kind, axis=-1), self.quantizer(b, self.kind, axis=-2))


def untie_head(module):
    """Give an output head that shares the embedding's weight its own copy.

    Quantizing happens in place, so a tied head (Qwen3-4B) would quantize the embedding table too, which
    the other targets keep in bfloat16. Returns whether anything was untied.
    """
    head = getattr(module, 'lm_head', None)
    if head is None or not any(isinstance(m, torch.nn.Embedding) and m.weight is head.weight for m in module.modules()):
        return False
    head.weight = torch.nn.Parameter(head.weight.detach().clone(), requires_grad=False)
    return True


def install(module, quantizer, activation='int6', weight='nf4_6', attention='int6', head='int6'):
    """Quantize ``module`` in place: ``weight`` for every Linear weight;
    ``activation`` on every Linear input except the ``head`` kind on lm_head;
    ``attention`` on both operands of the two attention matmuls, whether they
    sit in the attention module's forward (Llama, the EAGLE drafter) or in a
    module-level ``eager_attention_forward`` it calls (Qwen3).
    ``activation=None`` quantizes weights only."""
    counts = {'linears':0,'attention_modules':0,'weight_elements':0}
    if untie_head(module):
        counts['head_untied'] = True
    _, _, qmax, scale_name, _, uses_global = KINDS[weight]
    for name, child in module.named_modules():
        if isinstance(child, torch.nn.Linear):
            with torch.no_grad():
                # NVFP4's global scale is per tensor: take it over the whole
                # weight before quantizing it in row chunks.
                g = global_scale_of(child.weight, qmax, scale_name) if uses_global else None
                for start in range(0, child.weight.shape[0], 128):
                    w = child.weight[start:start+128]
                    w.copy_(quantizer(w, weight, compiled=False, global_scale=g))
            if activation is not None:
                kind = head if name.endswith('lm_head') else activation
                child.register_forward_pre_hook(lambda _, args, kind=kind: (quantizer(args[0], kind),) + args[1:])
            counts['linears'] += 1
            counts['weight_elements'] += child.weight.numel()
        # activation=None quantizes weights only: no input hooks, unquantized attention.
        if activation is not None and name.endswith('self_attn'):
            original = child.forward.__func__
            namespace = dict(original.__globals__)
            namespace['torch'] = AttentionTorch(quantizer, attention)
            # Qwen3-style attention keeps both matmuls in a module-level helper, where
            # the override above cannot reach them: re-bind the helper as well. One a
            # caller already patched (future_feature_probe.quantize_sphinx) is kept.
            helper = namespace.get('eager_attention_forward')
            if isinstance(helper, types.FunctionType) and not isinstance(
                    helper.__globals__.get('torch'), AttentionTorch):
                rebound = types.FunctionType(helper.__code__, {**helper.__globals__, 'torch': namespace['torch']},
                                             helper.__name__, helper.__defaults__, helper.__closure__)
                rebound.__kwdefaults__ = helper.__kwdefaults__
                namespace['eager_attention_forward'] = rebound
            replacement = types.FunctionType(original.__code__, namespace, original.__name__,
                                             original.__defaults__, original.__closure__)
            replacement.__kwdefaults__ = original.__kwdefaults__
            child.forward = types.MethodType(replacement, child)
            counts['attention_modules'] += 1
    return counts


def prepare_maps(output):
    # This branch runs locally where the pinned compiler is installed.
    import subprocess
    import voyager_compiler
    from voyager_compiler.quantization.fake_quantize import get_quantization_map, MXFakeQuantize
    root = Path(voyager_compiler.__file__).resolve().parents[2]
    commit = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    maps = {}
    for name, dtype in TABLE_DTYPES.items():
        table = get_quantization_map(dtype)
        raw = table.contiguous().view(torch.uint8).numpy().tobytes()
        maps[name] = base64.b64encode(zlib.compress(raw)).decode()
    payload = {'voyager_commit': commit, 'table_dtypes': TABLE_DTYPES, 'kinds': KINDS, 'maps': maps}
    Path(output).parent.mkdir(parents=True,exist_ok=True)
    Path(output).write_text(json.dumps(payload,indent=2)+'\n')
    q = Quantizer(output, 'cpu')
    checks = []
    torch.manual_seed(42)
    for kind, (table, block, qmax, scale_name, pot, uses_global) in KINDS.items():
        for shape,axis in [((3,128),-1),((1,4,7,129),-1),((1,4,129,7),-2)]:
            oracle = MXFakeQuantize(TABLE_DTYPES[table], quant_max=qmax, ch_axis=axis, block_size=block,
                                    scale_dtype=scale_name, power_2_scale=pot, global_scale=uses_global)
            for dtype in (torch.bfloat16,torch.float32):
                x = torch.randn(shape,dtype=dtype)*.07
                x.reshape(-1)[:64] = 0
                actual,expected = q(x,kind,axis),oracle(x)
                torch.testing.assert_close(actual,expected,rtol=0,atol=0)
                checks.append({'kind':kind,'shape':shape,'axis':axis,'dtype':str(dtype),'exact':True})
        # Row-chunked weight quantization (as ``install`` does) must equal
        # the oracle over the whole weight, global scale included.
        w = torch.randn(256, 192, dtype=torch.bfloat16) * .05
        oracle = MXFakeQuantize(TABLE_DTYPES[table], quant_max=qmax, ch_axis=-1, block_size=block,
                                scale_dtype=scale_name, power_2_scale=pot, global_scale=uses_global)
        g = global_scale_of(w, qmax, scale_name) if uses_global else None
        chunked = torch.cat([q(w[s:s+128], kind, compiled=False, global_scale=g) for s in (0, 128)])
        torch.testing.assert_close(chunked, oracle(w), rtol=0, atol=0)
        checks.append({'kind':kind,'shape':(256,192),'axis':-1,'dtype':'chunked weight','exact':True})
    Path(output).with_suffix('.validation.json').write_text(json.dumps(checks,indent=2)+'\n')
    print('Exact Voyager fake-quant comparisons:', len(checks), 'compiler', commit[:8])


if __name__ == '__main__':
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    prepare_maps(sys.argv[1])
