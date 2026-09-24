"""Exact branch-visible INT6 scale-state factoring, using real model values.

CPU reference implementation, NOT an optimized attention kernel. Fixed numerical
target: every attention row re-quantizes V in logical token groups of 64, using
only that row's ancestors. K/Q and model weights remain FP32. This intentionally
isolates the token-axis V quantizer from other numerical effects.
"""
from __future__ import annotations
import argparse
import copy
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from transformers import AutoModelForCausalLM
from transformers.models.llama import modeling_llama as llama
from tools.eagle3_quantization import Quantizer, lookup


def factor_values(values, visible, positions, quantizer, stable_prefix=0):
    """values[K,C], visible[Q,K]. Merge by (logical group,channel,scale).

    The union contains ancestors only; mask membership is never inferred from
    matching scales. Scales/codes match independent prefix quantization exactly.
    """
    nq, nk = visible.shape
    channels = values.shape[1]
    out = torch.zeros(nq, nk, channels, dtype=values.dtype)
    stats = dict(independent_codes=0, shared_codes=0, branch_incremental_codes=0, scale_states=0,
                 independent_scale_states=0, head_states=0, head_state_slots=0,
                 full_signature_states=0, full_signature_slots=0,
                 scale_metadata_bytes=0, routing_bytes=0, peak_encoded_bytes=0,
                 max_classes=0)
    cols = torch.arange(channels)
    for group in torch.unique(positions // 64):
        keys = torch.where(positions // 64 == group)[0]
        mask = visible[:, keys]
        active = mask.any(1)
        if not active.any():
            continue
        x = values[keys]
        if int(group+1)*64 <= stable_prefix:
            assert mask.all() and len(keys) == 64
            encoded = quantizer(x.T, axis=-1).T
            out[:, keys] = encoded
            continue
        scale = lookup((x.abs()[None] * mask[:, :, None]).amax(1) / 31.,
                       quantizer.tables['fp8_e5m3'])
        scale = torch.where(scale > 0, scale, 1.)
        # Each column independently numbers its exact rounded scale values.
        sorted_scale, order = scale[active].sort(dim=0, stable=True)
        change = torch.ones_like(sorted_scale, dtype=torch.bool)
        change[1:] = sorted_scale[1:] != sorted_scale[:-1]
        sorted_rank = change.long().cumsum(0) - 1
        rank = torch.empty_like(sorted_rank)
        rank.scatter_(0, order, sorted_rank)
        classes = int(sorted_rank.max()) + 1
        bank_scale = torch.ones(classes, channels, dtype=x.dtype)
        bank_scale[rank, cols] = scale[active]
        union = torch.stack([(mask[active].T.float() @ (rank == j).float()) > 0
                             for j in range(classes)])
        bank = torch.zeros(classes, len(keys), channels, dtype=x.dtype)
        divided = x[None] / bank_scale[:, None]
        # Only the union cells are actually sent through the code lookup.
        bank[union] = lookup(divided[union], quantizer.tables['int6']) * \
            bank_scale[:, None].expand_as(bank)[union]
        result = bank[rank[:, None, :], torch.arange(len(keys))[None, :, None],
                      cols[None, None, :]]
        result *= mask[active, :, None]
        rows = torch.where(active)[0]
        out[rows[:, None], keys[None, :]] = result
        nactive = int(active.sum())
        # Charge against an existing committed prefix encoding. Reuse of its
        # original scale is free for both strategies. Count the less-naive
        # branch-copy-on-write baseline that re-encodes only changed scales.
        cached = keys < stable_prefix
        base_max = x[cached].abs().amax(0) if cached.any() else torch.zeros(channels)
        base_scale = lookup(base_max / 31., quantizer.tables['fp8_e5m3'])
        base_scale = torch.where(base_scale > 0, base_scale, 1.)
        already_cached = (bank_scale[:, None] == base_scale) & cached[None, :, None]
        shared = int((union & ~already_cached).sum())
        incremental = 0
        for row in range(nq):
            if not active[row]:
                continue
            ancestors = torch.where(mask[row])[0]
            last = ancestors[positions[keys[ancestors]].argmax()]
            # The node belongs to a later group: this completed path block was
            # encoded by an ancestor and can simply be inherited.
            if int(positions[keys[last]]) != int(positions[visible[row]].max()):
                continue
            parent = ancestors[ancestors != last]
            pmax = x[parent].abs().amax(0) if len(parent) else torch.zeros(channels)
            pscale = lookup(pmax / 31., quantizer.tables['fp8_e5m3'])
            pscale = torch.where(pscale > 0, pscale, 1.)
            incremental += channels + int((scale[row] != pscale).sum()) * len(parent)
        states = int(change.sum())
        stats['independent_codes'] += int(mask.sum()) * channels
        stats['shared_codes'] += shared
        stats['branch_incremental_codes'] += incremental
        stats['scale_states'] += states
        stats['independent_scale_states'] += nactive * channels
        stats['scale_metadata_bytes'] += states  # one E5M3 scale per state
        stats['routing_bytes'] += nactive * channels  # uint8 class id, <=255
        stats['peak_encoded_bytes'] = max(stats['peak_encoded_bytes'],
                                         (shared * 6 + 7) // 8 + states + nactive * channels)
        stats['max_classes'] = max(stats['max_classes'], classes)
        for h in range(channels // 64):
            stats['head_states'] += len(torch.unique(scale[active, h*64:(h+1)*64], dim=0))
            stats['head_state_slots'] += nactive
        stats['full_signature_states'] += len(torch.unique(scale[active], dim=0))
        stats['full_signature_slots'] += nactive
    return out, stats


class AttentionProbe:
    def __init__(self, quantizer):
        self.quantizer = quantizer
        self.mode = 'reference'
        self.prefix = 0
        self.positions = None
        self.stats = []
        self.captures = []
        self.capture = False

    def __call__(self, module, query, key, value, attention_mask, scaling, **kwargs):
        assert query.shape[0] == 1 and module.num_key_value_groups == 1
        q, k, v = query[0], key[0], value[0]
        weights = q @ k.transpose(-1, -2) * scaling
        mask = attention_mask[0, 0]
        visible = mask == 0
        probs = (weights + mask).softmax(-1)
        output = torch.zeros_like(q)
        start = self.prefix if self.mode in ('factor', 'unsafe') else len(visible)
        # Cached/prefill rows use the same canonical reference in every backend.
        for i in range(start):
            ids = torch.where(visible[i])[0]
            ids = ids[self.positions[ids].argsort(stable=True)]
            quantized = self.quantizer(v[:, ids], axis=-2)
            output[:, i] = (probs[:, i, ids, None] * quantized).contiguous().sum(1)
        if self.mode == 'factor':
            flat = v.permute(1, 0, 2).reshape(v.shape[1], -1)
            factored, stats = factor_values(flat, visible[start:], self.positions, self.quantizer, start)
            quantized = factored.reshape(len(visible)-start, v.shape[1], v.shape[0], v.shape[2])
            stats['layer'] = module.layer_idx
            # Compare quantized cells before attention reductions: bitwise equality.
            for row, i in enumerate(range(start, len(visible))):
                ids = torch.where(visible[i])[0]
                ids = ids[self.positions[ids].argsort(stable=True)]
                expected = self.quantizer(v[:, ids], axis=-2)
                actual = quantized[row, ids].permute(1, 0, 2)
                assert torch.equal(expected, actual), (module.layer_idx, i)
                # Fix the reduction schedule too: padding a row with zeros can
                # change FP32 sums, then cross a later quantization threshold.
                output[:, i] = (probs[:, i, ids, None] * actual).contiguous().sum(1)
            self.stats.append(stats)
        elif self.mode == 'unsafe':
            quantized = self.quantizer(v, axis=-2)
            output[:, start:] = probs[:, start:] @ quantized
        if self.capture:
            self.captures.append(dict(layer=module.layer_idx, values=v.detach().clone(),
                                      visible=visible[start:].clone(), positions=self.positions.clone()))
        return output.transpose(0, 1)[None].contiguous(), probs[None]


def tree_input(tokens, prefix_len, shape='binary', permutation=False):
    prefix = tokens[:prefix_len]
    if shape == 'binary':
        parents = [-1, -1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    elif shape == 'chain':
        parents = [-1] + list(range(13))
    else:
        parents = [-1] * 14
    paths = []
    for i, p in enumerate(parents):
        paths.append((paths[p] if p >= 0 else []) + [i])
    # Real continuation vocabulary; alternatives are later tokens, not sampled
    # model continuations. The experiment tests execution, not tree quality.
    branches = tokens[prefix_len:prefix_len+14]
    order = list(reversed(range(14))) if permutation else list(range(14))
    physical = {node: prefix_len+i for i, node in enumerate(order)}
    ids = prefix + [branches[n] for n in order]
    pos = list(range(prefix_len)) + [prefix_len+len(paths[n])-1 for n in order]
    allowed = torch.zeros(len(ids), len(ids), dtype=torch.bool)
    allowed[:prefix_len, :prefix_len] = torch.ones(prefix_len, prefix_len, dtype=torch.bool).tril()
    for n in order:
        allowed[physical[n], :prefix_len] = True
        allowed[physical[n], [physical[a] for a in paths[n]]] = True
    return ids, torch.tensor(pos), allowed, paths, order, branches


def reduce_stats(rows):
    summed = {k: sum(r[k] for r in rows) for k in rows[0] if k not in ('layer', 'peak_encoded_bytes', 'max_classes')}
    summed['peak_encoded_bytes'] = max(r['peak_encoded_bytes'] for r in rows)
    summed['max_classes'] = max(r['max_classes'] for r in rows)
    summed['code_reduction_factor'] = summed['independent_codes']/summed['shared_codes']
    return summed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, default=ROOT/'voyager_out/research_novelty_20260923/scale_states.json')
    ap.add_argument('--quick', action='store_true')
    args = ap.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(230923)
    start = time.monotonic()
    quantizer = Quantizer(ROOT/'voyager_out/eagle3_search_20260907/quantization_maps.json', 'cpu')
    probe = AttentionProbe(quantizer)
    original = llama.eager_attention_forward
    llama.eager_attention_forward = probe
    model = AutoModelForCausalLM.from_pretrained('JackFram/llama-160m', local_files_only=True,
             dtype=torch.float32, attn_implementation='eager').eval()
    path = ROOT/'run_logs/standard_sd_search_20260907/results/jack160_mxnf4_int6_kivi_turns10/agreement.json'
    records = [r for r in json.loads(path.read_text())['records'] if r['turn_index'] == 1]
    cases = [(0, 63, 'binary')] if args.quick else [(i, p, shape) for i in (0, 3)
             for p, shape in [(31, 'binary'), (63, 'binary'), (64, 'binary'),
                               (65, 'binary'), (127, 'binary'), (63, 'chain'), (63, 'wide')]]
    results = []

    def forward(ids, pos, allowed, mode, prefix):
        probe.mode, probe.prefix, probe.positions = mode, prefix, pos
        mask = torch.where(allowed, 0., torch.finfo(torch.float32).min)[None, None]
        return model(torch.tensor([ids]), position_ids=pos[None], attention_mask=mask,
                     use_cache=False).logits[0].detach()

    try:
        with torch.inference_mode():
            for ri, prefix, shape in cases:
                r = records[ri]
                tokens = r['prompt_ids'] + r['target_tokens']
                ids, pos, allowed, paths, order, branches = tree_input(tokens, prefix, shape)
                reference = forward(ids, pos, allowed, 'reference', prefix)
                probe.stats = []
                factored = forward(ids, pos, allowed, 'factor', prefix)
                stats = reduce_stats(probe.stats)
                unsafe = forward(ids, pos, allowed, 'unsafe', prefix)
                assert torch.equal(reference, factored), float((reference-factored).abs().max())
                # Independent sequence forwards validate tree ancestry/RoPE. A
                # subset of leaves covers siblings and all ancestors in binary.
                seq_errors, seq_flips = [], 0
                leaves = [n for n in range(14) if not any(n in p[:-1] for p in paths)]
                for leaf in sorted(set(leaves[:2] + leaves[-2:])):
                    chain = tokens[:prefix] + [branches[n] for n in paths[leaf]]
                    n = len(chain)
                    seq = forward(chain, torch.arange(n), torch.ones(n, n, dtype=torch.bool).tril(),
                                  'reference', prefix)
                    for j, node in enumerate(paths[leaf]):
                        a, b = reference[prefix+node], seq[prefix+j]
                        seq_errors.append(float((a-b).abs().max()))
                        seq_flips += int(a.argmax() != b.argmax())
                # Repacking reverses physical storage, including non-topological
                # order. Logical depths and ancestor masks carry the semantics.
                pi, pp, pm, _, po, _ = tree_input(tokens, prefix, shape, True)
                perm = forward(pi, pp, pm, 'factor', prefix)
                unperm = perm[prefix:][torch.tensor(po).argsort()]
                result = dict(question_id=r['question_id'], prefix=prefix, shape=shape,
                    nodes=14, quantized_cells_exact=True, stats=stats,
                    factor_max_logit_error=float((factored-reference).abs().max()),
                    factor_argmax_flips=int((factored.argmax(-1)!=reference.argmax(-1)).sum()),
                    unsafe_max_logit_error=float((unsafe[prefix:]-reference[prefix:]).abs().max()),
                    unsafe_argmax_flips=int((unsafe[prefix:].argmax(-1)!=reference[prefix:].argmax(-1)).sum()),
                    sequential_max_logit_error=max(seq_errors), sequential_argmax_flips=seq_flips,
                    sequential_node_comparisons=len(seq_errors),
                    permutation_max_logit_error=float((unperm-reference[prefix:]).abs().max()),
                    permutation_argmax_flips=int((unperm.argmax(-1)!=reference[prefix:].argmax(-1)).sum()))
                results.append(result)
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(dict(model='JackFram/llama-160m', revision=model.config._commit_hash,
                    numerical_contract='FP32 model/QK; INT6 V per logical token group64 with BF16 lookup and E5M3 scales; every query uses visible ancestors only; not KIVI delayed residual fold',
                    costs='encoding counts, not kernel latency; CPU factoring materializes expanded tensors; raw V retained; metadata charged separately',
                    cases=results, elapsed_seconds=time.monotonic()-start), indent=2)+'\n')
                print(r['question_id'], prefix, shape, 'encoding reuse', round(stats['code_reduction_factor'],2),
                      'unsafe flips', result['unsafe_argmax_flips'], 'factor error', result['factor_max_logit_error'], flush=True)
    finally:
        llama.eager_attention_forward = original


if __name__ == '__main__':
    main()
