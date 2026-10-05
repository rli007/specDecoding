"""Exact branch-and-bound stopping for pinned official EAGLE-3 expansion.

Future descendants have cumulative log probability <= their frontier parent's.
Stop only below the current selection cutoff and with no tie at that cutoff.
The latter avoids PyTorch topk choosing a different tied item when array length
changes. The selected node set, sorted physical indices, masks and positions
then remain identical to full expansion.
"""
import hashlib
import inspect
import textwrap
import types


def safe_bound(frontier_max, cutoff, next_score):
    return frontier_max < cutoff and cutoff > next_score


def should_stop(layer, scores_list, frontier_scores, nodes):
    import torch
    if sum(part.numel() for part in scores_list) <= nodes:
        return False
    scores = torch.cat(scores_list,dim=0).reshape(-1)
    top = torch.topk(scores,nodes+1).values
    layer._search_bound_checks += 1
    return safe_bound(float(frontier_scores.max()),float(top[-2]),float(top[-1]))


def install(layer):
    original = type(layer).topK_genrate
    source = textwrap.dedent(inspect.getsource(original))
    needle = '    for i in range(depth):\n'
    if source.count(needle) != 1:
        raise RuntimeError('Pinned EAGLE expansion loop changed; inspect before patching')
    replacement = ("    self._search_expansions = 0\n"
                   "    self._search_bound_checks = 0\n"
                   "    for i in range(depth):\n"
                   "        if getattr(self, '_search_early_stop', False) and _search_should_stop(self, scores_list, scores, total_tokens):\n"
                   "            break\n"
                   "        self._search_expansions += 1\n")
    namespace = dict(inspect.unwrap(original).__globals__)
    namespace['_search_should_stop'] = should_stop
    source_patched = source.replace(needle,replacement)
    selection = '    top_scores_index = top_scores.indices\n'
    if source_patched.count(selection) != 1:
        raise RuntimeError('Pinned EAGLE tree selection changed')
    from tools.spare_rows_search import select_spine
    namespace['_search_select_spine'] = select_spine
    source_patched = source_patched.replace(selection, selection +
        "    if getattr(self, '_search_spine', False):\n"
        "        pool_parents = torch.cat(parents_list, dim=0).repeat_interleave(top_k).long()\n"
        "        top_scores_index = _search_select_spine(scores_list, pool_parents, total_tokens, top_k)\n")
    exec(compile(source_patched,'<eagle3-exact-bound>','exec'),namespace)
    layer.topK_genrate = types.MethodType(namespace['topK_genrate'],layer)
    return {'upstream_function_sha256':hashlib.sha256(source.encode()).hexdigest(),
            'rule':'max future score < top-N cutoff, with strict cutoff gap'}
