import itertools
import unittest

import torch

from tools.dflash_tree_replay import accepted_drafts, best_first_tree, chain_tree, replay_record
from tools.future_feature_probe import prefix_match, topk_with_argmax_first


def brute_force(logprobs, nodes):
    depth, width = len(logprobs), len(logprobs[0])
    paths = [p for d in range(1, depth+1) for p in itertools.product(range(width), repeat=d)]
    scored = sorted(paths, key=lambda p: (-sum(logprobs[i][r] for i, r in enumerate(p)), p))
    return set(scored[:nodes])


class TreeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.logprobs = torch.log_softmax(torch.randn(4, 50), -1).topk(4, -1).values.tolist()

    def test_best_first_matches_brute_force_and_is_prefix_closed(self):
        for nodes in (1, 3, 7, 20, 60):
            tree = best_first_tree(self.logprobs, nodes)
            self.assertEqual(tree, brute_force(self.logprobs, nodes))
            self.assertEqual(len(tree), nodes)
            self.assertTrue(all(p[:-1] in tree for p in tree if len(p) > 1))

    def test_acceptance_walks_tree(self):
        ids = [[5, 6], [7, 8], [9, 10]]
        tree = {(0,), (1,), (1, 0), (1, 0, 1)}
        self.assertEqual(accepted_drafts(ids, tree, [6, 7, 10, 99]), 3)
        self.assertEqual(accepted_drafts(ids, tree, [5, 7]), 1)   # (0,0) not in tree
        self.assertEqual(accepted_drafts(ids, tree, [4]), 0)
        self.assertEqual(accepted_drafts(ids, tree, [6]), 1)      # reference ends

    def test_chain_replay_equals_native_prefix_match(self):
        tokens = [1, 2, 3, 4, 5, 6, 7]
        h = 3
        # Drafter "predicts" the right next token except at offset 2.
        argmax = [[tokens[o+d+1] if o+d+1 < len(tokens) and o != 2 else 0 for d in range(h)]
                  for o in range(len(tokens))]
        ids = torch.tensor([[[a, 99] for a in row] for row in argmax])
        entry = {'tokens': tokens, f'h{h}': {'ids': ids, 'logprobs': torch.zeros(ids.shape),
                                             'argmax': ids[..., 0]}}
        offset, rounds = 0, 0
        while offset < len(tokens):
            offset += prefix_match([tokens[offset]] + argmax[offset], tokens[offset:])
            rounds += 1
        self.assertEqual(replay_record(entry, h, None)['rounds'], rounds)

    def test_rank_zero_is_argmax_under_ties(self):
        logits = torch.tensor([[1., 3., 3., 0.], [2., 2., 2., 2.]])
        ids, values, best = topk_with_argmax_first(logits, 2)
        self.assertTrue(torch.equal(ids[:, 0], best))
        self.assertEqual(best.tolist(), [1, 0])
        self.assertEqual(len(set(ids[0].tolist())), 2)

    def test_chain_tree(self):
        self.assertEqual(chain_tree(3), {(0,), (0, 0), (0, 0, 0)})


if __name__ == '__main__':
    unittest.main()
