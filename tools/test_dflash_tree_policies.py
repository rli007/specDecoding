import itertools
import unittest

import numpy as np

from tools.dflash_tree_policies import best_first, isotonic, path_indices, ref_ranks, run_fixed


def brute(term, depth, width, nodes):
    def score(p):
        s, a = 0.0, 0
        for d, r in enumerate(p):
            s += term[min(a, 2)][d][r]
            a += r != 0
        return s
    paths = [p for d in range(1, depth + 1) for p in itertools.product(range(width), repeat=d)]
    return {p for p in sorted(paths, key=lambda p: (-score(p), p))[:nodes]}, score


class PolicyTests(unittest.TestCase):
    def test_best_first_with_ancestor_dependent_terms(self):
        rng = np.random.default_rng(4)
        depth, width = 4, 4
        # Non-increasing in rank, <= 0, different per ancestor count.
        term = [np.sort(-rng.exponential(1.0, (depth, width)), axis=1)[:, ::-1].tolist() for _ in range(3)]
        for nodes in (1, 5, 17, 60):
            order, scores = best_first(term, depth, width, nodes)
            expected, score = brute(term, depth, width, nodes)
            self.assertEqual(set(order), expected)
            self.assertTrue(all(p[:-1] in order for p in order if len(p) > 1))
            for p, i in order.items():
                self.assertAlmostEqual(scores[i], score(p), places=9)

    def test_path_indices_and_fixed_replay(self):
        order = {(0,): 0, (1,): 1, (0, 0): 2, (1, 0): 3}
        self.assertEqual(path_indices(order, [1, 0, 2]), [1, 3])
        self.assertEqual(path_indices(order, [0, 2]), [0])
        self.assertEqual(path_indices(order, [-1]), [])
        per = [([0, 2], None), ([0], None), ([], None), ([0, 1], None)]
        # nodes=3: offset 0 takes 2 drafts -> 3; offset 3 takes 2 -> 6 >= 4 -> 2 rounds
        self.assertEqual(run_fixed(per, 4, 3), 2)
        self.assertEqual(run_fixed(per, 4, 1), 3)

    def test_ref_ranks(self):
        ids = np.array([[[5, 6], [7, 8]], [[7, 9], [3, 4]], [[3, 1], [0, 0]]])
        rk = ref_ranks(ids, [1, 6, 7, 3])
        self.assertEqual(rk.tolist(), [[1, 0], [0, 0], [0, -2]])

    def test_isotonic(self):
        out = isotonic(np.array([0.1, 0.3, 0.2, 0.5]), np.array([1, 1, 1, 1.0]))
        self.assertTrue(np.all(np.diff(out) >= -1e-12))
        self.assertAlmostEqual(out[1], 0.25)


if __name__ == '__main__':
    unittest.main()
