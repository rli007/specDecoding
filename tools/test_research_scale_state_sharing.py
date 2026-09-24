"""Numerical and accounting checks for the scale-state research prototype."""
import unittest
from pathlib import Path
import torch
from tools.eagle3_quantization import Quantizer
from tools.research_scale_state_sharing import factor_values, tree_input

ROOT = Path(__file__).resolve().parents[1]


class ScaleStateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.q = Quantizer(ROOT/'voyager_out/eagle3_search_20260907/quantization_maps.json', 'cpu')

    def test_prefix_branch_packing_and_boundary_properties(self):
        comparisons = 0
        for dtype in (torch.float32, torch.bfloat16):
            for prefix in (1, 31, 63, 64, 65, 127):
                for shape in ('binary', 'chain', 'wide'):
                    ids, positions, visible, paths, order, branches = tree_input(list(range(200)), prefix, shape)
                    torch.manual_seed(prefix)
                    values = torch.randn(len(ids), 128).to(dtype)
                    values[-1] *= 1000
                    values[:, :4] = 0
                    actual, stats = factor_values(values, visible[prefix:], positions, self.q, prefix)
                    for i in range(14):
                        keys = torch.where(visible[prefix+i])[0]
                        keys = keys[positions[keys].argsort(stable=True)]
                        expected = self.q(values[keys].T, axis=-1).T
                        self.assertTrue(torch.equal(actual[i, keys], expected))
                        comparisons += 1
                    self.assertLessEqual(stats['shared_codes'], stats['branch_incremental_codes'])
                    if shape == 'chain':
                        self.assertEqual(stats['shared_codes'], stats['branch_incremental_codes'])
                    perm = torch.cat([torch.arange(prefix), torch.arange(len(ids)-1, prefix-1, -1)])
                    packed, _ = factor_values(values[perm], visible[perm][:, perm][prefix:], positions[perm], self.q, prefix)
                    torch.testing.assert_close(packed.flip(0)[:, perm.argsort()], actual, atol=0, rtol=0)
        self.assertEqual(comparisons, 504)

    def test_accept_and_reject_extracts_canonical_path(self):
        for prefix in (63, 64, 127):
            ids, positions, visible, paths, _, _ = tree_input(list(range(200)), prefix)
            torch.manual_seed(prefix)
            values = torch.randn(len(ids), 128)
            factored, _ = factor_values(values, visible[prefix:], positions, self.q, prefix)
            for path in paths:
                accepted = list(range(prefix)) + [prefix+n for n in path]
                canonical = self.q(values[accepted].T, axis=-1).T
                # Extract only the accepted node's view. No rejected cells or
                # scale metadata are copied into the next committed view.
                self.assertTrue(torch.equal(factored[path[-1], accepted], canonical))


if __name__ == '__main__':
    unittest.main()
