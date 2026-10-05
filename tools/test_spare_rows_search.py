import unittest

from tools.spare_rows_search import lookup_paths, extend_paths, matched_prefix, select_spine


class SpareRowsTest(unittest.TestCase):
    def test_lookup_cannot_copy_future_or_wrap_history(self):
        # Only the first 7,8 occurrence has an already observed continuation.
        prefix = [7, 8, 20, 21, 7, 8]
        self.assertEqual(lookup_paths(prefix, span=32), [[20, 21, 7, 8]])
        self.assertEqual(prefix, [7, 8, 20, 21, 7, 8])
        self.assertEqual(lookup_paths([1, 2, 3]), [])

    def test_shared_prefixes_leave_room_for_long_path(self):
        base = [[1, 2, 3], [1, 4]]
        paths, rows = extend_paths(base, [[1, 2, 3, 5, 6, 7], [1, 9]], 6)
        self.assertEqual(rows, 6)
        self.assertIn([1, 2, 3, 5, 6], paths)
        self.assertEqual(matched_prefix(paths, [1, 2, 3, 5, 6, 7], 0), 5)
        self.assertEqual(matched_prefix(paths, [1, 4, 10], 0), 2)
        with self.assertRaises(ValueError):
            extend_paths(base, [[9, 1]], 8)

    def test_proposal_packing_is_independent_of_verification(self):
        base = [[1, 2]]
        paths, rows = extend_paths(base, [[1, 3, 4], [1, 5, 6]], 4)
        self.assertEqual(rows, 4)
        # The later candidate cannot steal rows just because it would match.
        self.assertEqual(matched_prefix(paths, [1, 5, 6], 0), 1)
        self.assertEqual(matched_prefix(paths, [1, 3, 4], 0), 3)

    def test_reserved_spine_keeps_low_score_ancestors(self):
        import torch
        scores = torch.tensor([-.1, -.2, -.3, -.4, -2., -3., -4., -5., -6., -7.])
        parents = torch.tensor([0, 0, 1, 1, 2, 2, 5, 5, 6, 6])
        selected = select_spine(scores, parents, count=4, width=2).tolist()
        self.assertIn(6, selected)
        self.assertIn(4, selected)
        self.assertIn(1, selected)
        for node in selected:
            self.assertTrue(parents[node] == 0 or int(parents[node])-1 in selected)

    def test_forecast_adapters_and_masks_isolate_verified_rows(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        from tools.shared_backbone_probe import SharedForecaster, packed_layout
        torch.manual_seed(3)
        model = LlamaForCausalLM(LlamaConfig(vocab_size=31, hidden_size=32,
            intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, attn_implementation='eager')).eval()
        ids = torch.tensor([[1, 4, 7, 2, 6, 8]])
        with torch.no_grad():
            expected = model(ids).logits
        probe = SharedForecaster(model, horizon=3, rank=2)
        # Nonzero adapters, deliberately large perturbations: verification
        # must stay causal and independent of either forecasting group.
        with torch.no_grad():
            for adapter in probe.adapters:
                adapter.up.weight.normal_(0, .5)
            probe.masks.add_(10)
        logits, hidden = probe(ids, [2, 6])
        torch.testing.assert_close(model.lm_head(hidden), expected, rtol=1e-5, atol=1e-6)
        logits.square().sum().backward()
        self.assertGreater(float(probe.masks.grad.abs().sum()), 0)
        self.assertIsNone(model.get_input_embeddings().weight.grad)
        self.assertTrue(all(a.base.weight.grad is None for a in probe.adapters))
        mask, positions = packed_layout(6, [2, 6], 3, device='cpu', dtype=torch.float32)
        self.assertTrue(bool((mask[0, 0, :6, 6:] < 0).all()))
        self.assertTrue(bool((mask[0, 0, 6:9, 2:6] < 0).all()))
        self.assertTrue(bool((mask[0, 0, 6:9, 9:] < 0).all()))
        self.assertEqual(positions.tolist(), [[0, 1, 2, 3, 4, 5, 2, 3, 4, 6, 7, 8]])

    def test_jacobi_retains_only_exact_prefix_kv(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        from tools.shared_backbone_probe import jacobi_decode
        torch.manual_seed(4)
        model = LlamaForCausalLM(LlamaConfig(vocab_size=31, hidden_size=32,
            intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, eos_token_id=None, pad_token_id=0,
            attn_implementation='eager')).eval()
        prompt = [1, 4, 7]
        expected = model.generate(torch.tensor([prompt]), max_new_tokens=20, do_sample=False,
                                  attention_mask=torch.ones(1, 3, dtype=torch.long))[0, 3:].tolist()
        for horizon in (1, 4, 12):
            actual = jacobi_decode(model, prompt, 20, horizon, stops=())
            self.assertEqual(actual['tokens'], expected)
            self.assertEqual(sum(s['appended'] for s in actual['steps']), 20)


if __name__ == '__main__':
    unittest.main()
