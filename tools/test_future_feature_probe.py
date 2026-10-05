import unittest

import torch
from transformers import LlamaConfig, LlamaForCausalLM
from tools.future_feature_probe import FutureBank, LateHead, grid_layout, prefix_match, split, choose


class FutureFeatureTests(unittest.TestCase):
    def test_grid_blocks_unverified_suffix_and_other_branches(self):
        mask, positions = grid_layout(3, 4, [1, 3, 4], 2, device='cpu', dtype=torch.float32)
        visible = mask[0, 0] == 0
        self.assertTrue(visible[:, :3].all())
        self.assertEqual(positions.tolist(), [[0,1,2,3,4,5,6,5,6,7,8,8,9]])
        self.assertTrue(visible[4:6, 3:4].all())
        self.assertFalse(visible[4:6, 4:7].any())
        self.assertFalse(visible[4:6, 9:].any())
        self.assertFalse(visible[:4, 7:].any())
        with self.assertRaises(ValueError):
            grid_layout(0, 4, [0], 2, device='cpu', dtype=torch.float32)

    def test_future_bank_cannot_change_verification_states(self):
        torch.manual_seed(9)
        target = LlamaForCausalLM(LlamaConfig(vocab_size=41, hidden_size=32,
            intermediate_size=64,num_hidden_layers=2,num_attention_heads=4,
            num_key_value_heads=2,attn_implementation='eager')).eval().requires_grad_(False)
        model = FutureBank(target,horizon=3,views=4,rank=2,mask_id=3,all_projections=True)
        prefix, spine = [1,2,4], [5,6,7]
        with torch.no_grad():
            bank, states = model(prefix,spine,3,4)
            expected = target.model(torch.tensor([prefix+spine])).last_hidden_state[0,3:]
            torch.testing.assert_close(states,expected,atol=1e-6,rtol=1e-5)
            model.masks.add_(100)
            for a in model.adapters:
                a.up.weight.normal_(0,1)
            changed, again = model(prefix,spine,3,4)
            torch.testing.assert_close(states,again,atol=0,rtol=0)
            self.assertGreater(float((changed-bank).abs().max()),.1)
        bank, states = model(prefix,spine,3,2)
        selected = model.select(bank,states[1],8)
        selected.square().mean().backward()
        self.assertGreater(float(model.masks.grad.abs().sum()),0)
        self.assertIsNone(target.get_input_embeddings().weight.grad)
        self.assertTrue(all(a.base.weight.grad is None for a in model.adapters))
        self.assertTrue(all(a.start is None for a in model.adapters))

    def test_selected_vocabulary_correction_matches_full_head(self):
        torch.manual_seed(3)
        head = LateHead(8,29,rank=4)
        head.output.weight.data.normal_()
        previous, hidden = torch.randn(8),torch.randn(8)
        ids = torch.tensor([2,5,9])
        torch.testing.assert_close(head(previous,hidden,3)[ids],head(previous,hidden,3,ids))
        self.assertFalse(torch.equal(head(previous,hidden,1),head(previous,hidden,2)))

    def test_cached_bank_matches_uncached_and_rolls_back_forecasts(self):
        torch.manual_seed(11)
        target = LlamaForCausalLM(LlamaConfig(vocab_size=41,hidden_size=32,intermediate_size=64,
            num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,attn_implementation='eager')).eval()
        model = FutureBank(target,horizon=3,views=4,rank=2,mask_id=3)
        prefix, spine = [1,4,6], [2,3,5]
        with torch.no_grad():
            expected, states = model(prefix,spine,3,2)
            cache = target.model(torch.tensor([prefix]),use_cache=True).past_key_values
            actual, cached_states = model(prefix,spine,3,2,cache)
            torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)
            torch.testing.assert_close(cached_states,states,rtol=1e-5,atol=1e-6)
            self.assertEqual(cache.get_seq_length(),12)
            cache.crop(len(prefix)+1)
            next_spine = [8,9]
            actual,_ = model(prefix+[spine[0]],next_spine,3,2,cache)
            expected,_ = model(prefix+[spine[0]],next_spine,3,2)
            torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)

    def test_endpoints_and_disjoint_prompt_split(self):
        self.assertEqual(prefix_match([1,2,3],[1,4,3]),1)
        self.assertEqual(prefix_match([1,2,3],[1,2]),2)
        groups = {k:{i for i in range(81,161) if split(i)==k} for k in ('train','tuning','heldout')}
        self.assertEqual([len(groups[k]) for k in groups],[56,8,16])
        self.assertFalse(groups['train'] & groups['heldout'])

    def test_late_selection_uses_actual_bonus_without_another_lm_projection(self):
        from types import SimpleNamespace
        class Transition(torch.nn.Module):
            def forward(self,previous,hidden,endpoint,candidates=None):
                scores = torch.zeros(11)
                scores[(int(previous.argmax())+1)%11] = 9
                return scores if candidates is None else scores[candidates]
        def forbidden_projection(_):
            raise AssertionError('Late selection must use precomputed logits')
        embedding = torch.nn.Embedding.from_pretrained(torch.eye(11))
        target = SimpleNamespace(lm_head=forbidden_projection,get_input_embeddings=lambda:embedding)
        model = SimpleNamespace(head=Transition())
        hidden,base = torch.zeros(3,11),torch.zeros(3,11)
        self.assertEqual(choose(model,hidden,2,1,target,base_logits=base)[0],[3,4,5])
        self.assertEqual(choose(model,hidden,4,1,target,base_logits=base)[0],[5,6,7])


if __name__ == '__main__':
    unittest.main()
