"""CPU-only checks of the target registry and the code paths a second target touches.

Nothing here downloads or loads a model: the Hub facts in tools/sd_targets.py
(revisions, token ids, drafter layouts) were read from the Hub, not executed.
"""
import importlib.util
from pathlib import Path
import types
import unittest

import torch
from torch import nn

from tools import sd_targets
from tools.eagle3_quantization import AttentionTorch, install
from tools.eagle3_search import DRAFT, TARGET, check_drafter_config, drafter_load_problems
from tools.eagle3_tree_replay import EMBED, embed_file, restore_rope
from tools.future_feature_probe import prompt_ids

ROOT = Path(__file__).resolve().parents[1]


def eager_attention_forward(module, query, key):
    """Stand-in for the module-level helper of Qwen3-style attention."""
    return torch.matmul(query, key)


class HelperAttention(nn.Module):       # both matmuls live in the helper (Qwen3)
    def forward(self, query, key):
        return eager_attention_forward(self, query, key)


class InlineAttention(nn.Module):       # matmuls live in forward (Llama, the EAGLE drafter)
    def forward(self, query, key):
        return torch.matmul(query, key)


class Block(nn.Module):
    def __init__(self, attention):
        super().__init__()
        self.self_attn = attention
        self.proj = nn.Linear(4, 4, bias=False)


class RecordingQuantizer:
    """Identity quantizer that records the kind of every call."""
    def __init__(self):
        self.kinds = []

    def __call__(self, x, kind='int6', axis=-1, compiled=True, global_scale=None):
        self.kinds.append(kind)
        return x


class StubTokenizer:
    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append(kwargs)
        return 'text' if kwargs.get('tokenize') is False else torch.tensor([[1, 2, 3]])

    def __call__(self, text, **kwargs):
        return types.SimpleNamespace(input_ids=torch.tensor([[1, 2]]))


class RegistryTest(unittest.TestCase):
    def test_llama_entry_is_the_historical_setup(self):
        t = sd_targets.get('llama31_8b')
        self.assertEqual(sd_targets.DEFAULT, 'llama31_8b')
        self.assertEqual((TARGET, DRAFT), ('meta-llama/Llama-3.1-8B-Instruct', 'yuhuili/EAGLE3-LLaMA3.1-Instruct-8B'))
        self.assertEqual((t.target, t.eagle, t.eagle_revision), (TARGET, DRAFT, None))
        self.assertEqual(t.target_revision, '0e9e39f249a16976918f6564b8830bc894c89659')
        self.assertEqual((t.dflash, t.dflash_revision), ('z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat',
                                                         'd3af30def9601abdd10810aba220d692f0e803f0'))
        self.assertEqual((t.stop_tokens, t.stop_ids, t.template_kwargs), (('<|eot_id|>',), (128001, 128009), {}))
        self.assertEqual((t.vocab, t.hidden, t.results_root), (128256, 4096, 'eagle3_search_20260907'))

    def test_entries_are_pinned_and_do_not_share_results(self):
        entries = list(sd_targets.TARGETS.values())
        self.assertEqual(len({t.results_root for t in entries}), len(entries))
        self.assertEqual(len({t.target for t in entries}), len(entries))
        for t in entries:
            self.assertEqual(sd_targets.TARGETS[t.key], t)
            self.assertEqual(sd_targets.by_repo(t.target), t)
            for revision in (t.target_revision, t.dflash_revision):
                self.assertRegex(revision, r'^[0-9a-f]{40}$')
        qwen = sd_targets.get('qwen3_8b')
        self.assertRegex(qwen.eagle_revision, r'^[0-9a-f]{40}$')
        self.assertEqual((qwen.stop_tokens, qwen.stop_ids), (('<|im_end|>', '<|endoftext|>'), (151645, 151643)))
        self.assertEqual(qwen.template_kwargs, {'enable_thinking': False})
        with self.assertRaises(ValueError):
            sd_targets.get('qwen3_14b')
        with self.assertRaises(ValueError):
            sd_targets.by_repo('Qwen/Qwen3-14B')


class EagleLoaderChecksTest(unittest.TestCase):
    def test_head_dim_must_equal_hidden_over_heads(self):
        check_drafter_config({'hidden_size': 4096, 'num_attention_heads': 32})                 # Llama drafter
        check_drafter_config({'hidden_size': 4096, 'num_attention_heads': 32, 'head_dim': 128})  # Qwen3-8B drafter
        with self.assertRaises(ValueError):                                                    # Qwen3-4B drafter
            check_drafter_config({'hidden_size': 2560, 'num_attention_heads': 32, 'head_dim': 128})

    def test_silent_partial_load_is_reported(self):
        own = ['embed_tokens.weight', 'fc.weight', 'd2t']
        self.assertEqual(drafter_load_problems(own, ['fc.weight', 'd2t']), ([], []))
        self.assertEqual(drafter_load_problems(own, own), ([], []))
        self.assertEqual(drafter_load_problems(own, ['model.fc.weight', 'd2t']), (['fc.weight'], ['model.fc.weight']))


class QuantizedAttentionTest(unittest.TestCase):
    def run_attention(self, block, quantizer):
        quantizer.kinds.clear()
        a, b = torch.randn(1, 2, 3, 4), torch.randn(1, 2, 4, 3)
        torch.testing.assert_close(block.self_attn(a, b), torch.matmul(a, b))
        return quantizer.kinds

    def test_matmuls_are_quantized_in_forward_or_in_the_helper(self):
        for attention in (InlineAttention(), HelperAttention()):
            quantizer, block = RecordingQuantizer(), Block(attention)
            counts = install(block, quantizer, attention='fp4_pot')
            self.assertEqual(counts['attention_modules'], 1)
            self.assertEqual(self.run_attention(block, quantizer), ['fp4_pot', 'fp4_pot'])
        self.assertIs(eager_attention_forward.__globals__['torch'], torch)   # the shared helper is untouched

    def test_weights_only_leaves_attention_alone(self):
        quantizer, block = RecordingQuantizer(), Block(HelperAttention())
        install(block, quantizer, None)
        self.assertEqual(self.run_attention(block, quantizer), [])

    def test_helper_patched_by_the_caller_is_kept(self):
        quantizer = RecordingQuantizer()
        original = eager_attention_forward
        patched = types.FunctionType(original.__code__, {**original.__globals__,
                                                         'torch': AttentionTorch(quantizer, 'int8_pot')},
                                     original.__name__)
        globals()['eager_attention_forward'] = patched     # as future_feature_probe.quantize_sphinx does
        try:
            block = Block(HelperAttention())
            install(block, quantizer, attention='fp4_pot')
            self.assertEqual(self.run_attention(block, quantizer), ['int8_pot', 'int8_pot'])
        finally:
            globals()['eager_attention_forward'] = original


class PromptAndReplayTest(unittest.TestCase):
    def test_template_arguments_reach_both_prompt_formats(self):
        for prompt_format in ('user_only', 'system'):
            tokenizer = StubTokenizer()
            prompt_ids(tokenizer, 'question', prompt_format)
            self.assertNotIn('enable_thinking', tokenizer.calls[-1])
            prompt_ids(tokenizer, 'question', prompt_format, {'enable_thinking': False})
            self.assertIs(tokenizer.calls[-1]['enable_thinking'], False)

    def test_rope_backfill_is_undone_as_the_modal_run_saw_it(self):
        llama = types.SimpleNamespace(rope_scaling={'rope_theta': 10000.0, 'rope_type': 'default'})
        restore_rope(llama, {})
        self.assertIsNone(llama.rope_scaling)
        self.assertFalse(hasattr(llama, 'rope_theta'))          # pinned drafter then uses base 10000
        qwen = types.SimpleNamespace(rope_scaling={'rope_theta': 1000000, 'rope_type': 'default'})
        restore_rope(qwen, {'rope_scaling': None, 'rope_theta': 1000000})
        self.assertEqual((qwen.rope_scaling, qwen.rope_theta), (None, 1000000))
        old = types.SimpleNamespace(rope_scaling=None, rope_theta=1000000)   # transformers 4: nothing to undo
        restore_rope(old, {'rope_scaling': None, 'rope_theta': 1000000})
        self.assertEqual((old.rope_scaling, old.rope_theta), (None, 1000000))
        scaled = types.SimpleNamespace(rope_scaling={'type': 'linear', 'factor': 2.0})
        restore_rope(scaled, {'rope_scaling': {'type': 'linear', 'factor': 2.0}})
        self.assertEqual(scaled.rope_scaling, {'type': 'linear', 'factor': 2.0})

    def test_other_targets_are_never_priced_with_the_llama_cost_tables(self):
        import json
        import tempfile
        from tools.summarize_eagle3_search import summarize
        with tempfile.TemporaryDirectory() as stage:
            trace = {'status': 'complete', 'records': [], 'precision': 'bf16', 'config': {},
                     'target': sd_targets.get('qwen3_8b').target}
            (Path(stage)/'N24_D5_K6.json').write_text(json.dumps(trace))
            with self.assertRaisesRegex(ValueError, 'cost tables'):
                summarize(stage, ROOT/'voyager_out/eagle3_search_20260907')

    def test_embedding_files_are_per_target(self):
        self.assertEqual(embed_file(sd_targets.get('llama31_8b')), EMBED)
        self.assertEqual(EMBED.name, 'llama31_8b_instruct_embed_tokens.safetensors')
        self.assertEqual(embed_file(sd_targets.get('qwen3_8b')).name, 'qwen3_8b_embed_tokens.safetensors')


@unittest.skipUnless(importlib.util.find_spec('modal'), 'modal is not installed')
class HarnessFamiliesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('vllm_harness', ROOT/'scripts/vllm_harness.py')
        cls.harness = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.harness)

    def test_llama_family_is_the_original_grid(self):
        h = self.harness
        llama = h.FAMILIES['llama31_8b']
        self.assertIs(llama['targets'], h.TARGETS)
        self.assertIs(llama['algos'], h.ALGOS)
        self.assertEqual((llama['backends'], llama['chat']), ({'int8': 'triton'}, {}))
        self.assertEqual(list(h.TARGETS), ['bf16', 'fp8', 'int8', 'nvfp4'])
        self.assertEqual(h.ALGOS['dflash'], ('dflash', 'z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat', 9))
        self.assertEqual(h.make_config('m')['chat'], {})

    def test_qwen_family_matches_the_registry(self):
        qwen, entry = self.harness.FAMILIES['qwen3_8b'], sd_targets.get('qwen3_8b')
        self.assertEqual(qwen['targets']['bf16'], entry.target)
        self.assertEqual(qwen['algos']['eagle3'][:2], ('eagle3', entry.eagle))
        self.assertEqual(qwen['algos']['dflash'], ('dflash', entry.dflash, 15))
        self.assertEqual(qwen['chat'], entry.template_kwargs)
        self.assertEqual(set(qwen['algos']), set(self.harness.ALGOS))

    def test_one_off_runs_default_to_the_family_chat_setting(self):
        chat = self.harness.chat_arguments
        for model in self.harness.TARGETS.values():
            self.assertEqual(chat(model), {})
        self.assertEqual(chat('lmsys/vicuna-7b-v1.3'), {})
        for model in self.harness.QWEN3_8B_TARGETS.values():
            self.assertEqual(chat(model), {'enable_thinking': False})
        self.assertEqual(chat('Qwen/Qwen3-8B', 'on'), {'enable_thinking': True})
        self.assertEqual(chat('meta-llama/Llama-3.1-8B-Instruct', 'off'), {'enable_thinking': False})

    def test_sweep_folders_name_their_family(self):
        family = self.harness.folder_family
        self.assertEqual(family('sweep_20261113-101823'), 'llama31_8b')
        self.assertEqual(family('sweep_qwen3_8b_20261201-090000'), 'qwen3_8b')
        self.assertIsNone(family('my_custom_folder'))

    def test_chat_arguments_reach_the_template(self):
        class Tokenizer(StubTokenizer):
            chat_template = 'x'

            def encode(self, text, **kwargs):
                return [1]
        tokenizer = Tokenizer()
        self.harness.encode_chat(tokenizer, 'question')
        self.assertNotIn('enable_thinking', tokenizer.calls[-1])
        self.harness.encode_chat(tokenizer, 'question', {'enable_thinking': False})
        self.assertIs(tokenizer.calls[-1]['enable_thinking'], False)


class TiedHeadTest(unittest.TestCase):
    def test_quantizing_a_tied_head_leaves_the_embedding_alone(self):
        from tools.eagle3_quantization import untie_head

        class Tied(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed_tokens = nn.Embedding(6, 4)
                self.lm_head = nn.Linear(4, 6, bias=False)
                self.lm_head.weight = self.embed_tokens.weight

        model = Tied()
        before = model.embed_tokens.weight.detach().clone()
        self.assertTrue(untie_head(model))
        with torch.no_grad():
            model.lm_head.weight.zero_()
        self.assertTrue(torch.equal(model.embed_tokens.weight, before))
        self.assertFalse(untie_head(model))                         # nothing left to untie
        self.assertFalse(untie_head(nn.Linear(2, 2)))               # no head at all


if __name__ == '__main__':
    unittest.main()
