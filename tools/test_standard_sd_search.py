"""No-download checks of agreement replay and persistent-cache accounting."""

import random
from types import SimpleNamespace
import unittest

from tools.run_quantized_sd_two_phase import normalize_pad_token_id
from tools.standard_sd_search import cap_budget, choose_budget, draft_logit_statistics, policies, simulate_turn, update_state


def draft(prefix):
    # Depends on the complete prefix, so a wrong draft changes later guesses.
    return (sum((i + 1) * token for i, token in enumerate(prefix)) + len(prefix)) % 17


class SearchTests(unittest.TestCase):
    def test_out_of_vocab_padding_alias_uses_valid_eos(self):
        generator = SimpleNamespace(
            pad_token_id=128256,
            eos_token_ids={128001, 128256},
        )
        tokenizer = SimpleNamespace(vocab_size=128256)

        normalize_pad_token_id(generator, tokenizer)

        self.assertEqual(generator.pad_token_id, 128001)

    def test_valid_padding_id_is_unchanged(self):
        generator = SimpleNamespace(pad_token_id=17, eos_token_ids={2})
        tokenizer = SimpleNamespace(vocab_size=128256)

        normalize_pad_token_id(generator, tokenizer)

        self.assertEqual(generator.pad_token_id, 17)

    def test_bf16_ties_use_greedy_argmax_order(self):
        import torch
        predicted, confidence, margin = draft_logit_statistics(torch.ones(257, dtype=torch.bfloat16))
        self.assertEqual(predicted, 0)
        self.assertEqual(margin, 0.0)
        self.assertAlmostEqual(confidence, 1 / 257, places=6)

    def test_replay_matches_autoregressive_proposals(self):
        rng = random.Random(42)
        for prompt_length in (7, 125, 128):
            prompt = [rng.randrange(17) for _ in range(prompt_length)]
            tokens, predictions, confidence = [], [], []
            for _ in range(140):
                next_token = draft(prompt + tokens)
                predictions.append(next_token)
                confidence.append(0.2 + 0.05 * next_token)
                tokens.append(next_token if rng.random() < 0.8 else (next_token + 1) % 17)
            record = {"prompt_ids": prompt, "target_tokens": tokens, "draft_argmax": predictions,
                      "draft_confidence": confidence, "target_residual_length": 128,
                      "draft_residual_length": 128}
            for policy in policies()[::11]:
                state = {"budget": policy.get("initial", 8), "agreement": 0.5}
                offset = 0
                actual = []
                while offset < len(tokens):
                    prefix = prompt + tokens[:offset]
                    requested = choose_budget(policy, confidence[offset], state)
                    k = cap_budget(requested, len(prefix), len(tokens) - offset)
                    candidates = []
                    for _ in range(k):
                        candidates.append(draft(prefix + candidates))
                    accepted = 0
                    for a, b in zip(candidates, tokens[offset:]):
                        if a != b:
                            break
                        accepted += 1
                    actual.append((offset, k, accepted))
                    update_state(policy, state, k, accepted)
                    offset += accepted + 1
                replay = [(r["offset"], r["k"], r["accepted"]) for r in simulate_turn(record, policy)]
                self.assertEqual(actual, replay)

    def test_unverified_guesses_never_fold(self):
        for prefix in range(1, 400):
            for requested in range(1, 33):
                k = cap_budget(requested, prefix, 100)
                if k:
                    last_write = prefix - 1 + k
                    self.assertEqual((prefix - 1) // 128, last_write // 128)
                    self.assertNotEqual(last_write % 128, 127)
        self.assertEqual(cap_budget(8, 127, 100), 0)
        self.assertEqual(cap_budget(8, 128, 100), 0)
        self.assertEqual(cap_budget(8, 129, 100), 8)

    def test_full_acceptance_needs_two_token_catchup(self):
        record = {"prompt_ids": [0] * 8, "target_tokens": [1] * 9,
                  "draft_argmax": [1] * 9, "draft_confidence": [1.0] * 9}
        rows = simulate_turn(record, {"kind": "fixed", "k": 3})
        self.assertEqual(rows[0]["draft_decode_calls"], 2)
        self.assertEqual(rows[0]["draft_catchup_width"], 2)
        self.assertEqual(rows[-1]["draft_catchup_width"], 0)
        self.assertEqual(sum(row["appended"] for row in rows), 9)

    def test_rejection_needs_one_token_catchup(self):
        record = {"prompt_ids": [0] * 8, "target_tokens": [1] * 9,
                  "draft_argmax": [2] * 9, "draft_confidence": [0.9] * 9}
        rows = simulate_turn(record, {"kind": "fixed", "k": 3})
        self.assertEqual(rows[0]["draft_decode_calls"], 2)
        self.assertEqual(rows[0]["draft_catchup_width"], 1)
        self.assertEqual(len(rows), 9)


if __name__ == "__main__":
    unittest.main()
