"""Target and drafter identities for the EAGLE-3 / DFlash acceptance tools.

One entry per target model. tools/eagle3_search.py and
tools/future_feature_probe.py take ``--target <key>`` (so do the Modal
entrypoint and ``eagle3_tree_replay.py fetch-embed``); the default,
llama31_8b, reproduces every earlier run unchanged. Standard library only:
the Modal entrypoint and the stdlib-only importers of eagle3_search load it.

Both Qwen3 entries were first run on 2026-12-09 (research/family_sweep_20261209).

Requirements for a new entry (checked on the Hub from configs and file lists):
  - both drafters were trained for exactly this target checkpoint;
  - the EAGLE-3 drafter is in the SafeAILab layout (one-layer Llama-style
    config.json with draft_vocab_size, plus pytorch_model.bin) and its
    head_dim equals hidden_size / num_attention_heads, which the pinned
    EAGLE code assumes. AngelSlim's current Qwen3-4B drafter breaks that rule
    (head_dim 128, quotient 80) but its first upload, pinned below, keeps it;
    its 8B, 14B and 32B ones keep it;
  - the pinned EAGLE package has a model class for the target (Llama,
    Qwen2, Qwen3 dense);
  - the DFlash drafter is in the z-lab layout (dflash.py, loaded with
    trust_remote_code under transformers 4.57.3).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Target:
    key: str
    target: str                  # verifier checkpoint on the Hub
    target_revision: str         # verifier commit: always pinned by the DFlash probe, see eagle_revision
    eagle: str                   # EAGLE-3 drafter
    eagle_revision: str | None   # None = the historical Llama EAGLE runs: drafter AND target from the
                                 # Hub's default branch. A commit pins both (target at target_revision).
    dflash: str                  # DFlash drafter
    dflash_revision: str
    stop_tokens: tuple           # eagle3_search stops on these and on the tokenizer's eos
    stop_ids: tuple              # future_feature_probe stops on these ids
    vocab: int                   # token-embedding shape, for the CPU tree replay
    hidden: int
    results_root: str            # folder on the specdecoding-results volume
    template_kwargs: dict = field(default_factory=dict)   # extra chat-template arguments
    eagle_rope_theta: float | None = None   # RoPE base of the EAGLE-3 drafter; None = what its config.json says


DEFAULT = 'llama31_8b'
TARGETS = {t.key: t for t in (
    # The two tools keep their historical Llama stop sets: eagle3_search stops on
    # <|eot_id|> only, the DFlash probe on <|end_of_text|> as well.
    Target(key='llama31_8b',
           target='meta-llama/Llama-3.1-8B-Instruct',
           target_revision='0e9e39f249a16976918f6564b8830bc894c89659',
           eagle='yuhuili/EAGLE3-LLaMA3.1-Instruct-8B', eagle_revision=None,
           dflash='z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat',
           dflash_revision='d3af30def9601abdd10810aba220d692f0e803f0',
           stop_tokens=('<|eot_id|>',), stop_ids=(128001, 128009),
           vocab=128256, hidden=4096, results_root='eagle3_search_20260907'),
    # Qwen3 answers in thinking mode unless the template is told otherwise; both
    # drafters were trained and evaluated with thinking off. The AngelSlim repo is
    # pinned because its Qwen3-4B sibling later switched to another layout.
    Target(key='qwen3_8b',
           target='Qwen/Qwen3-8B',
           target_revision='b968826d9c46dd6066d109eabc6255188de91218',
           eagle='AngelSlim/Qwen3-8B_eagle3',
           eagle_revision='9629dfce7a4a10564dd48d3e5485c3976095653c',
           dflash='z-lab/Qwen3-8B-DFlash-b16',
           dflash_revision='9b41424b7109f9c5413454f481b09a82b85333f4',
           stop_tokens=('<|im_end|>', '<|endoftext|>'), stop_ids=(151645, 151643),
           vocab=151936, hidden=4096, results_root='eagle3_search_qwen3_8b',
           # EAGLE's training code ignores the config's 1e6 and trains at 10000. Measured 2026-12-09: 10000
           # commits 2% to 7% more tokens per round at every tree size, on both Qwen3 targets.
           template_kwargs={'enable_thinking': False}, eagle_rope_theta=10000.0),
    # Added 2026-12-09 (card H31). The EAGLE-3 repo is pinned before its 2025-11-04 re-upload: that commit's
    # drafter has head_dim 80 = hidden/heads, which the official code can build; the later one has 128. The
    # target ties its output head to its embedding; eagle3_quantization.install unties them before quantizing.
    Target(key='qwen3_4b',
           target='Qwen/Qwen3-4B',
           target_revision='1cfa9a7208912126459214e8b04321603b3df60c',
           eagle='AngelSlim/Qwen3-4B_eagle3',
           eagle_revision='70a870b1c172b69a5f5fadc9145e725ff0f6f70d',
           dflash='z-lab/Qwen3-4B-DFlash-b16',
           dflash_revision='b74e3a329c4d963783143b1e970d95b002be72bd',
           stop_tokens=('<|im_end|>', '<|endoftext|>'), stop_ids=(151645, 151643),
           vocab=151936, hidden=2560, results_root='eagle3_search_qwen3_4b',
           template_kwargs={'enable_thinking': False}, eagle_rope_theta=10000.0),
)}


def get(key):
    if key not in TARGETS:
        raise ValueError(f'Unknown target {key!r}; known: {sorted(TARGETS)}')
    return TARGETS[key]


def by_repo(repo):
    """The entry whose verifier is ``repo`` (saved traces record the repo, not the key)."""
    found = [t for t in TARGETS.values() if t.target == repo]
    if len(found) != 1:
        raise ValueError(f'No single target entry for {repo!r}')
    return found[0]
