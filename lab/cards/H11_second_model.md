---
id: H11
title: Does the balance rule and the method ranking hold on a second target model?
idea: Try newer models (Qwen3)
proposed_by: owner
so_far: Done on Qwen3: see H31
cost: None, unless a third family is wanted
thread: generality
serves: second-model
status: idea
rank: 11
updated: 2026-12-01
---

Qwen3-8B is wired into the EAGLE-3, DFlash and vLLM tools (`tools/sd_targets.py`) and has never been run
(CLAIMS.md B7). Needs cost tables for the new model (compiles) and acceptance runs (Modal). Frame it when a
method exists that is worth checking twice.

- 2026-12-09: [H31](H31_balance_rule_across_hardware.md) compiled Qwen3-8B and Qwen3-4B costs. What is left here is acceptance (Modal). Measured the same day: CLAIMS.md A18. This card is answered unless a third model family is wanted.
