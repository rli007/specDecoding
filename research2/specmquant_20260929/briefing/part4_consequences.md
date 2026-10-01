## Part 4 — Consequences

### SD break-even

For mean committed output tokens τ, including a correction/bonus token where the algorithm emits one, speedup is `τ × T_AR / T_round`. Thus τ must exceed `T_round/T_AR`; any omitted control work raises the threshold. The saved [rounds.json](/Users/rli7/Desktop/specDecoding/research/specmquant_20260929/rounds.json), `break_even_committed_tokens`, gives:

| Saved scenario | BF16 threshold | NF4 threshold |
|---|---:|---:|
| Standard SD, k=6 | 2.092593 | 2.985956 |
| EAGLE-3, N=60 | 1.383095 | 2.504513 |

These are break-even requirements, **not measured acceptance**. The target-only reason they become harder is visible without analyzing drafters: N60/AR changes from `283.796921/260.986160 = 1.087402` to `154.386650/77.428558 = 1.993924`. The quantization gains are **3.37× for AR** (`260.986160/77.428558`) and **1.84× for N60 verification** (`283.796921/154.386650`). Source: `analysis.json` entries `target_bf16_n1/n60` and `target_nf4_n1/n60`, `total_ms`.

### Short pointers toward lower verification cost

All budgets below use the existing N60 schedule. They overlap and must not be added. They are estimates of removable work/service ceilings, not promised achieved speedups.

| Change | Data-based budget / practical implication | Compiler change? |
|---|---|---|
| Keep legally reusable V codes/scales, or fold conversion into a consuming attention tile | The standalone full-V-cache quantizer costs **3.130112 ms** across layers. That is the maximum saving from deleting its entire present span; required updates, scale maintenance and consumers still cost time. | Yes; graph/cache representation and fusion, with quantization-group equivalence checks. |
| Stream attention tiles through softmax and AV, avoiding full score materialization | QKᵀ writes and softmax reads **7,864,320 BF16 score bytes each per layer**. Eliminating those transfers removes **7.864320 ms of payload DRAM service** across 32 layers at 64 GB/s, before startup costs; elapsed saving can be smaller because of overlap. Softmax itself costs **12.172608 ms**, so faster reductions also have a material budget. | Yes; attention tiling, fusion, online normalization and legal quantization semantics. |
| Restrict attention to the live cache extent, with legal quantization blocks | A hypothetical halving of N60 softmax's extent would target about half its **12.172608 ms** span; halving cache conversion targets about half **3.130112 ms**. These proportional estimates omit fixed costs and retile effects; prefix-plus-candidate extent is not exactly 1024. | Yes for dynamic/live bounds or specialized shapes; preserve masks and scale groups. |
| Model and schedule fused tails as stages rather than reserving the MVU for the entire MU event | N7 reserves **120.860160 ms** in fused events, but deleting a reservation alone saves **zero** elapsed cycles. Dependent operations cannot run early; a real benefit requires independent work and available ports. No positive achieved latency estimate is identifiable from this export. | Yes; resource model, dependencies and generated schedule. |
| Remove unnecessary 256-lane padding or pack compatible 128-wide rows | The saved wider-lane control loses **8.859328 ms**; this is a recoverable-regression ceiling, not an extra saving from the 128-lane baseline. | Yes; masked lanes/layout/quantizer tiling, possibly hardware support. |
| Improve internal weight delivery/reuse for projection tiles | At fixed traffic, projection/head spans exceed their DRAM service by **52.974800 ms** at N60. Closing that entire gap would take total time to **101.411850 ms** (about **1.52×**); this is an optimistic category ceiling. The 66-cycle ingress is already overlapped with row processing by a max rule, so adding ordinary DRAM double buffering cannot remove it. | A compiler-only solution is **unproven**. It needs a demonstrably better legal mapping or exposed delivery capability; if 66 cycles is a physical throughput limit, hardware changes or amortization across independent requests are necessary. |

Sources: `O(target_nf4_n60).kernels[quantize_mx_default_9/softmax_fused].span` and score transfer `records.bytes`; folded per-category DRAM service in Part 2; `analysis.json` matched 128/256-lane `total_ms`. The 52.974800-ms budget sums `(kernel span − DRAM busy) × layer multiplier` only over FFN, attention projections and head.

The full fixed-traffic DRAM-service floor is **90.867386 ms**, versus **154.386650 ms** elapsed; the payload-only floor is **84.671819 ms** (`5,418,996,416 bytes / 64 GB/s`). Reaching either requires removing other limits and exposed dependencies, and the lower number additionally ignores access startup. Source: `A(target_nf4_n60).dram_busy_ms,dram_read_bytes,dram_write_bytes`. The saved bandwidth control still takes **136.578877 ms**, reinforcing that external bandwidth alone does not eliminate the projection floor.
