# How much of a round is attention walking empty cache slots?

Card: [H16](../../lab/cards/H16_attention_over_empty_cache_slots.md). The kill rule is not met: the 24-row pass is
11.65 ms shorter at 1,152 slots. The prediction was written for 1,088 slots, which the compiler refused for the
target; at 1,152 slots the 24-row and 1-row savings and the tokens/s gain fall inside its bands, while the
64-row saving (21.19 ms against 22 to 27) and the two-point row price (0.627 ms against 0.50 to 0.62) fall
just outside. This re-measures, on the calibrated compiler, the cache-span probe of the September 7 efficiency
audit (`docs/repo_efficiency_audit_2026-09-07.md`, family E19, history tier). Whether it is a method or a
correction to the cost model is a question for the compiler's author. An independent audit on 2026-12-01
changed the wording of this page.

## Question

Every price in CLAIMS.md is compiled for a 1,024-token prefix, and also for a cache of 2,048 slots. The
attention kernels (the softmax, the two attention matmuls, the per-pass re-quantization of cached values)
are built on the cache size. Half the slots are empty. What does a round cost when the cache is sized
close to what is filled?

## Answer

About 6% to 7% less per round. At 1,152 slots, the smallest size this compiler builds above the prefix, a
round costs 6.58% less, a plain step 5.91% less and a 24-row pass 7.14% less, so tokens per second rise 7.05%;
an extra tree row costs about 27% less (0.8465 to 0.6179 ms on a straight-line fit over 8, 24, 32 and 64 rows).
On NF4 at 32 GB/s only; other bases were not compiled.

| Cache slots (1,024-token prefix) | Plain step | 24-row pass | 64-row pass | Drafter pass | Extra row (24 to 64) | Baseline decoder | Speedup over plain |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2,048 (every number in CLAIMS.md) | 148.02 ms | 163.32 ms | 197.95 ms | 31.48 ms | 0.866 ms | 22.71 tokens/s | 3.362x |
| 1,280, compiled | 140.50 | 153.96 | 179.82 | 30.31 | 0.647 | 24.01 (+5.72%) | 3.374x |
| 1,152, compiled | 139.28 | 151.66 | 176.76 | 30.31 (at 1,280) | 0.627 | 24.32 (+7.05%) | 3.387x |
| filled length, straight line (illustrative: below what this compiler builds) | 138.02 | 150.65 | 175.26 | 30.31 (at 1,280) | 0.615 | 24.45 (+7.65%) | 3.375x |

The controls compiled today at 2,048 slots reproduce the saved prices exactly. The 24-row pass is 11.65 ms
shorter at 1,152 slots, the 64-row pass 21.19 ms, the plain step 8.74 ms. Tokens per second rise because
every pass gets cheaper; the speedup over plain decoding barely moves, because plain decoding walks the
same empty slots. On the 80-prompt yields 24 and 32 rows are a tie at the smaller caches: 24 rows is ahead
by 0.29% at 1,152 slots (23.87 tokens/s against 23.80; 22.72 at 64 rows), down from 1.01% at 2,048 slots, with
no interval.

**Where the rest of a round goes.** One baseline round is 194.80 ms. Its weights, target and drafter, would
stream in 147.96 ms at 32 GB/s, so the round runs 46.84 ms (24.05%) above an ideal weight stream: 33.61 ms
(17.25% of the round) in kernels that read no weights, and 13.23 ms by which the weight-reading kernels run
past their stream. By kernel class (target kernels inside the decoder layer scaled to 32 layers, as the
profiler extrapolates):

| Kernels, one round at 2,048 slots | Target | Drafter | Share of the round |
|---|---:|---:|---:|
| FFN projections | 96.99 ms | 12.88 ms | 56.40% |
| Attention projections and the drafter's feature fusion | 24.65 | 5.21 | 15.33% |
| Output head (streamed twice: once by each pass) | 8.83 | 8.73 | 9.01% |
| Attention matmuls (operand fills along the key axis) | 12.28 | 1.83 | 7.24% |
| Softmax | 9.85 | 1.04 | 5.59% |
| Re-quantization of the cached values, every pass | 6.11 | 0.96 | 3.63% |
| Norms and the rest | 4.62 | 0.84 | 2.80% |

The three kernel groups that walk the key axis are 32.07 ms, 16.46% of the round. At 1,152 slots they still
cost 16.58 ms of a 24-row pass. Three things in the saved reports say how they are charged, each a
question for the compiler's author rather than a result:

- The softmax is charged three passes over each row's scores at the DRAM byte rate: 12,576 cycles per row at
  32 GB/s for 131,072 bytes of scores, 3.07 times one pass. The cost model streams every vector-unit pass at
  `bytes_per_cycle = dram_bandwidth / frequency` (`voyager_compiler/hardware_config.py`), on chip or not.
  That is why it follows bandwidth and not precision (card H07).
- Each attention matmul runs 32 times per layer, once per query head, although Llama-3.1-8B has 8 key-value
  heads: four query heads fill the array with the same keys.
- The cached values of a layer (4,194,304 bytes) are read and re-quantized on every pass, though a block
  of 64 committed keys never changes. That comes from the repo's flat tree graph (next section);
  `docs/sphinx_hardware_parameters.md` records KIVI-style 2-bit cache storage for the chip, which neither
  graph models.

<!-- checks
148.02 = research/attention_slots_20261201/summary.json :: by_cache["2048"].plain_ms ~ 0.005
163.32 = research/attention_slots_20261201/summary.json :: by_cache["2048"].trees["24"].verify_ms ~ 0.005
197.95 = research/attention_slots_20261201/summary.json :: by_cache["2048"].trees["64"].verify_ms ~ 0.005
31.48 = research/attention_slots_20261201/summary.json :: by_cache["2048"].draft_ms ~ 0.005
0.866 = research/attention_slots_20261201/summary.json :: by_cache["2048"].ms_per_extra_row_24_to_64 ~ 0.0005
22.71 = research/attention_slots_20261201/summary.json :: by_cache["2048"].baseline_16_prompts.tokens_per_s ~ 0.005
3.362x = research/attention_slots_20261201/summary.json :: by_cache["2048"].baseline_16_prompts.speedup_over_plain
140.50 = research/attention_slots_20261201/summary.json :: by_cache["1280"].plain_ms ~ 0.005
153.96 = research/attention_slots_20261201/summary.json :: by_cache["1280"].trees["24"].verify_ms ~ 0.005
179.82 = research/attention_slots_20261201/summary.json :: by_cache["1280"].trees["64"].verify_ms ~ 0.005
30.31 = research/attention_slots_20261201/summary.json :: by_cache["1280"].draft_ms ~ 0.005
0.647 = research/attention_slots_20261201/summary.json :: by_cache["1280"].ms_per_extra_row_24_to_64 ~ 0.0006
24.01 = research/attention_slots_20261201/summary.json :: by_cache["1280"].baseline_16_prompts.tokens_per_s ~ 0.005
+5.72% = research/attention_slots_20261201/summary.json :: by_cache["1280"].tokens_per_s_gain_pct
3.374x = research/attention_slots_20261201/summary.json :: by_cache["1280"].baseline_16_prompts.speedup_over_plain
139.28 = research/attention_slots_20261201/summary.json :: by_cache["1152"].plain_ms ~ 0.006
151.66 = research/attention_slots_20261201/summary.json :: by_cache["1152"].trees["24"].verify_ms ~ 0.005
176.76 = research/attention_slots_20261201/summary.json :: by_cache["1152"].trees["64"].verify_ms ~ 0.005
0.627 = research/attention_slots_20261201/summary.json :: by_cache["1152"].ms_per_extra_row_24_to_64 ~ 0.0005
24.32 = research/attention_slots_20261201/summary.json :: by_cache["1152"].baseline_16_prompts.tokens_per_s ~ 0.006
+7.05% = research/attention_slots_20261201/summary.json :: by_cache["1152"].tokens_per_s_gain_pct
3.387x = research/attention_slots_20261201/summary.json :: by_cache["1152"].baseline_16_prompts.speedup_over_plain
138.02 = research/attention_slots_20261201/summary.json :: by_cache.filled.plain_ms ~ 0.005
150.65 = research/attention_slots_20261201/summary.json :: by_cache.filled.trees["24"].verify_ms ~ 0.005
175.26 = research/attention_slots_20261201/summary.json :: by_cache.filled.trees["64"].verify_ms ~ 0.005
0.615 = research/attention_slots_20261201/summary.json :: by_cache.filled.ms_per_extra_row_24_to_64 ~ 0.0005
24.45 = research/attention_slots_20261201/summary.json :: by_cache.filled.baseline_16_prompts.tokens_per_s ~ 0.005
+7.65% = research/attention_slots_20261201/summary.json :: by_cache.filled.tokens_per_s_gain_pct
3.375x = research/attention_slots_20261201/summary.json :: by_cache.filled.baseline_16_prompts.speedup_over_plain
11.65 = research/attention_slots_20261201/summary.json :: by_cache["1152"].verify_24_rows_saved_ms ~ 0.005
21.19 = research/attention_slots_20261201/summary.json :: by_cache["1152"].verify_64_rows_saved_ms ~ 0.005
8.74 = research/attention_slots_20261201/summary.json :: by_cache["1152"].plain_saved_ms ~ 0.005
23.87 = research/attention_slots_20261201/summary.json :: by_cache["1152"].trees["24"].tokens_per_s ~ 0.005
23.80 = research/attention_slots_20261201/summary.json :: by_cache["1152"].trees["32"].tokens_per_s ~ 0.005
22.72 = research/attention_slots_20261201/summary.json :: by_cache["1152"].trees["64"].tokens_per_s ~ 0.005
194.80 = research/attention_slots_20261201/summary.json :: one_round_at_2048_slots.round_ms ~ 0.005
33.61 = research/attention_slots_20261201/summary.json :: one_round_at_2048_slots.time_in_other_kernels_ms ~ 0.005
17.25% = research/attention_slots_20261201/summary.json :: one_round_at_2048_slots.time_in_other_kernels_pct
13.23 = research/attention_slots_20261201/summary.json :: one_round_at_2048_slots.weight_kernels_above_their_stream_ms ~ 0.005
6.58% = research/attention_slots_20261201/summary.json :: by_cache["1152"].reduction_pct.round
5.91% = research/attention_slots_20261201/summary.json :: by_cache["1152"].reduction_pct.plain_step
7.14% = research/attention_slots_20261201/summary.json :: by_cache["1152"].reduction_pct.verify_24_rows
0.8465 = research/attention_slots_20261201/summary.json :: by_cache["2048"].ms_per_extra_row_fit_8_24_32_64
0.6179 = research/attention_slots_20261201/summary.json :: by_cache["1152"].ms_per_extra_row_fit_8_24_32_64
27% = research/attention_slots_20261201/summary.json :: by_cache["1152"].reduction_pct.row_price_fit ~ 0.5
0.29% = research/attention_slots_20261201/summary.json :: by_cache["1152"].rows_24_over_32_tokens_per_s_pct
1.01% = research/attention_slots_20261201/summary.json :: by_cache["2048"].rows_24_over_32_tokens_per_s_pct
147.96 = research/attention_slots_20261201/summary.json :: one_round_at_2048_slots.weight_stream_ms ~ 0.005
46.84 = research/attention_slots_20261201/summary.json :: one_round_at_2048_slots.above_weight_stream_ms
24.05% = research/attention_slots_20261201/summary.json :: one_round_at_2048_slots.above_weight_stream_pct
96.99 = research/attention_slots_20261201/anatomy.csv :: where kernels=FFN projections -> target_ms ~ 0.005
12.88 = research/attention_slots_20261201/anatomy.csv :: where kernels=FFN projections -> drafter_ms ~ 0.005
56.40% = research/attention_slots_20261201/anatomy.csv :: where kernels=FFN projections -> share_of_round_pct
24.65 = research/attention_slots_20261201/anatomy.csv :: where kernels=attention projections and feature fusion -> target_ms ~ 0.005
5.21 = research/attention_slots_20261201/anatomy.csv :: where kernels=attention projections and feature fusion -> drafter_ms ~ 0.005
15.33% = research/attention_slots_20261201/anatomy.csv :: where kernels=attention projections and feature fusion -> share_of_round_pct
8.83 = research/attention_slots_20261201/anatomy.csv :: where kernels=output head -> target_ms ~ 0.005
8.73 = research/attention_slots_20261201/anatomy.csv :: where kernels=output head -> drafter_ms ~ 0.005
9.01% = research/attention_slots_20261201/anatomy.csv :: where kernels=output head -> share_of_round_pct
12.28 = research/attention_slots_20261201/anatomy.csv :: where kernels=attention matmuls -> target_ms ~ 0.005
1.83 = research/attention_slots_20261201/anatomy.csv :: where kernels=attention matmuls -> drafter_ms ~ 0.005
7.24% = research/attention_slots_20261201/anatomy.csv :: where kernels=attention matmuls -> share_of_round_pct
9.85 = research/attention_slots_20261201/anatomy.csv :: where kernels=softmax -> target_ms ~ 0.005
1.04 = research/attention_slots_20261201/anatomy.csv :: where kernels=softmax -> drafter_ms ~ 0.005
5.59% = research/attention_slots_20261201/anatomy.csv :: where kernels=softmax -> share_of_round_pct
4.62 = research/attention_slots_20261201/anatomy.csv :: where kernels=norms and the rest -> target_ms ~ 0.005
0.84 = research/attention_slots_20261201/anatomy.csv :: where kernels=norms and the rest -> drafter_ms ~ 0.005
2.80% = research/attention_slots_20261201/anatomy.csv :: where kernels=norms and the rest -> share_of_round_pct
6.11 = research/attention_slots_20261201/anatomy.csv :: where kernels=value re-quantization -> target_ms ~ 0.005
0.96 = research/attention_slots_20261201/anatomy.csv :: where kernels=value re-quantization -> drafter_ms ~ 0.005
3.63% = research/attention_slots_20261201/anatomy.csv :: where kernels=value re-quantization -> share_of_round_pct
32.07 = research/attention_slots_20261201/summary.json :: one_round_at_2048_slots.key_axis_kernels_ms ~ 0.005
16.46% = research/attention_slots_20261201/summary.json :: one_round_at_2048_slots.key_axis_kernels_pct
16.58 = research/attention_slots_20261201/summary.json :: key_axis_ms_left_per_24_row_pass_at_smallest_cache ~ 0.005
12,576 = research/fig2_sphinx_calibrated_20261103/runs/target_nf4_n24_bw32/operations.json :: kernels[kernel=softmax_fused].analytic_per_iteration
4,194,304 = research/fig2_sphinx_calibrated_20261103/runs/target_nf4_n24_bw32/operations.json :: kernels[kernel=quantize_mx_default_9].read_bytes
-->

"131,072 bytes" is the softmax's 3,145,728 bytes read at 24 rows divided by 24; "3.07 times" is 12,576 cycles
against the 4,096 cycles that 131,072 bytes take at 32 bytes per cycle; "32 times per layer" is the trip
count of both matmul kernels in the same report.

## The compiler's own split cache does not remove the value-cache sweep for trees

The per-pass re-encoding of the whole value cache (191,000 cycles per layer) comes from how this repo builds
its priced graph: `profile_target.py` re-exports the step as a tree graph over a flat cache ("No cache split on
this graph (September setting)"). The compiler's own decode and verification graph (`build_decode` in
`scratch/voyager-compiler-main/test/utils/models/llama.py`) splits each cache into completed chunks, stored
quantized when a chunk fills, and a full-precision residual for the chunk being filled. Three more compiles
(`split_cache.py`) built that split graph with everything else unchanged (same shapes, quantizer, hardware,
2,048 slots, residual window 256).

| Rows in the pass | Flat graph (every CLAIMS.md price) | Compiler's split graph | Split minus flat |
|---:|---:|---:|---:|
| 1 | 148.02 ms | 147.47 ms | -0.54 ms |
| 24 | 163.32 ms | 179.02 ms | +15.70 ms |
| 64 | 197.95 ms | 247.10 ms | +49.15 ms |

The sweep does disappear from the split graph, at every row count. At one row the residual chunk's own two
attention products (72,576 cycles each per layer) nearly replace it. At 24 and 64 rows the split graph adds
kernels that grow with rows: it merges the residual chunk's scores into the full 2,048-slot score rows (an
index copy of 209,360 cycles per layer at 24 rows, a multiply of 201,380) and re-quantizes the whole score
tensor in a separate pass (144,424). So for tree verification the flat graph is the cheaper of the two
exports, and the reference prices are not inflated by the choice. What neither export has is a sealed-block
design without the merge: the sweep's 7.07 ms per round (`anatomy.csv`, value re-quantization) is the most it
could return, the ceiling an idea-panel critic also computed (+3.6%).

<!-- checks
191,000 = research/attention_slots_20261201/split.csv :: where rows=24 -> flat_value_cache_sweep_cycles
148.02 = research/attention_slots_20261201/split.csv :: where rows=1 -> flat_pass_ms ~ 0.005
147.47 = research/attention_slots_20261201/split.csv :: where rows=1 -> split_pass_ms ~ 0.005
-0.54 = research/attention_slots_20261201/split.csv :: where rows=1 -> split_minus_flat_ms ~ 0.005
163.32 = research/attention_slots_20261201/split.csv :: where rows=24 -> flat_pass_ms ~ 0.005
179.02 = research/attention_slots_20261201/split.csv :: where rows=24 -> split_pass_ms ~ 0.005
+15.70 = research/attention_slots_20261201/split.csv :: where rows=24 -> split_minus_flat_ms ~ 0.005
197.95 = research/attention_slots_20261201/split.csv :: where rows=64 -> flat_pass_ms ~ 0.005
247.10 = research/attention_slots_20261201/split.csv :: where rows=64 -> split_pass_ms ~ 0.005
+49.15 = research/attention_slots_20261201/split.csv :: where rows=64 -> split_minus_flat_ms ~ 0.005
72,576 = research/attention_slots_20261201/split.json :: by_rows["1"].split_only_kernels.matmul_3_fused
209,360 = research/attention_slots_20261201/split.json :: by_rows["24"].split_only_kernels.index_copy_default
201,380 = research/attention_slots_20261201/split.json :: by_rows["24"].split_only_kernels.mul_8_fused
144,424 = research/attention_slots_20261201/split.json :: by_rows["24"].split_only_kernels.quantize_mx_default_4
7.07 = research/attention_slots_20261201/anatomy.csv :: where kernels=value re-quantization -> round_ms ~ 0.005
-->

## Basis

Llama-3.1-8B-Instruct layer shapes with seeded random weights (cost only, no prompts), NF4 weights and INT6
activations, 32 GB/s, 64x64 array, 128-lane vector unit, 2 MiB scratchpad, 1 GHz, 1,024-token prefix,
Voyager `db08440`, one decoder layer compiled and scaled by 32. Each compile repeats the command of a saved
run in `research/fig2_sphinx_calibrated_20261103` and changes only `--cache-slots` (and the residual window
the compiler needs for that size). Tokens per round: 4.4247 for the baseline row (16 prompts, CLAIMS.md A5)
and the saved 80-prompt yields by tree size for the tree comparison. Evidence tier: projection; the
smaller caches are **hypothetical** until the compiler's author says what the chip does.

## Limits

- **Method or correction?** If the chip already walks only the filled slots, this is a correction: on NF4
  at 32 GB/s the times at 2,048 slots are high by 3.73% (drafter pass) to 10.70% (64-row pass) at this
  prefix and the row price by about 27%. If the chip has static shapes, bounding the loops is a schedule
  change to propose (the September audit suggested spans chosen from context buckets). The compiles cannot
  tell which. Only DFlash + DDTree was re-priced.
- NF4 at 64 GB/s, BF16 and INT8 were not compiled (lab/PROTOCOL.md section 3 asks for NF4 at 64 GB/s when
  verification cost moves). Above balance the key-axis share of the plain step is larger than that of the
  24-row pass, so the speedup over plain may fall there.
- The filled-length row is a straight line below the smallest cache this compiler builds above the prefix.
  The one compile at such a size (the drafter at 1,088 slots) shows the compiler padding the softmax to
  1,152 slots, un-fusing it and adding pad and slice kernels, so the row is illustrative: no ranking or
  saving is taken from it.
- The compiler refused 1,088 slots for the target (it sizes the cache in whole windows above the prefix),
  so the filled length is a straight line through 2,048, 1,280 and 1,152 slots, not a compile.
- The drafter was compiled at 2,048, 1,280 and 1,088 slots. Its 1,088-slot compile came out slower than its
  1,280-slot one (31.10 ms against 30.31) because the compiler pads that length to 1,152 slots (ten pad and
  fifteen slice kernels, the softmax no longer fused), so it is not used and the two smallest rows price the
  drafter at 1,280 slots.
- The three charging facts at the end of the Answer are read from kernel reports and the compiler's source,
  not from the chip. The cache format of the chip (KIVI-style 2-bit storage in its documentation) is not
  modeled by any compile here.
- One prefix length. The key-axis share grows with context, so the effect is larger at longer prefixes
  and was not compiled there.

<!-- checks
3.73% = research/attention_slots_20261201/summary.json :: by_cache["1152"].reduction_pct.drafter_pass
10.70% = research/attention_slots_20261201/summary.json :: by_cache["1152"].reduction_pct.verify_64_rows
-->
- Random weights and the compiler's chain layout for tree attention, as in every saved compile. The split
  graph is causal by construction; the flat graph's chain control prices the same as a tree.
- The split graph is the compiler's test export, not a design for trees; a sealed-block design without the
  score merge was not compiled.

<!-- checks
31.10 = research/attention_slots_20261201/summary.json :: drafter_pass_ms_by_cache["1088"] ~ 0.005
30.31 = research/attention_slots_20261201/summary.json :: drafter_pass_ms_by_cache["1280"] ~ 0.005
-->

## Reproduce

```bash
OMP_NUM_THREADS=1 python research/attention_slots_20261201/compile.py      # 17 compiles, one at a time, about a minute each
python research/attention_slots_20261201/price_slots.py
OMP_NUM_THREADS=1 python research/attention_slots_20261201/split_cache.py   # 3 compiles of the compiler's split-cache graph; writes split.csv, split.json
```

Needs the compiler worktree at `scratch/voyager-compiler-main`. Compiles that already have a `summary.json`
under `runs/` are skipped. Ten folders under `runs/` (the target at 1,088 slots) hold only the log of a refused attempt.
