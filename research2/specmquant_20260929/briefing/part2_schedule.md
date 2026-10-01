## Part 2 — The schedule, kernel by kernel

### 2.1 Read the trace in execution order

The saved probe contains setup, one decoder layer, then final normalization and vocabulary projection. All events inside the decoder block repeat across the target's layers in the full-model estimate. A kernel here is a scheduled group of transfers and compute calls; it can include many chunk iterations. Its `span` includes overlap, so do not add compute and DRAM service to it.

The following table gives **every NF4 N7 kernel in time order**, including setup so no time disappears. `L` repeats across layers; `once` does not. Short names drop `model_model_layers_0_` or `model_model_`; `lm_head` denotes `model_lm_head`.

Sources for every cell: `O(target_nf4_n7).kernels[]:{start,end,span,bound,trip_count,walked,skipped,period,repeats}`; folded `records[]:{resource,start,end,bytes,is_read,category}` plus `skips[]:{template,repeats,shift}`; `operations[]:{ideal_cycles,count,total_compute_cycles,units}`. Utilization below is Σ(ideal×count)/Σ(compute cycles) for the kernel's compute calls; a dash means no compute call. Per-op values, including fused/bare distinctions, are retained in [the detailed kernel tables](part2_all_kernels.md).

Traffic columns are exact **recorded role labels**: W = `weight`, A = `activation`, K = `kv`; entries are read/write bytes, including scales. They are not perfect semantic classifications. For example, the input norm's 65,536 weight-labeled read bytes comprise 57,344 bytes of embedding-derived hidden state plus 8,192 bytes of norm weights; the O projection's weight-labeled bytes include its 57,344-byte residual input. `reporting/interpret.py:191–228` follows a tensor to its root and calls any non-cache `get_attr` a weight. That also explains “weight writes” on setup copies. **Do not interpret those as modifying model parameters.**

| # | Kernel | Scope | What it moves / computes | Unit | Span cycles | Bound | Util. | W read/write B | A read/write B | K read/write B | Loop trips (walked+folded) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | copy_ | once | position/state scalar copy; exact semantic root not exported | DRAM only | 202 | unclassified | — | 0/8 | 8/0 | 0/0 | none |
| 2 | embedding | once | token IDs → BF16 hidden vectors; selected embedding rows | DRAM only | 2,093 | unclassified | — | 57,344/57,344 | 56/0 | 0/0 | none |
| 3 | to_2 | once | position dtype conversion, represented as a transfer | DRAM only | 202 | unclassified | — | 0/0 | 28/28 | 0/0 | none |
| 4 | pad_default | once | pad position work to the mapped physical shape | DRAM only | 457 | unclassified | — | 0/0 | 28/16,384 | 0/0 | none |
| 5 | matmul | once | rotary phase construction, FP32 operands; MU even in N1 | MU | 1,362 | unclassified | 11.64% | 16,384/0 | 16,384/16,384 | 0/0 | 2 (2+0) |
| 6 | slice_tensor | once | crop padded rotary phase | DRAM only | 256 | unclassified | — | 0/0 | 1,792/1,792 | 0/0 | none |
| 7 | transpose | once | rotary phase layout copy | DRAM only | 256 | unclassified | — | 0/0 | 1,792/1,792 | 0/0 | none |
| 8 | cat | once | concatenate phase halves | DRAM only | 284 | unclassified | — | 0/0 | 1,792/3,584 | 0/0 | none |
| 9 | cos | once | cosine phase values | MVU | 432 | unclassified | 5.83% | 0/0 | 3,584/3,584 | 0/0 | 1 (1+0) |
| 10 | mul | once | scale cosine values | MVU | 432 | unclassified | 5.83% | 0/0 | 3,584/3,584 | 0/0 | 1 (1+0) |
| 11 | sin | once | sine phase values | MVU | 432 | unclassified | 5.83% | 0/0 | 3,584/3,584 | 0/0 | 1 (1+0) |
| 12 | mul_1 | once | scale sine values | MVU | 432 | unclassified | 5.83% | 0/0 | 3,584/3,584 | 0/0 | 1 (1+0) |
| 13 | to_5 | once | cast cosine values to BF16 | DRAM only | 256 | unclassified | — | 0/0 | 1,792/1,792 | 0/0 | none |
| 14 | to_6 | once | cast sine values to BF16 | DRAM only | 256 | unclassified | — | 0/0 | 1,792/1,792 | 0/0 | none |
| 15 | input_layernorm_fused | L | normalize hidden state; norm weight; emit NF4 activations + scales | MVU | 5,495 | unclassified | 5.83% | 65,536/0 | 0/14,784 | 0/0 | 1 (1+0) |
| 16 | self_attn_q_proj_fused | L | NF4 Q weights + scales, NF4 input + scales; BF16 Q output/layout tail | MU+MVU | 275,511 | compute | 10.60% | 8,650,752/0 | 14,784/57,344 | 0/0 | 32 (10+22) |
| 17 | self_attn_k_proj_fused | L | NF4 K weights + scales; reduction split, BF16 K output | MU+MVU | 69,564 | compute | 10.58% | 2,162,688/0 | 14,784/14,336 | 0/0 | 32 (10+22) |
| 18 | self_attn_v_proj_fused | L | NF4 V weights + scales; reduction split, BF16 V output | MU+MVU | 69,564 | compute | 10.58% | 2,162,688/0 | 14,784/14,336 | 0/0 | 32 (10+22) |
| 19 | slice_1 | L | Q first half for rotary rotation | DRAM only | 1,096 | unclassified | — | 0/0 | 28,672/28,672 | 0/0 | none |
| 20 | slice_2 | L | Q second half for rotary rotation | DRAM only | 1,096 | unclassified | — | 0/0 | 28,672/28,672 | 0/0 | none |
| 21 | neg | L | negate one Q half | MVU | 1,296 | unclassified | 19.44% | 0/0 | 28,672/28,672 | 0/0 | 2 (2+0) |
| 22 | cat_1 | L | join Q halves in rotated order | DRAM only | 2,092 | unclassified | — | 0/0 | 57,344/57,344 | 0/0 | none |
| 23 | mul_5 | L | multiply rotated Q by sine | MVU | 2,320 | unclassified | 21.88% | 0/0 | 59,136/57,344 | 0/0 | 2 (2+0) |
| 24 | mul_4_fused | L | combine Q rotary terms; emit INT6 Q + scales | MVU | 3,204 | unclassified | 21.88% | 0/0 | 116,480/21,952 | 0/0 | 2 (2+0) |
| 25 | slice_3 | L | K first half for rotary rotation | DRAM only | 424 | unclassified | — | 0/0 | 7,168/7,168 | 0/0 | none |
| 26 | slice_4 | L | K second half for rotary rotation | DRAM only | 424 | unclassified | — | 0/0 | 7,168/7,168 | 0/0 | none |
| 27 | neg_1 | L | negate one K half | MVU | 600 | unclassified | 15.91% | 0/0 | 7,168/7,168 | 0/0 | 1 (1+0) |
| 28 | cat_2 | L | join K halves in rotated order | DRAM only | 748 | unclassified | — | 0/0 | 14,336/14,336 | 0/0 | none |
| 29 | mul_7 | L | multiply rotated K by sine | MVU | 976 | unclassified | 15.91% | 0/0 | 16,128/14,336 | 0/0 | 2 (2+0) |
| 30 | add_3 | L | cache slot/index arithmetic | MVU | 282 | unclassified | 1.25% | 56/0 | 0/56 | 0/0 | 1 (1+0) |
| 31 | mul_6_fused | L | combine K rotary terms; emit INT6 K + scales | MVU | 1,350 | unclassified | 19.44% | 0/0 | 30,464/5,488 | 0/0 | 1 (1+0) |
| 32 | index_copy__default | L | write new K codes (INT6-sized) | DRAM only | 469 | unclassified | — | 0/0 | 5,432/0 | 0/5,376 | none |
| 33 | index_copy__default_1 | L | write corresponding K scales | DRAM only | 305 | unclassified | — | 0/0 | 168/0 | 0/112 | none |
| 34 | index_copy__1 | L | write new BF16 V vectors | DRAM only | 749 | unclassified | — | 0/0 | 14,392/0 | 0/14,336 | none |
| 35 | quantize_mx_default_9 | L | read full BF16 V cache; emit INT6 values + scales | MVU | 97,816 | dma | 24.62% | 0/0 | 0/1,605,632 | 4,194,304/0 | 16 (10+6) |
| 36 | matmul_mx_default_fused | L | QKᵀ, then score scaling/mask tail; BF16 scores | MU+MVU | 145,636 | unclassified | 10.17% | 0/0 | 50,624/917,504 | 1,605,632/0 | 32 (32+0) |
| 37 | softmax_fused | L | normalize scores; emit INT6 probabilities + scales | MVU | 47,322 | unclassified | 8.05% | 0/0 | 917,504/351,232 | 0/0 | 8 (8+0) |
| 38 | matmul_mx_default_1_fused | L | probabilities × V; emit NF4 attention output + scales | MU+MVU | 145,132 | unclassified | 10.15% | 0/0 | 1,956,864/14,784 | 0/0 | 32 (32+0) |
| 39 | self_attn_o_proj_fused | L | NF4 O weights + scales; output plus residual tail | MU+MVU | 275,639 | compute | 10.60% | 8,708,096/0 | 14,784/57,344 | 0/0 | 32 (10+22) |
| 40 | post_attention_layernorm_fused | L | normalize residual state; emit NF4 + scales | MVU | 5,495 | unclassified | 5.83% | 8,192/0 | 57,344/14,784 | 0/0 | 1 (1+0) |
| 41 | mlp_gate_proj_fused | L | NF4 gate weights + scales; BF16 SiLU gate | MU+MVU | 955,635 | compute | 10.60% | 30,277,632/0 | 14,784/200,704 | 0/0 | 56 (10+46) |
| 42 | mlp_up_proj_fused | L | NF4 up weights + scales; multiply by gate and quantize output | MU+MVU | 955,850 | compute | 10.60% | 30,277,632/0 | 215,488/51,744 | 0/0 | 56 (10+46) |
| 43 | mlp_down_proj_fused | L | NF4 down weights + scales; reduction and residual output | MU+MVU | 957,255 | compute | 10.60% | 30,277,632/0 | 109,088/57,344 | 0/0 | 56 (10+46) |
| 44 | norm_fused | once | final norm; emit INT6 head input + scales | MVU | 5,607 | unclassified | 5.83% | 8,192/0 | 57,344/21,952 | 0/0 | 1 (1+0) |
| 45 | lm_head | once | NF4 vocabulary weights + scales; INT6 input, BF16 logits | MU | 8,478,829 | compute | 10.61% | 270,876,672/0 | 21,952/1,795,584 | 0/0 | 334 (10+324) |

A folded loop does not omit work from the totals. For gate, `trip_count=56`, `walked=10`, `skipped=46`, `period=2`, `repeats=23`: the omitted work is 23 copies of a two-iteration template. Its period is 33,800 cycles with 33,800 compute-service cycles and 17,608 DRAM-service cycles. The visible bars alone would miss most of this kernel. Source: `O(target_nf4_n7).kernels[gate]` and the matching `skips[]`.

For traffic semantics, the linears' weights are NF4 payload plus one-byte microscaling metadata per 64 weights. One gate/up/down projection reads **29,360,128 payload + 917,504 scale = 30,277,632 weight bytes**. Q reads **8,388,608+262,144**, K and V each **2,097,152+65,536**; the head reads **262,668,288+8,208,384**. These sums come from the distinct recurring load `records[].bytes`, expanded with folds. The O projection adds a residual-root read to its weight-labeled total. Activation scales similarly contribute 448 bytes beside a 14,336-byte NF4 input at N7. Thus “4-bit weights” do not mean precisely one quarter of BF16 DRAM bytes.

### Exact N7 loop-summary fields

Source: `O(target_nf4_n7).kernels[].{trip_count,walked,skipped,period,repeats,period_cycles}`. The trip/walk counts summarize the main loop; repeats sum saved fold groups and need not multiply the displayed period to the total skipped count when nested loop summaries differ. Zero repeats means all work is represented by walked records, not that the kernel runs zero times.

| Kernel | Trips | Walked | Skipped iterations | Period iterations | Folded periods | Cycles/period |
| --- | --- | --- | --- | --- | --- | --- |
| matmul | 2 | 2 | 0 | 0 | 0 | 0 |
| cos | 1 | 1 | 0 | 0 | 0 | 0 |
| mul | 1 | 1 | 0 | 0 | 0 | 0 |
| sin | 1 | 1 | 0 | 0 | 0 | 0 |
| mul_1 | 1 | 1 | 0 | 0 | 0 | 0 |
| input_layernorm_fused | 1 | 1 | 0 | 0 | 0 | 0 |
| self_attn_q_proj_fused | 32 | 10 | 22 | 2 | 11 | 16908 |
| self_attn_k_proj_fused | 32 | 10 | 22 | 2 | 11 | 4236 |
| self_attn_v_proj_fused | 32 | 10 | 22 | 2 | 11 | 4236 |
| neg | 2 | 2 | 0 | 0 | 0 | 0 |
| mul_5 | 2 | 2 | 0 | 0 | 0 | 0 |
| mul_4_fused | 2 | 2 | 0 | 0 | 0 | 0 |
| neg_1 | 1 | 1 | 0 | 0 | 0 | 0 |
| mul_7 | 2 | 2 | 0 | 0 | 0 | 0 |
| add_3 | 1 | 1 | 0 | 0 | 0 | 0 |
| mul_6_fused | 1 | 1 | 0 | 0 | 0 | 0 |
| quantize_mx_default_9 | 16 | 10 | 6 | 2 | 3 | 11928 |
| matmul_mx_default_fused | 32 | 32 | 0 | 0 | 0 | 0 |
| softmax_fused | 8 | 8 | 0 | 0 | 0 | 0 |
| matmul_mx_default_1_fused | 32 | 32 | 0 | 0 | 0 | 0 |
| self_attn_o_proj_fused | 32 | 10 | 22 | 2 | 11 | 16908 |
| post_attention_layernorm_fused | 1 | 1 | 0 | 0 | 0 | 0 |
| mlp_gate_proj_fused | 56 | 10 | 46 | 2 | 23 | 33800 |
| mlp_up_proj_fused | 56 | 10 | 46 | 2 | 23 | 33800 |
| mlp_down_proj_fused | 56 | 10 | 46 | 2 | 23 | 33800 |
| norm_fused | 1 | 1 | 0 | 0 | 0 | 0 |
| lm_head | 334 | 10 | 324 | 2 | 162 | 50690 |

### 2.2 The three-way comparison that explains the gap

The kernel names and fusions differ between precisions. The following uses semantic matches; each time is a **single layer/kernel span in microseconds**, except the head which runs once. Source: the named runs' `kernels[].span / 1000`. The comparison includes the dominant compute changes and the vector/cache work that does not share the same speedup.

| Kernel | NF4 N1 µs | NF4 N7 µs | BF16 N7 µs |
| --- | --- | --- | --- |
| Q projection | 148.477 | 275.511 | 544.238 |
| K projection | 40.513 | 69.564 | 139.790 |
| V projection | 40.513 | 69.564 | 139.790 |
| O projection | 150.205 | 275.639 | 545.334 |
| Gate | 498.717 | 955.635 | 1894.690 |
| Up | 509.990 | 955.850 | 1898.014 |
| Down | 504.368 | 957.255 | 1892.507 |
| QKᵀ | 136.987 | 145.636 | 191.142 |
| Softmax | 7.920 | 47.322 | 48.072 |
| AV | 136.883 | 145.132 | 184.044 |
| V-cache quantization | 97.816 | 97.816 | absent |
| Final norm | 1.473 | 5.607 | 6.060 |
| Head | 4395.153 | 8478.829 | 16850.731 |

**NF4 N1:** projection weights fit the MVU feed rate closely, so DRAM is usually slightly slower than compute. Gate's recurring service is **8,756 cycles**, not just 8,648: it includes the 108-cycle previous-output store. Its compute needs 8,256, leaving a **500-cycle MVU gap** per steady iteration. The first chunk has no previous store, and the last chunk has no next load. Source: `O(target_nf4_n1).kernels[gate].{period_cycles,compute_per_period,dram_per_period}` and gate `records`.

**NF4 N7:** the same gate payload and scales are transferred, but the MU invocation needs 16,900 cycles. Its output grows to 3,584 bytes, so the recurring DRAM service is **8,804 cycles** (8,648+156). Compute now exceeds DRAM by **8,096 cycles**. Those are DRAM-idle cycles, not arithmetic instructions. At whole-kernel scale: span 955,635; compute 946,400; DRAM 493,455 cycles. The MVU is reserved together with the MU throughout fused gate work. Source: `O(target_nf4_n7).records`, fold expansion; `kernels[gate]`.

**BF16 N7:** the selected chunk is smaller in weights and splits the reduction: `[1,7,128] × [128,2048]`, **224 chunks**. Each chunk has 262,144 BF16 weights / 524,288 bytes, so its weight load is **8,292 cycles**, input load **128**, and MU charge **4,262**. Typical reduction steps therefore leave the MU waiting **4,158 cycles** (8,420−4,262); boundaries additionally finish SiLU and store output. NF4's compute chunk contains four times as many weights, so directly comparing 16,900 with 4,262 without chunk counts is misleading. Across the gate kernel the BF16 MU service is **954,688 cycles**, close to NF4's 946,400; BF16 whole span is **1,894,690**, versus NF4 955,635. Source: `O(target_bf16_n7).operations[gate variants]`, counts 7+210+7 and `total_compute_cycles`; gate records and `kernels.span`.

The difference between N1 and N7 at NF4 is therefore mainly a dispatch/internal-feed transition. At BF16 the higher DRAM demand hides much of the MU service. This explains why BF16 N7 can even be slightly faster than BF16 N1: the matrix path reduces attention/vector service enough to offset small projection changes. It is not evidence that doing more arithmetic is inherently faster.

### 2.3 Attention, softmax, quantization, and layout from first principles

**QKᵀ asks how strongly each new query matches every cached key.** Each of the target's query heads forms an N×2048 score matrix from N×128 queries and 128×2048 keys. There are 32 query heads and 8 KV heads; grouped-query attention lets four query heads share a KV head. The saved schedule processes all 2048 allocated slots, even though the prefix is 1024. The mask changes allowed values, not this dense work extent. Sources: `summary.json:{context,cache_slots}` and `operations[matmul_mx_default_fused].detail`; configuration in `target_nf4_n7.log`.

**AV mixes the values using those scores after softmax.** Its dimensions reverse the reduction: N×2048 probabilities times 2048×128 values. Both products have the same logical MAC count, but different layouts, reuse, bank streams, scales, and tail operands. Thus equal FLOPs need not imply identical spans. At NF4 N7, QKᵀ is 145,636 cycles and AV 145,132. Their compute services are 140,992 and 141,216 respectively; DRAM service is 51,556 and 45,248. Both are compute-service-dominated by inspection, but both have **blank printed bounds**, because no qualifying folded steady period was exported for these head loops. Source: each kernel's `records` expanded and `kernels.bound`.

At NF4 N1 both products use the MVU. Their INT6 lane group is `128×6/8=96` bytes, which the vector formula rounds to **two** 64-byte/cycle fetches. This discrete ceiling is another reason precision scaling is not smooth. At N7 the MU has sparse row use (around 10% useful/charged cycles), while at N60 most rows fit the same ingestion plateau. The score output traffic nevertheless increases with N, and eventually exposes more transfers.

**Softmax has a different scaling law.** It must normalize all score entries, involving reductions over each row. The source assigns it three full data passes and 64 launch cycles per pass (`tiling/cost.py:40–49,140–148`). NF4 does not change its BF16 input: 128 lanes × 2 bytes requires four feed cycles per lane group, times three passes. At N7, a tile has 57,344 elements and ideal 448 cycles; its charge is `448×12+192=5568`, repeated 8 times = **44,544 compute cycles**, in a **47,322-cycle span**. Output probabilities are quantized by the fused tail: **351,232 bytes**, versus **917,504 BF16 input bytes**. At N60 its span is **380,394 cycles/layer**, or **12.172608 ms across the target**. This grows even while projection time is nearly flat. Source: NF4 N7/N60 softmax `operations.{detail,ideal_cycles,count,total_compute_cycles}`; `kernels.{span,read_bytes,write_bytes}`.

**The large standalone quantizer is V-cache conversion.** It reads **4,194,304 BF16 bytes** and writes **1,605,632 INT6+scale bytes**, in **16 invocations**. Each invocation has **131,072 elements**, ideal **1024** cycles, and charge `4×1024+64=4160`. Total compute service **66,560**, DRAM service **95,424**, span **97,816 cycles/layer**. It is explicitly `dma`-bound, and its span is unchanged at N1, N7 and N60 because the cache allocation is unchanged. Across 32 layers it costs **3.130112 ms**, overwhelmingly the baseline quantize/layout/cache category. Source: respective `operations[quantize_mx_default_9]`, `records`, and `kernels`.

The quantizer's output decomposition is **1,572,864 packed value bytes + 32,768 scale bytes**, observed as distinct store events. Unlike a linear weight, this is data-dependent working state. Avoiding its repeated full-cache read may help, but only if changing where scales are formed preserves the intended quantized computation.

**The cache representation is more subtle than the profile prose suggests.** NF4 N7 writes **5,376 bytes of K codes and 112 bytes of K scales**, plus **14,336 bytes of BF16 V**. The QKᵀ read is **1,605,632 KV-labeled bytes**, while V is read in BF16 by the quantizer. These sizes and the code's quantization-folding pass support a packed K cache path and a BF16 V cache path. The blanket statement “persistent KV is BF16” in `profile_report.md` describes the starting export too broadly for the transformed schedule. `transform/quant_folding.py:10–13` explicitly folds quantization into a KV-cache write. The missing transformed graph prevents assigning every original storage alias, so the briefing relies on the observed transferred representations, not that blanket label.

**Layout/cache kernels do real transfers even without multiplications.** `slice`, `cat`, `transpose`, and `index_copy` produce the arrangement the next operation expects. Many are modeled entirely as DRAM events, so compute utilization is undefined, rather than zero efficiency. Small copies can spend more on the fixed 100-cycle access cost than on payload bytes. A Control wait indicates a dependency; its duration overlaps the activity being waited for and is not an extra kernel to add. Source: `records.kind,resource,bytes`, `reporting/cost.py:85–89`.

**Some quantization disappears into fused kernels.** Norms emit packed projection inputs; rotary tails emit INT6 Q/K; softmax emits packed probabilities; AV and the up projection emit packed downstream inputs. Their work is charged to the anchor/kernel rather than to a separately named quantizer. The source does not provide independent measured costs for every fused arithmetic step. “Only one large standalone quantize kernel” therefore does not mean “only one quantization operation.”

### 2.4 Every kernel ranked, and what the bounds mean

[Complete seven-schedule kernel rankings and per-op utilization](part2_all_kernels.md) are part of this briefing. They include **every kernel**, rank by its contribution to the full target, retain raw per-probe span, show printed `bound`, and distinguish empty classifications from service-demand evidence. Separate sections cover NF4 N1/N7/N24/N60 and BF16 N1/N7/N60. Short setup/copy kernels remain in the table.

Why bounds differ: projections reuse a large fixed weight set; attention additionally moves N-dependent scores and shared KV; softmax pays three BF16 passes; the V quantizer is a large read/convert/write stream; small copies pay access latency with no compute event. A single “memory-bound” label for the entire model conceals these different resources and reuse patterns.

### 2.5 What the selected tilings reveal

Table sources: each listed run's `operations[].detail.{input,weight,output},count` and `kernels.trip_count`. The entries are the **actual saved outer compute shapes**. Internal L1/L2 partition/order arrays are unavailable, as explained in Part 1. Where several variants implement a split reduction, the table lists the unique tile shape and total GEMM invocation count, excluding separate vector tails.

| Run | Kernel | (Input, weight, output), or vector input | Invocations |
| --- | --- | --- | --- |
| nf4_n1 | mlp_gate_proj_fused | ([1, 1, 4096], [256, 4096], [1, 1, 256]) | 56 |
| nf4_n1 | mlp_up_proj_fused | ([1, 1, 4096], [256, 4096], [1, 1, 256]) | 56 |
| nf4_n1 | mlp_down_proj_fused | ([1, 1, 256], [4096, 256], [1, 1, 4096]) | 56 |
| nf4_n1 | self_attn_q_proj_fused | ([1, 1, 4096], [256, 4096], [1, 1, 256]) | 16 |
| nf4_n1 | self_attn_k_proj_fused | ([1, 1, 4096], [128, 4096], [1, 1, 128]) | 8 |
| nf4_n1 | lm_head | ([1, 1, 4096], [256, 4096], [1, 1, 256]) | 501 |
| nf4_n1 | matmul_mx_default_fused | ([1, 1, 1, 128], [1, 1, 2048, 128], [1, 1, 1, 2048]) | 32 |
| nf4_n1 | matmul_mx_default_1_fused | ([1, 1, 1, 2048], [1, 1, 128, 2048], [1, 1, 1, 128]) | 32 |
| nf4_n1 | softmax_fused | [1, 8, 1, 2048] | 4 |
| nf4_n1 | quantize_mx_default_9 | [1, 1, 1024, 128] | 16 |
| nf4_n7 | mlp_gate_proj_fused | ([1, 7, 4096], [4096, 256], [1, 7, 256]) | 56 |
| nf4_n7 | mlp_up_proj_fused | ([1, 7, 4096], [4096, 256], [1, 7, 256]) | 56 |
| nf4_n7 | mlp_down_proj_fused | ([1, 7, 256], [256, 4096], [1, 7, 4096]) | 56 |
| nf4_n7 | self_attn_q_proj_fused | ([1, 7, 4096], [4096, 128], [1, 7, 128]) | 32 |
| nf4_n7 | self_attn_k_proj_fused | ([1, 7, 128], [128, 1024], [1, 7, 1024]) | 32 |
| nf4_n7 | lm_head | ([1, 7, 4096], [4096, 384], [1, 7, 384]) | 334 |
| nf4_n7 | matmul_mx_default_fused | ([1, 1, 7, 128], [1, 1, 128, 2048], [1, 1, 7, 2048]) | 32 |
| nf4_n7 | matmul_mx_default_1_fused | ([1, 1, 7, 2048], [1, 1, 2048, 128], [1, 1, 7, 128]) | 32 |
| nf4_n7 | softmax_fused | [1, 4, 7, 2048] | 8 |
| nf4_n7 | quantize_mx_default_9 | [1, 1, 1024, 128] | 16 |
| nf4_n60 | mlp_gate_proj_fused | ([1, 60, 4096], [4096, 256], [1, 60, 256]) | 56 |
| nf4_n60 | mlp_up_proj_fused | ([1, 60, 4096], [4096, 256], [1, 60, 256]) | 56 |
| nf4_n60 | mlp_down_proj_fused | ([1, 60, 512], [512, 1024], [1, 60, 1024]) | 112 |
| nf4_n60 | self_attn_q_proj_fused | ([1, 60, 4096], [4096, 128], [1, 60, 128]) | 32 |
| nf4_n60 | self_attn_k_proj_fused | ([1, 60, 128], [128, 1024], [1, 60, 1024]) | 32 |
| nf4_n60 | lm_head | ([1, 60, 4096], [4096, 384], [1, 60, 384]) | 334 |
| nf4_n60 | matmul_mx_default_fused | ([1, 1, 60, 128], [1, 1, 128, 2048], [1, 1, 60, 2048]) | 32 |
| nf4_n60 | matmul_mx_default_1_fused | ([1, 1, 60, 2048], [1, 1, 2048, 128], [1, 1, 60, 128]) | 32 |
| nf4_n60 | softmax_fused | [1, 1, 60, 2048] | 32 |
| nf4_n60 | quantize_mx_default_9 | [1, 1, 1024, 128] | 16 |
| bf16_n1 | mlp_gate_proj | ([1, 1, 16], [14336, 16], [1, 1, 14336]) | 256 |
| bf16_n1 | mlp_up_proj | ([1, 1, 16], [14336, 16], [1, 1, 14336]) | 256 |
| bf16_n1 | mlp_down_proj | ([1, 1, 64], [4096, 64], [1, 1, 4096]) | 224 |
| bf16_n1 | self_attn_q_proj_fused | ([1, 1, 64], [4096, 64], [1, 1, 4096]) | 64 |
| bf16_n1 | self_attn_k_proj_fused | ([1, 1, 128], [1024, 128], [1, 1, 1024]) | 32 |
| bf16_n1 | lm_head | ([1, 1, 2], [128256, 2], [1, 1, 128256]) | 2048 |
| bf16_n1 | matmul_1_fused | ([1, 1, 1, 128], [1, 1, 2048, 128], [1, 1, 1, 2048]) | 32 |
| bf16_n1 | matmul_2_fused | ([1, 1, 1, 2048], [1, 1, 128, 2048], [1, 1, 1, 128]) | 32 |
| bf16_n1 | softmax | [1, 8, 1, 2048] | 4 |
| bf16_n7 | mlp_gate_proj_fused | ([1, 7, 128], [128, 2048], [1, 7, 2048]) | 224 |
| bf16_n7 | mlp_up_proj_fused | ([1, 7, 128], [128, 2048], [1, 7, 2048]) | 224 |
| bf16_n7 | mlp_down_proj_fused | ([1, 7, 128], [128, 2048], [1, 7, 2048]) | 224 |
| bf16_n7 | self_attn_q_proj_fused | ([1, 7, 128], [128, 2048], [1, 7, 2048]) | 64 |
| bf16_n7 | self_attn_k_proj_fused | ([1, 7, 256], [256, 1024], [1, 7, 1024]) | 16 |
| bf16_n7 | lm_head | ([1, 7, 4096], [4096, 64], [1, 7, 64]) | 2004 |
| bf16_n7 | matmul_1_fused | ([1, 1, 7, 128], [1, 1, 128, 2048], [1, 1, 7, 2048]) | 32 |
| bf16_n7 | matmul_2_fused | ([1, 1, 7, 2048], [1, 1, 2048, 128], [1, 1, 7, 128]) | 32 |
| bf16_n7 | softmax | [1, 2, 7, 2048] | 16 |
| bf16_n60 | mlp_gate_proj_fused | ([1, 60, 4096], [4096, 64], [1, 60, 64]) | 224 |
| bf16_n60 | mlp_up_proj_fused | ([1, 60, 4096], [4096, 64], [1, 60, 64]) | 224 |
| bf16_n60 | mlp_down_proj_fused | ([1, 60, 256], [256, 1024], [1, 60, 1024]) | 224 |
| bf16_n60 | self_attn_q_proj_fused | ([1, 60, 128], [128, 2048], [1, 60, 2048]) | 64 |
| bf16_n60 | self_attn_k_proj_fused | ([1, 60, 256], [256, 1024], [1, 60, 1024]) | 16 |
| bf16_n60 | lm_head | ([1, 60, 4096], [4096, 64], [1, 60, 64]) | 2004 |
| bf16_n60 | matmul_1_fused | ([1, 1, 60, 128], [1, 1, 128, 2048], [1, 1, 60, 2048]) | 32 |
| bf16_n60 | matmul_2_fused | ([1, 1, 60, 2048], [1, 1, 2048, 128], [1, 1, 60, 128]) | 32 |
| bf16_n60 | softmax | [1, 1, 60, 2048] | 32 |

The search is constrained by operand storage, double-buffer slots, bank-group sharing, alignment, and local MU buffer capacity. NF4 can keep the gate's full 4096-feature reduction in each chunk while tiling output columns into 256. BF16 gate N7 instead uses 128 reduction features and 2048 output columns; its larger values and bank allocations change feasibility. BF16 N1 takes a very different shape again: 16 reduction features and all 14,336 outputs. A good-looking rectangular GEMM is not necessarily the winner once output accumulation and bank allocation are included.

For GEMV, `search.py:610–612` aligns reduction tiles to quantization block size and output tiles to the least common multiple of MVU lanes and head dimension. `:645–653` first tries output-only tiling, then reduction+output tiling if needed. `:318–360` tests scratchpad capacity, scores latency, and prefers less traffic among candidates within a tolerance of the best score. It is a constrained search with preferences, not proof of a global hardware optimum. The matrix search uses Interstellar mappings and a similar near-best-runtime preference; the saved runs do not retain rejected candidates. Therefore “it chose this because it minimizes this cost among admitted mappings” is supported; an exact winner-versus-runner-up explanation is **unknown**.

Between NF4 N7 and N60 the major projection outer weight shapes mostly remain the same. Their row dimension grows, raising useful MACs and output traffic, but the 66-cycle MU ingestion floor remains. Attention score and softmax tensors grow directly with N. This explains the distinction between the large N1→N7 step and the much smaller N7→N60 growth. See [Figure A](a_category_time.svg), [Figure B](b_utilization.svg), and the shape table above.

### 2.6 Account for all 59.810270 ms of the NF4 N1→N7 increase

Source: `A(target_nf4_n1/target_nf4_n7).components_ms`, also [components.csv](/Users/rli7/Desktop/specDecoding/research/specmquant_20260929/components.csv). No overlap is double-counted: category sums use kernel spans, not resource service sums.

| Category | N1 ms | N7 ms | Increase ms | Share of increase |
| --- | --- | --- | --- | --- |
| Quantize / layout / cache | 3.191738 | 3.270470 | +0.078732 | 0.13% |
| Norm / rotary / other | 0.255331 | 0.782073 | +0.526742 | 0.88% |
| Attention projections | 12.150656 | 22.088896 | +9.938240 | 16.62% |
| Attention products + softmax | 9.017280 | 10.818880 | +1.801600 | 3.01% |
| FFN projections + fused tails | 48.418400 | 91.799680 | +43.381280 | 72.53% |
| Vocabulary head | 4.395153 | 8.478829 | +4.083676 | 6.83% |

The projection/head categories contribute **57.403196 ms (95.98%)** of the increase; everything else contributes **2.407074 ms**. Their compute-service demand rises from **59.104576 to 120.971086 ms**, an increase of **61.866510 ms**. Exposed transfer time in those kernels correspondingly falls, so the service increase is larger than the elapsed increase. Source: folded `records` for those categories, multiplied by `A(run).kernels.layer_multiplier`.

**How much is tile loading?** The gate reconstruction identifies 16,896/16,900 = **99.976%** of its N7 compute charge with the ingestion-limited steady term. But loading overlaps useful arithmetic and bank traffic, and N1 uses a different engine. It would be wrong to label all 946,176 steady cycles “wasted,” or claim an exact causal whole-model tile-loading penalty from an export that never records internal tile-load events. The defensible attribution is: the 95.98% projection/head portion is where this mechanism operates; the exact tile-ingestion-only counterfactual for all kernels is **not identifiable** from these runs. Removing the ingestion floor can expose bank traffic, DRAM, or arithmetic instead.

An upper opportunity budget at fixed traffic comes from each kernel's **span minus its DRAM service**. At NF4 N7 that sums to **64.951948 ms**; at N60, **63.519264 ms**. These are all compute-only intervals, including useful computation and non-projection work, not guaranteed removable ingestion stalls. Ideal payload transfer alone gives an even looser floor because it drops access startup and dependency gaps. Part 4 uses these only as ceilings, not projected achieved speedups.

### 2.7 Where each resource is idle

The whole-target figures below expand repeats and apply the layer factors. `MU busy` and `MVU busy` overlap for fused events; `compute union` counts those intervals once. Idle = elapsed − that resource's busy union. Because `busy_any=total_cycles` in every saved probe, compute-idle means DRAM is active, and DRAM-idle means some compute resource is active. It does **not** mean both engines are free. Source: each `O(run).records,skips`, unioned and weighted using `A(run).kernels.layer_multiplier`; cross-checked with `A(run).compute_busy_ms,dram_busy_ms`. [Figure C](c_resource_busy.svg) shows the same data.

| Run | Elapsed ms | MU busy | MU idle | MVU busy | MVU idle | Compute union | DRAM busy | DRAM idle |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nf4_n1 | 77.428558 | 0.000550 | 77.428008 | 70.050656 | 7.377902 | 70.051206 | 69.342876 | 8.085682 |
| nf4_n7 | 137.238828 | 130.002292 | 7.236536 | 124.778208 | 12.460620 | 133.920340 | 72.286880 | 64.951948 |
| nf4_n24 | 142.663239 | 130.034882 | 12.628357 | 128.498624 | 14.164615 | 138.182594 | 77.924511 | 64.738728 |
| nf4_n60 | 154.386650 | 130.358978 | 24.027672 | 137.693952 | 16.692698 | 147.380290 | 90.867386 | 63.519264 |
| bf16_n1 | 260.986160 | 0.000550 | 260.985610 | 253.877984 | 7.108176 | 253.878534 | 246.428002 | 14.558158 |
| bf16_n7 | 257.100847 | 131.250170 | 125.850677 | 121.733664 | 135.367183 | 133.202138 | 248.979778 | 8.121069 |
| bf16_n60 | 283.796921 | 131.173370 | 152.623551 | 136.499840 | 147.297081 | 146.060666 | 276.403710 | 7.393211 |

At NF4 N1 the MU is idle almost throughout; its small activity is the rotary-setup matmul. The MVU frequently waits for the next projection chunk. At NF4 N7, MU-idle intervals cluster in standalone vector work (softmax, norms, rotary, quantization), transfer-only layout/cache work, and projection fill/drain. The MVU is reported idle during the bare head and bare matrix stages, plus transfer-only intervals. At BF16 N7, both compute paths spend much more time waiting for DRAM-fed chunks. [Figure D](d_gate_timeline.svg) shows these three cases at chunk resolution.

NF4 N7 idle-time attribution by category follows. Entries add exactly to each resource's idle total. This is a location-based accounting: an MU-idle interval within a norm is expected, not an MU stall to optimize independently. Source: per-kernel span minus per-kernel resource union, weighted by layer count.

| Category | MU idle ms | MVU idle ms | DRAM idle ms |
| --- | --- | --- | --- |
| Quantize / layout / cache | 3.270470 | 1.140550 | 0.076544 |
| Norm / rotary / other | 0.781523 | 0.419353 | 0.272062 |
| Attention projections | 0.437440 | 0.572992 | 9.588736 |
| Attention products + softmax | 1.788224 | 0.362816 | 7.009984 |
| FFN projections + fused tails | 0.945280 | 1.486080 | 43.887040 |
| Vocabulary head | 0.013599 | 8.478829 | 4.117582 |

### 2.8 Predict the controls, then inspect them

**Prediction for 256 GB/s:** the gate's internal MU ingestion law has no DRAM-bandwidth variable, so its plateau should remain. Its smaller exposed transfers can improve slightly. Bandwidth-sensitive cache conversion, vector work, and attention traffic should improve more. A fourfold whole-target improvement is therefore inconsistent with this model. There is a confound: the vector utilization formula also consumes `bytes_per_cycle`, so this control changes modeled local vector feed as well as external DRAM.

**Observed:** N60 becomes **136.578877 ms**, from **154.386650**, a reduction of **17.807773 ms (11.5345%)**. FFN becomes **91.226752** from **91.973248 ms**, whereas attention products+softmax become **12.397920** from **22.832704 ms**. DRAM busy falls to **29.288545 ms**, yet compute union remains **134.549182 ms**. Source: `A(target_nf4_n60_bw256/target_nf4_n60).{total_ms,components_ms,dram_busy_ms,compute_busy_ms}`. The control supports an internal service limit; it does not isolate DRAM bandwidth cleanly.

**Prediction for 8×64:** reducing the input-feature partition from 64 to 8 changes one tile's ingestion from `64+2=66` to `8+2=10`, but a fixed 4096×256 chunk now needs `(4096/8)×(256/64)=2048` tiles, eight times as many. With N7 fitting below both ingestion limits, the predicted steady charge rises from `256×66=16896` to `2048×10=20480` cycles, **1.212121×**. More useful occupancy per tile does not compensate for more tile startups. The MU peak also falls from 4096 to 512 MACs/cycle; this is not an equal-area redesign.

**Observed:** gate charges **20,482 cycles/chunk**, or **1,146,992 cycles over 56 chunks**, very close to the 20,480 steady prediction. Its reported utilization rises to **69.99347%**, yet its span worsens to **1,156,227 cycles** from 955,635. Whole target becomes **164.435413 ms**, up from 137.238828; the exact whole-target value is in `A(target_nf4_n7_array8x64).total_ms`. Attention also loses reuse: QKᵀ's KV-labeled reads increase from **1,605,632 to 6,422,528 bytes/layer**. Source: the control's gate `operations.{ideal_cycles,utilization,count,total_compute_cycles}`, `kernels.span`, and expanded attention `records.bytes`. The array control therefore confirms the predicted gate mechanism while adding retiling/traffic effects elsewhere.
