# How Voyager produced the current Sphinx latency estimates

Last verified: 2026-08-14  
Voyager compiler revision: `2fc1428b0348da5397243cc458338642b5c49501`

## The short explanation

Voyager does not time PyTorch on the Mac. It turns a fixed-shape PyTorch model
step into a hardware schedule for a modeled Sphinx accelerator. The compiler:

1. captures the model as primitive tensor operations;
2. inserts the requested quantization and physical tensor formats;
3. chooses layouts and tiles that fit the modeled memories;
4. replaces tensor operations with explicit load, wait, compute, and store
   loops;
5. schedules those events on separate matrix, vector, DRAM, and control
   resources; and
6. reports the completion cycle of the schedule's critical path.

At 1 GHz, one cycle is one nanosecond, so one million cycles is one
millisecond. Medusa throughput is then projected by adding target-verification
and head schedules and dividing the resulting step time by an independently
measured number of decoded tokens per step.

## What each number actually is

| Quantity | Source | Status |
|---|---|---|
| BF16 normal step, 219.623101 ms | Complete 32-layer HF decode graph scheduled by Voyager | Compiler-modeled, directly compiled |
| BF16 Medusa target at each N | 1- and 2-layer full-model probes extrapolated to 32 layers | Compiler-modeled, affine-extrapolated |
| Quantized target at each N | Custom 1- and 2-layer wrapper extrapolated to 32 layers | Compiler-modeled, affine-extrapolated |
| BF16/quantized P=1 Medusa heads | All five heads exported and scheduled together | Compiler-modeled, directly compiled component |
| Medusa decoded tokens/step | FP16 greedy MT-Bench run on a Modal GPU | Empirically measured software acceptance |
| Latency per decoded token and tokens/s | Static step cost divided by GPU-measured acceptance | Projection |
| RTL or chip latency | Not measured yet | Pending |

The word **modeled** is essential. Host compile time, GPU inference time, and
the reported Sphinx time are different quantities.

## The real pipeline, package by package

### 1. Define one fixed inference step — Hugging Face + ordinary PyTorch

The BF16 normal baseline uses Hugging Face
`AutoModelForCausalLM` and `convert_and_export_with_cache` to build one Vicuna
decode step with a static BF16 KV cache. Its graph includes token embedding,
all decoder layers, final norm, and `lm_head`. See
[`run_voyager_vicuna_bf16_decode.py`](../tools/run_voyager_vicuna_bf16_decode.py)
and Voyager's [`benchmarks/common.py`](../../voyager/voyager-compiler/benchmarks/common.py),
especially `_build_decode_bf16`.

The Medusa target uses the same HF export path but feeds `N` positions at once.
This is a dense cost proxy for verifying `N` tree nodes. The wrapper is in
[`run_voyager_medusa_p1_latency.py`](../tools/run_voyager_medusa_p1_latency.py).

The Sphinx-quantized sweep uses an ordinary `torch.nn.Module` wrapper around
one or two Vicuna decoder layers plus `lm_head`. It constructs the embeddings,
mask, rotary embeddings, cache, and cache positions before export. See
`DecodeStepWrapper` in
[`voyager_milestone1_decode_sweep.py`](../tools/voyager_milestone1_decode_sweep.py).

Every graph has fixed shapes for one design point:

- batch = 1;
- context/KV length = 512;
- maximum cache length = 640;
- verification width = one selected `N`;
- model hidden size = 4096.

Voyager is therefore costing one static accelerator invocation, not compiling
the Python generation loop or Medusa's data-dependent acceptance logic.

### 2. Export the program — `torch.export`

Voyager's `export_model` calls `torch.export.export` or the appropriate
version-specific PyTorch export API. Python module calls become an FX
`GraphModule` of ATen tensor operations with parameters represented by graph
attributes and shapes specialized from example inputs. See
[`export_utils.py`](../../voyager/voyager-compiler/src/voyager_compiler/export_utils.py).

For decode, the KV cache is registered as graph buffers so reads and writes are
visible to later compiler passes. Shape propagation executes the graph with
example inputs and records the tensor shape/value metadata used by tiling and
traffic accounting.

### 3. Insert quantization — Voyager quantizer + PyTorch PT2E/TorchAO

`prepare_pt2e` inserts observers/fake-quantization according to Voyager's
quantizer annotations. Two calibration forwards populate scale ranges, and
`convert_pt2e` replaces them with quantize/dequantize and quantized operator
nodes. These APIs are re-exported by Voyager from its PT2E quantization code;
the attention-mask annotation uses TorchAO's PT2E utility directly.

The current Sphinx mapping in
[`voyager_common.py`](../tools/voyager_common.py) requests:

- NF4/codebook linear inputs and weights;
- an FP8 E5M3 scale per 64-value microscaling block;
- INT6 attention matmuls;
- INT6 activation plus NF4 weight for `lm_head` and Medusa vocabulary heads;
- an INT1 additive attention mask; and
- BF16 KV cache for this first comparison.

Calibration values determine scale values. Tensor shapes and selected formats
determine the modeled cycles and bytes. Quantization is not just a label: it
changes physical storage sizes, creates scale tensors and conversion nodes,
and can change which tiles fit on chip.

### 4. Lower the graph — Voyager `transform`

Voyager's [`transform`](../../voyager/voyager-compiler/src/voyager_compiler/__init__.py)
runs these major passes:

1. propagate shapes and fold constants;
2. remove redundant/prunable operations;
3. pad matrix dimensions to the 64x64 array and vector dimensions to 128
   lanes;
4. normalize matrix and GEMV weight layouts;
5. fuse supported linear/dequantize/activation/quantize chains; and
6. rename and deduplicate nodes.

Fusion means a linear and a supported pointwise tail may become one scheduled
kernel rather than separate round trips through DRAM.

### 5. Choose physical tiles — Voyager + Interstellar

Voyager's tiler builds a four-level model: PE datapath, local matrix buffers,
2 MiB scratchpad, and DRAM. The Interstellar optimizer searches legal loop
blocking and ordering for matrix-shaped operations. Candidate mappings must fit
the input, weight, accumulation, and scratchpad capacities; they are ranked by
modeled runtime, with traffic used to break close ties. See
[`tiler.py`](../../voyager/voyager-compiler/src/voyager_compiler/codegen/transform/tiling/tiler.py).

Batch-one matrix-vector work has a separate Voyager tile search because
Interstellar maps the systolic matrix array. See `gemv_op_tiling` in
[`search.py`](../../voyager/voyager-compiler/src/voyager_compiler/codegen/transform/tiling/search.py).

The configuration used for the current results is:

| Modeled item | Value | Provenance |
|---|---:|---|
| Matrix array | 64x64 | Sphinx presentation |
| Vector width | 128 lanes | Presentation-to-Voyager mapping |
| Frequency | 1.0 GHz | Conservative use of presentation's 1 GHz+ |
| General scratchpad | 2 MiB | Sphinx presentation |
| Local input/weight/accum capacities | 512 / 1152 / 512 elements | Provisional conversion from presented KiB capacities |
| L2 and accumulation double buffering | enabled | Sphinx presentation/mapping |
| DRAM bandwidth | 64 GB/s | Assumption, not a Sphinx specification |
| DRAM access latency | 100 ns | Assumption |
| L2 banks / width | 16 / 128 B | Assumption |

The authoritative provenance table is
[`sphinx_hardware_parameters.md`](sphinx_hardware_parameters.md).

### 6. Make data movement explicit — Voyager `compile`

`compile` bufferizes each tiled tensor operation into loop nests containing:

- scratchpad allocations;
- `async_copy` from DRAM to scratchpad;
- `async_wait` on a semaphore;
- compute on the matrix or vector unit;
- output stores; and
- ping-pong slot selection for double buffering.

`plan_memory` assigns buffers to DRAM or scratchpad and checks the scratchpad
peak. The local matrix buffers are represented in the tiler's per-tile cost,
while the emitted graph makes DRAM/scratchpad movement explicit. Voyager also
emits `model.txt`, `layers.txt`, and optionally tensor files. This stage is in
[`voyager_compiler/__init__.py`](../../voyager/voyager-compiler/src/voyager_compiler/__init__.py)
and `codegen/transform/bufferize/`.

The physical picture is:

```text
DRAM: packed weights + scales, activations, KV
  -> asynchronous DMA
2 MiB banked scratchpad: current/next tiles in ping-pong slots
  -> local input/weight buffers
64x64 matrix array or 128-lane vector path
  -> accumulation buffer / fused vector tail
scratchpad
  -> asynchronous DMA store
DRAM
```

### 7. Convert operations and transfers into cycles

For a matrix tile, Voyager counts MACs and starts with:

```text
ideal matrix cycles = ceil(tile MACs / (64 * 64))
```

For a matrix-vector operation it uses:

```text
ideal GEMV cycles = ceil(tile MACs / 128)
```

The Interstellar runtime calculator then includes array fill/skew, weight and
input-buffer loading, accumulator drain, reduction tiling, fused vector work,
and reuse. For vector operations, Voyager also accounts for vector-lane use,
scratchpad bandwidth, the number of passes (for example, softmax and layer
norm), and a fixed 64-cycle launch/pipeline cost. See
[`reporting/cost.py`](../../voyager/voyager-compiler/src/voyager_compiler/codegen/reporting/cost.py)
and [`tiling/cost.py`](../../voyager/voyager-compiler/src/voyager_compiler/codegen/transform/tiling/cost.py).

One DRAM transfer costs:

```text
DRAM cycles = ceil((100 ns + bytes / 64 GB/s) * 1 GHz)
            = ceil(100 + bytes / 64) cycles
```

Sub-byte formats are charged by their packed physical width. Separate scale
tensors also pay bytes and transaction latency.

### 8. Schedule dependencies and shared resources

The analytical scheduler walks the bufferized graph and tracks four timelines:

- matrix array;
- vector unit;
- DRAM interface; and
- program/control clock.

An event starts after its data dependencies are complete and every resource it
needs is free. Operations on the same resource serialize. An `async_copy`
occupies DRAM but does not advance the program clock, allowing the next tile's
load to overlap the current tile's computation. `async_wait` advances the
program only if the corresponding transfer or asynchronous compute has not
finished.

Consequently, total latency is the final critical-path completion time, **not
the sum of every operation and DMA duration**. The implementation is in
[`scheduler.py`](../../voyager/voyager-compiler/src/voyager_compiler/codegen/reporting/scheduler.py)
and [`interpret.py`](../../voyager/voyager-compiler/src/voyager_compiler/codegen/reporting/interpret.py).

The report writes an editable XLSX schedule and a Perfetto timeline. Each event
records start, end, resource, bytes, and the dependencies that determined its
start.

## Why N=1 and tree verification map differently

Voyager classifies a linear/matmul as fully connected when all input dimensions
before the reduction dimension are one. An input shaped `[1, 1, 4096]` is
therefore a GEMV and runs on the 128-lane vector path. `[1, N, 4096]` with
`N > 1` is a matrix operation and is eligible for the 64x64 matrix array. The
code is `is_fully_connected` in
[`node_info.py`](../../voyager/voyager-compiler/src/voyager_compiler/codegen/node_info.py).

Thus `N=4` is not a hard architectural threshold; it is the first non-one point
in the selected sweep. In the code, any `N > 1` changes classification.

At `N=64`, the position/M dimension can fill 64 array rows. One streamed weight
tile is reused across 64 positions, so verification performs much more useful
work per weight load. This is why speculative verification can improve matrix
utilization without multiplying step latency by 64.

The array is not magically free at 64 positions. It still pays input traffic,
attention work, output traffic, array fill/skew, and drains. Voyager derives
the result from the chosen tile loop and resource schedule rather than applying
a hand-written rule that 64 or 128 nodes are free.

At `N=96`, the position dimension no longer fits in one 64-row block. For the
natural 64-row mapping, a second block is required and is only half full; the
graph also has 32 more positions of attention and activation traffic. This is
the physical explanation consistent with the curve, although the exact jump
is the sum of the optimizer's chosen per-operation tilings rather than one
global M tile. The quantized target jumps from 147.071 ms at N=64 to 207.310
ms at N=96. This is the clearest observed knee in the selected sweep. `N=128`
can fill two row blocks, but it still performs 128 positions of work, so its
latency continues upward.

## Dense proxy for a Medusa tree

The target sweep uses an N-token cached causal decode as a cost proxy for an
N-node Medusa tree verification. Voyager represents the attention mask as a
dense tensor and performs dense QK, masking, softmax, and AV operations. A
causal mask and a tree mask of the same shape differ in values but not tensor
shapes, operation count, or scheduled traffic.

This is a cost-equivalence argument, not an end-to-end functional Medusa
export. Voyager currently does not exploit tree-mask sparsity.

## How the 32-layer estimate is formed

Laptop memory made repeated full-model compilation impractical. The selected
Medusa and quantized target points therefore compile one- and two-layer graphs
independently and use the affine formula from Voyager's
`run_design_point_fast`:

```text
full_32 = result_L1 + 31 * (result_L2 - result_L1)
```

This is better than multiplying the one-layer total by 32. The difference
`L2 - L1` isolates one incremental decoder layer, while `result_L1` retains
fixed work such as `lm_head` only once.

Concrete quantized N=64 example:

```text
one-layer probe       =   6.652375 ms
two-layer probe       =  11.181995 ms
incremental layer     =   4.529620 ms
32-layer target       = 6.652375 + 31 * 4.529620
                      = 147.070595 ms
five P=1 heads        =   6.281248 ms
static Medusa step    = 153.351843 ms
```

The extrapolation assumes each additional decoder layer contributes the same
latency and traffic and does not create new cross-layer overlap or reuse. It is
not equivalent to scheduling one integrated 32-layer graph.

## From step latency to output throughput

The greedy Modal runs measured total decoded tokens divided by Medusa steps:

| Tree N | Decoded tokens | Steps | Decoded tokens/step |
|---:|---:|---:|---:|
| 4 | 9,126 | 5,234 | 1.7436 |
| 8 | 9,170 | 4,799 | 1.9108 |
| 16 | 8,994 | 4,339 | 2.0728 |
| 32 | 9,186 | 4,026 | 2.2817 |
| 64 | 9,070 | 3,773 | 2.4039 |

These are FP16 GPU acceptance measurements, not Sphinx timings. For N=64:

```text
BF16 static step       = 244.708609 target + 23.788240 heads
                       = 268.496849 ms
BF16 latency/token     = 268.496849 / 2.403922608
                       = 111.691 ms/token
BF16 throughput        = 1000 / 111.691 = 8.953 tokens/s

quantized static step  = 147.070595 target + 6.281248 heads
                       = 153.351843 ms
projected latency/token= 153.351843 / 2.403922608
                       = 63.792 ms/token
projected throughput   = 1000 / 63.792 = 15.676 tokens/s
```

The quantized number is explicitly a projection because quantization can alter
head rankings, target logits, and therefore acceptance. P=1 is also an
optimized scheduling proposal: the current software decoder evaluates heads
at all N tree outputs before selection, while P=1 moves that head evaluation
after posterior selection and runs it only on the chosen final hidden state.

The break-even accepted tokens per step is:

```text
break-even acceptance = speculative step latency / normal step latency
```

For quantized N=64, `153.351843 / 74.003206 = 2.0722`. The measured FP16
acceptance of 2.4039 is above that threshold, so the projection beats the
matching quantized baseline. N=32 currently gives the best quantized projection
because its lower step cost outweighs N=64's higher acceptance.

## What “speed of light” means here

The speed-of-light estimate is an optimistic lower bound, not another profiler
measurement:

```text
memory floor  = required DRAM bytes / ideal DRAM bandwidth
compute floor = required operations / ideal mapped compute rate
lower bound   = max(memory floor, compute floor)  # with perfect overlap
efficiency    = lower bound / Voyager scheduled latency
```

For the directly compiled BF16 baseline:

```text
reported DRAM traffic = 13.574920060 GB
memory floor          = 13.574920060 / 64 GB/s = 212.108 ms
scheduled latency     = 219.623 ms
whole-step efficiency = 212.108 / 219.623 = 96.6%
```

For the affine quantized baseline:

```text
reported DRAM traffic = 4.293575296 GB
memory floor          = 4.293575296 / 64 GB/s = 67.087 ms
scheduled latency     = 74.003 ms
memory-floor efficiency = 90.7%
```

This efficiency is a whole-schedule ratio, not literal matrix-array occupancy.
It says how close the critical path is to a simple ideal lower bound. A trace
can still show bubbles on one unit while another resource determines elapsed
time.

## What currently looks most promising

1. **Quantization is the largest raw latency lever.** Normal decode falls from
   219.623 ms to a provisional 74.003 ms, about 2.97x.
2. **Medusa produces a substantial BF16 projection.** N=64 gives 8.953 tok/s
   versus 4.553 tok/s normal BF16, about 1.97x.
3. **The quantized Medusa optimum shifts smaller.** The current projection
   peaks at N=32 with 16.060 tok/s versus 13.513 tok/s quantized normal decode,
   about 1.19x. Quantization removes weight-streaming slack, so oversized
   verification becomes compute-bound sooner.
4. **P=1 head evaluation matters, but heads remain real work.** All five heads
   cost 23.788 ms BF16 or 6.281 ms quantized. They must be included; a
   target-only calculation overstates speedup.

## Caveats that must be on the slide

1. **The current four-way comparison is not perfectly scope-matched.** BF16
   target probes use the HF full-model graph, including embedding and final
   norm. The custom quantized `DecodeStepWrapper` starts from precomputed
   embeddings and contains decoder layers plus `lm_head`, but does not call
   final `model.norm`. The quantized numbers should be rerun through the same
   whole-model export path before calling the ratio definitive.
2. **The target values for Medusa and all current quantized points are affine
   1-/2-layer extrapolations.** Only the BF16 normal baseline was scheduled as
   one complete 32-layer graph.
3. **Quantized target reports show `dram_kv_bytes = 0`.** KV traffic may be
   absent or misclassified. BF16 full-target reports do charge KV traffic, so
   this is a comparison risk, especially at longer contexts.
4. **Acceptance came from FP16 GPU execution.** Quantized acceptance and
   quality have not been measured.
5. **Standalone target and head schedules are added serially.** An integrated
   graph might expose overlap, although heads depend on target hidden states
   and compete for the same resources.
6. **P=1 assumes a head-evaluation reordering not yet reflected in the current
   software decoder's operation order.** The chosen hidden-state gather needed
   by that reordering is also not priced.
7. **Dynamic work is omitted:** candidate/top-k construction, posterior
   selection, runtime chosen-state gather, KV compaction, controller
   synchronization, and loop control.
8. **Tree attention is a dense shape-equivalent proxy.** No tree sparsity is
   credited.
9. **Context is fixed at 512.** Attention and KV traffic vary with context.
10. **64 GB/s, 100 ns, 64 GB DRAM, and L2 bank geometry are assumptions.** The
   presentation does not specify them.
11. **Voyager's quantized arithmetic is analytical.** It charges packed codes,
    scales, tiling, and the modeled MX operators, but the exact Sphinx
    codebook/scale datapath and accumulator behavior still need RTL validation.
12. **Nothing here is RTL or silicon timing.** RTL verification is planned
    op-by-op; chip measurements come later.

## Recommended next steps

1. Export quantized normal and N-token target graphs through the same full HF
   path as BF16, then repeat the one-/two-layer affine check against a feasible
   full-model point.
2. Reconcile KV-cache traffic classification and rerun at several context
   lengths, reporting context and output lengths together.
3. Measure acceptance and output agreement with the deployed quantized target
   and quantized Medusa heads.
4. Add or separately price candidate selection, runtime gather, KV compaction,
   and controller synchronization.
5. Inspect Perfetto critical paths and report memory, matrix, and vector busy
   fractions in addition to the speed-of-light ratio.
6. Validate representative GEMV, GEMM, attention, quantization, and DMA
   schedules against RTL before trusting end-to-end totals.
7. Confirm the assumed DRAM and local-buffer interpretations with the mentor.

## Two-minute verbal explanation

> Voyager is an analytical compiler model, not a timer running Vicuna on my
> laptop. We first use Hugging Face and PyTorch to define one fixed decode or
> verification step with a static KV cache. `torch.export` turns that module
> into primitive tensor operations. For the quantized runs, PT2E inserts the
> Sphinx formats—NF4 codebook linears with FP8 scales, INT6 attention, and an
> INT1 mask. Voyager then pads and lays out the tensors, fuses supported
> operations, and uses Interstellar to choose tiles that fit the local buffers
> and 2 MiB scratchpad.
>
> Bufferization turns each tile into explicit asynchronous DRAM loads, waits,
> matrix or vector compute, and stores. The cost model counts MACs, array and
> vector throughput, pipeline overhead, and transfer time. Its scheduler tracks
> the matrix unit, vector unit, DRAM, and dependencies separately, so loads can
> overlap compute. The reported latency is the completion of that critical
> path, not the sum of every event. At 1 GHz, a million cycles is a millisecond.
>
> N=1 is a matrix-vector shape and uses the 128-lane vector path. Verifying
> multiple candidates creates a matrix shape that can use the 64x64 array and
> reuse one weight load across positions. N=64 fits one full position tile;
> N=96 needs a second, partly filled tile, which explains the observed knee.
>
> For Medusa, we add the target-verification schedule and all five head
> schedules. Then we divide by acceptance measured on the GPU to project
> latency per decoded token. The strongest current result is roughly 1.97x for
> BF16 Medusa at N=64. After quantization, normal decode is already much faster,
> so there is less unused compute slack; the projected Medusa optimum moves to
> N=32 at about 1.19x over quantized normal decode.
>
> The main caveats are that most target points use one-/two-layer affine
> extrapolation, quantized acceptance is not yet measured, dynamic controller
> and KV-compaction costs are omitted, the quantized wrapper is not yet exactly
> scope-matched to the BF16 exporter, and these are not RTL or chip results.
