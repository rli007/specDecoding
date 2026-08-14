# SpecDecoding project learning map

This is the persistent concept map for understanding the project. It is both a
map of the system and an overlay of the concepts currently being learned. It is
not the authoritative results table or paper draft; it links to those artifacts
and records how the pieces connect.

## How to navigate the map

Every concept has a stable ID. In conversation, use requests such as:

- `Focus H3.5` — make that node the current subject.
- `Zoom in` — explain its children, implementation, tensors, and code.
- `Zoom out` — explain its parent, siblings, and role in the project.
- `Trace H3.5 -> X1` — follow the causal path from tiling to predicted speedup.
- `Show dependencies` — show what must be understood before the current node.
- `Show evidence` — distinguish code, compiler output, measurement, and assumption.
- `Reconcile <A> with <B>` — add an explicit explanation of an apparent conflict.

When answering from this map, Codex should begin with the current node, its
parent, and the cross-links being used. It should avoid re-explaining established
siblings unless they are needed for the requested causal chain.

## Understanding states

- **unvisited** — not discussed yet.
- **introduced** — named and placed in the map, but not developed.
- **working** — some mechanisms are understood; important links remain.
- **solid** — the user has demonstrated the mechanism or used it correctly in
  new reasoning. Codex should not assign this merely because it gave an
  explanation.
- **reconcile** — two understood statements still appear inconsistent.

Codex may infer `introduced` or `working` from the conversation. Before relying
on a node as `solid`, it may ask for a short prediction, derivation, or teach-back
when that would expose a consequential missing link. This should be used
selectively rather than turning every exchange into a quiz.

## Evidence labels

- **CODE** — behavior read directly from implementation.
- **GPU-MEASURED** — observed in generation traces or GPU experiments.
- **VOYAGER-MODELED** — estimated by Voyager from a compiled static graph.
- **ANALYTICAL** — derived from operation counts, bytes, or equations.
- **HARDWARE-ASSUMED** — an input specification not confirmed on silicon.
- **OPEN** — missing, blocked, or known to be unreliable.

These labels are independent of understanding state. A concept can be well
understood while its project evidence remains uncertain.

---

## P. SpecDecoding project

**Understanding:** working

**Purpose:** Determine how speculative-decoding algorithms behave on the Sphinx
edge accelerator, and explain performance using both algorithm behavior and
hardware execution rather than GPU wall-clock time alone.

```text
P. SpecDecoding project
|
+-- H. Sphinx hardware and compiler model
|   +-- What hardware resources exist?
|   +-- How does Voyager map a tensor graph onto them?
|   `-- How many cycles does each hardware component cost?
|
`-- S. Software and speculative decoding
    +-- What work does each algorithm perform per step?
    +-- How many output tokens does that step produce?
    `-- What correctness and quality guarantees does it have?

Cross-domain interfaces X1-X6 connect H and S.
```

The two main branches deliberately remain separate until an interface node
combines them. This prevents a GPU acceptance measurement from being mistaken
for Sphinx latency, or a compiler cycle estimate from being mistaken for an
end-to-end algorithm result.

---

## H. Sphinx hardware and compiler model

**Understanding:** working

### H1. Physical architecture

**Understanding:** working

- **H1.1 Clock and cycles** — **working**
  - Current model: 1 GHz, so 1 cycle = 1 ns and 1,000,000 cycles = 1 ms.
  - Evidence: **HARDWARE-ASSUMED**, configured in
    [`tools/voyager_common.py`](../tools/voyager_common.py).
- **H1.2 64 x 64 matrix unit** — **working**
  - Peak issue capacity: 4,096 MACs/cycle when a matrix shape and mapping keep
    the whole array useful.
  - Cross-link: H2.2 explains when verification creates such a matrix shape.
- **H1.3 64-lane vector unit** — **working**
  - Handles vector operations and, in the current Voyager mapping, batch-one
    matrix-vector operations.
  - Cross-link: H2.1 explains why ordinary decoding follows this path.
- **H1.4 On-chip buffers and scratchpad** — **introduced**
  - Small, fast storage used for tiles while operations execute.
  - Voyager `2fc1428` treats 2.5 MiB as the total physical L2. With
    double-buffering, search tiles against half-capacity ping-pong slots.
    Whether 2.5 MiB matches physical Sphinx remains **OPEN**.
- **H1.5 Off-chip DRAM** — **working**
  - Current modeled bandwidth: 64 GB/s; access latency: 100 ns.
  - Bandwidth is **HARDWARE-ASSUMED**, not a silicon measurement.
- **H1.6 Double buffering** — **introduced**
  - One scratchpad buffer can feed compute while another is filled from DRAM.
  - Cross-link: H3.8 schedules the actual overlap and waits.
- **H1.7 Quantized arithmetic support** — **introduced**
  - Distinguish storage precision, arithmetic precision, scale metadata, and
    whether lower precision changes throughput or only bytes.

### H2. Workload shape and hardware utilization

**Understanding:** working

- **H2.1 Batch-one GEMV** — **working**
  - Logical shape resembles `[1, K] x [K, M]`.
  - Voyager classifies this as fully connected/GEMV and maps it to the vector
    unit. This is a compiler mapping fact, not a universal hardware law.
  - Code: Voyager
    [`node_info.py`](../../voyager/voyager-compiler/src/voyager_compiler/codegen/node_info.py)
    `is_fully_connected`.
- **H2.2 Multi-position GEMM** — **working**
  - Logical shape resembles `[N, K] x [K, M]`.
  - Multiple speculative positions provide a second matrix dimension and can
    occupy the matrix unit.
- **H2.3 Width-64 utilization knee** — **working**
  - Current reports remain nearly flat through roughly 64 positions and rise
    above that. The connection to the 64-wide mapping is understood at a high
    level; exact tiling and pipeline behavior remain under H3.5-H3.8.
- **H2.4 Attention and context length** — **introduced**
- **H2.5 Array padding and partial utilization** — **unvisited**
- **H2.6 Batch size and continuous batching** — **unvisited**

### H3. Voyager compiler pipeline

**Understanding:** working

```text
H3.1 component definition and fixed shapes
  -> H3.2 torch.export static graph
  -> H3.3 PT2E quantization and calibration
  -> H3.4 graph transformation, padding, layout, fusion
  -> H3.5 tile selection
  -> H3.6 bufferization and explicit DMA
  -> H3.7 memory planning and instruction generation
  -> H3.8 analytical resource scheduling
  -> H3.9 cycles and traffic reports
```

- **H3.1 Define one fixed hardware component** — **working**
  - Example: one decoder layer plus `lm_head` at width `N`.
  - Code: [`tools/voyager_milestone1_decode_sweep.py`](../tools/voyager_milestone1_decode_sweep.py),
    `DecodeStepWrapper`.
  - Important boundary: the compiler does not compile the Python generation
    loop or data-dependent Medusa acceptance.
  - **H3.1.1 `q_proj` logical operation** — **working**
    - Input for one Vicuna token after the attention RMSNorm:
      `x.shape = [batch=1, positions=1, hidden=4096]`.
    - Learned weight matrix: `W_Q.shape = [4096 outputs, 4096 inputs]`.
      PyTorch computes `q = x W_Q^T`, so
      `q_i = sum_j x_j * W_Q[i,j]`.
    - One output number is one length-4096 dot product. All 4096 output
      numbers require `4096 * 4096 = 16,777,216` MACs per token.
    - The flat output is reshaped into 32 attention heads of 128 numbers:
      `[1,1,4096] -> [1,32,1,128]`.
    - Purpose: each 128-number query expresses what the current token-position
      seeks from the keys in one attention head. It is not yet an attention
      probability; dot products with keys and softmax create those weights.
    - Code: installed Transformers `LlamaAttention.q_proj` declaration and
      `forward` call in `modeling_llama.py`, lines 238-262.
    - Cross-links: H2.1 (batch-one GEMV), H3.5 (128-output/head tile), and H3.8
      (cycle scheduling for that tile).
- **H3.2 Export to a static tensor graph** — **introduced**
  - Python modules become primitive tensor operations with fixed shapes.
  - Open details: graph inputs, static KV buffers, shape propagation, and why
    multi-layer export currently fails.
- **H3.3 Quantize and calibrate the graph** — **working**
  - Current compiler results already use the Sphinx NF4/INT6-like scheme.
  - Quantization changes tensor storage, adds scale metadata and conversion
    operations, and may affect tiling.
  - Cross-links: X3 connects hardware latency with software acceptance/quality.
- **H3.4 Transform, pad, lay out, and fuse operations** — **introduced**
  - Voyager entry point:
    [`voyager_compiler/__init__.py`](../../voyager/voyager-compiler/src/voyager_compiler/__init__.py),
    `transform`.
- **H3.5 Search for tiles that fit the scratchpad** — **introduced**
  - Candidate tiles are evaluated for capacity, latency, traffic, and reuse.
  - This is the next planned zoom-in branch.
  - **H3.5.1 N=1 `q_proj` physical tile payload** — **working**
    - One tile produces 128 query outputs from all 4096 input coordinates.
    - Dynamic input codes: `4096 * 4 bits = 2048 B`; loaded once and reused
      across all 32 output tiles.
    - Dynamic input scales: `4096 / 64 blocks * 1 B = 64 B`; also loaded once.
    - Static weight codes per tile: `128 * 4096 * 4 bits = 262144 B`;
      a different slice is streamed for each output tile.
    - Static weight scales per tile:
      `128 rows * (4096 / 64 blocks) * 1 B = 8192 B`.
    - Output per tile: `128 FP16 values * 2 B = 256 B`.
    - Each four-bit NF4 code indexes a 16-entry codebook; Voyager programs the
      codebook into the instruction as immediate data rather than charging a
      DRAM transfer. Vicuna `q_proj` has no bias payload.
  - **H3.5.2 N=1 `q_proj` inner execution loop** — **working**
    - The 128 outputs are modeled as two 64-lane output groups. For each group,
      the accelerator walks across all 4096 input coordinates: one input is
      broadcast while 64 distinct weights feed 64 output accumulators.
    - Ideal accounting is `2 groups * 4096 K steps = 8192 cycles`, equivalent
      to `524288 MACs / 64 lanes`.
    - Every quantized code is mathematically interpreted with its block scale,
      but a new scale is not calculated or loaded for every element. One input
      scale and 64 per-output weight scales are reused for a 64-coordinate K
      block before the next scales are selected.
    - Equivalent block equation:
      `q_i += (sx_b * sw_i,b) * sum_r(code_x[b,r] * code_w[i,b,r])`, after
      codebook lookup. Each of the 64 differently scaled block contributions
      must be combined into the output accumulator.
    - **Model caveat:** the eager `linear_mx` reference expands scales and
      multiplies decoded elements before `aten.linear`, but Voyager's analytical
      latency counts only the linear anchor's MACs plus launch/utilization. It
      charges scale storage and DMA, not separate codebook/scaling arithmetic
      cycles. The precise Sphinx scale datapath and accumulator rounding remain
      **OPEN**.
  - **H3.5.3 N=1 `q_proj` cycle-to-latency ledger** — **working**
    - One tile: `524288 MACs / 64 lanes = 8192` useful compute cycles, plus 64
      fixed launch/pipeline cycles, giving 8256 cycles = 8.256 us at 1 GHz.
    - First-tile startup DMA: input codes 132 + weight codes 4196 + input scales
      101 + weight scales 228 = 4657 cycles.
    - During each 8256-cycle compute tile, the single DRAM resource performs
      the next weight-code load (4196), next weight-scale load (228), and prior
      output store (104): 4528 cycles, which fits under compute.
    - Complete isolated projection in the current trace:
      `4657 startup + 32*8256 compute + 104 final store = 268953 cycles =
      268.953 us`.
    - This is an elapsed critical-path ledger, not a sum of every event. The
      DMA events hidden beneath compute still consume bandwidth but add no
      steady-state elapsed cycles.
- **H3.6 Bufferize the graph and insert explicit DMA** — **introduced**
  - Logical tensor operations become loops over scratchpad tiles, asynchronous
    copies, waits, compute launches, and stores.
- **H3.7 Plan memory and emit accelerator instructions** — **introduced**
- **H3.8 Schedule matrix, vector, DRAM, and control resources** — **working**
  - Each event starts only after its dependencies are ready and its resource is
    free. Asynchronous DMA can overlap compute; waits reconcile them.
  - Code: Voyager
    [`reporting/scheduler.py`](../../voyager/voyager-compiler/src/voyager_compiler/codegen/reporting/scheduler.py).
  - **H3.8.1 Compute-event duration** — **working**
    - Count tile MACs/operations, divide by the mapped resource's ideal issue
      capacity, then adjust for modeled utilization.
  - **H3.8.2 DRAM-event duration** — **working**
    - `ceil((access_latency_ns + bytes / bandwidth_GBps) * frequency_GHz)`.
    - At 64 GB/s and 1 GHz, the streaming term is `bytes / 64` cycles and each
      separate `async_copy` pays a fixed 100-cycle access latency.
    - Bytes and duration are therefore linearly related but not proportional:
      transaction count matters, and scheduled program latency can be smaller
      than the sum of DMA durations when transfers overlap compute.
  - **H3.8.3 Event start and end cycles** — **working**
    - Start after both dependencies and the required resource are available;
      `end = start + duration`.
  - **H3.8.4 Asynchronous overlap and semaphores** — **working**
    - DMA can proceed without advancing the program clock. A later wait raises
      the program clock only when the required transfer has not finished.
  - **H3.8.5 Critical path and total latency** — **introduced**
    - Total latency is the completion time of the dependency/resource schedule,
      not the sum of all event durations.
- **H3.9 Produce CSV, XLSX, and Perfetto reports** — **working**
  - CSV gives totals; XLSX exposes operations and event formulas; Perfetto
    shows the resource timeline.
  - Current target sweep:
    [`decode_sweep.csv`](../voyager_out/milestone1_64gbs_current/decode_sweep.csv).

### H4. Cost models for project components

**Understanding:** introduced

- **H4.1 Ordinary target decode, N=1** — **working**
  - **H4.1.1 Current compiled artifact scope** — **working**
    - The verified artifact is one Vicuna decoder layer plus `lm_head`, not the
      complete 32-layer model. It reports `5,800,459 cycles = 5.800459 ms`.
    - The wrapper omits Vicuna's final `model.norm`; a true multi-layer export
      is currently blocked. Therefore a full-model number is an extrapolation,
      not a directly compiled result or silicon measurement.
  - **H4.1.2 Speed-of-light floor for that artifact** — **working**
    - Executed major MACs at static cache length 640:
      one layer linears 202,375,168 + attention 5,242,880 + logits 131,072,000
      = 338,690,048 MACs.
    - N=1 GEMV maps to 64 vector lanes, so the major-MAC compute floor is
      `338,690,048 / 64 = 5,292,032 cycles = 5.292032 ms`.
    - Measured report traffic is `189,760,780 read + 9,945,588 write =
      199,706,368 B`; perfect streaming at 64 B/cycle is `3.120412 ms`.
    - Perfect compute/DRAM overlap gives `max(5.292032, 3.120412) =
      5.292032 ms`; the scheduled 5.800459 ms is 1.096x that floor.
  - **H4.1.3 Scheduled component ledger** — **working**
    - Input quantization/norm 0.003513 ms; Q/K/V projections 0.268953 ms each;
      RoPE + KV handling + attention 0.507747 ms; O projection 0.268989 ms;
      residual/post norm 0.003513 ms; gate 0.714777 ms; up/SwiGLU 0.714979 ms;
      down/residual 0.715077 ms; `lm_head` 2.065005 ms.
    - These are non-overlapping elapsed intervals cut from the Perfetto
      schedule, so they sum to 5.800459 ms. Each interval includes its visible
      DMA, waits, compute, and final drain; it is not compute duration alone.
  - **H4.1.4 Transparent full-model extrapolation** — **introduced**, **OPEN**
    - At 32 layers, the same shape arithmetic gives 6,774,849,536 MACs and a
      vector compute floor of 105.857024 ms. Scaling the measured per-layer and
      `lm_head` traffic gives 4,293,418,560 B / 64 GB/s = 67.084665 ms.
    - The speed-of-light roof is therefore about 105.86 ms. Scaling the current
      scheduled layer interval gives about 121.60 ms, or 1.149x the floor.
    - Do not quote 121.60 ms as an actual full-model result: layer-to-layer
      scheduling/reuse, final norm, KV accounting, and the export bug remain.
  - **H4.1.5 Prefill-versus-decode shape distinction** — **working**
    - Prefill with S query positions performs full `S x S` attention and may
      compute logits at all S positions. Cached N=1 decode has one query against
      S cached keys/values, so attention work is `O(S)`, not `O(S^2)`, and it
      computes one position's logits. A caption mentioning full `S^2` attention
      and all-position logits must be read as applying to the prefill profile.
- **H4.2 Target tree verification, N nodes** — **working**
- **H4.3 Medusa head evaluation, P positions** — **working**,
  **VOYAGER-MODELED**
  - A real Medusa step must add `head_cycles(P)` to target verification cycles.
    Reports now exist for P={1,4,8,16,32,64} under
    `voyager_out/milestone3_64gbs_current` on Voyager `2fc1428`.
  - Five Vicuna Medusa heads contain 739,246,080 linear MACs at P=1: per head,
    one `4096x4096` residual projection plus one `4096x32000` vocabulary
    projection. At the N=1/P=1 64-lane GEMV mapping, the major-MAC floor is
    `739246080 / 64 = 11.550720 ms`, not the old 0.18 ms estimate that divided
    by matrix-array peak.
  - NF4 codes plus one FP8 scale per 64 weights are about 381,173,760 bytes,
    giving a perfect-streaming floor of 5.955840 ms at 64 GB/s. Thus P=1 heads
    are compute-bound under the current vector mapping before launch overhead.
  - Current code evaluates heads at all P=N verified positions at
    `medusa_speculative_decoder.py:1091`, then carries one position at :1163.
    A proposed reordering evaluates only the accepted final position, P=1. It
    does not remove the need to stream all five heads' weights once per step.
  - At P=1 the 739M MACs use 64 vector lanes, while at
    P=64 there are 64x as many MACs but a full 4096-MAC/cycle matrix array. Both
    endpoints therefore have the same ideal compute floor, about 11.55 ms.
    Voyager reports 11.686 ms at P=1 and 12.798 ms at P=64: reordering saves
    only 1.113 ms, not the old ~11 ms claim. The old 0.18 ms P=1 estimate
    incorrectly applied matrix-array peak throughput to a GEMV shape.
  - Affine uint2 reduces reported head-weight traffic from 381.2 MB to 205.3 MB
    but lowers through explicit FP16 dequantization. It costs 21.925 ms at P=1
    and 12.743 ms at P=64. Lower storage precision is not automatically higher
    throughput without a native low-bit operator and favorable tiling.
- **H4.4 EAGLE drafter frontier, P positions** — **introduced**
- **H4.5 Assisted draft-model step** — **introduced**
- **H4.6 KV-cache gather/compaction** — **unvisited**, evidence **OPEN**
- **H4.7 Controller and data-dependent acceptance work** — **unvisited**
  - Includes top-k extraction, tree construction/indexing, posterior comparison,
    accepted-path selection, KV gather/compaction, and next-step state updates.
    These are absent from both the baseline decode graph and the standalone
    Medusa-head graph; their Sphinx latency remains unpriced.
- **H4.8 Prefill and end-to-end request latency** — **unvisited**
- **H4.9 Combined Medusa step** — **working**, mixed evidence
  - The target artifact is one layer plus LM head, so raw target cycles cannot
    be directly added to the full five-head stack. The transparent combination
    is `32 * traced layer interval + traced lm_head interval + compiled heads`.
  - With measured greedy tokens/step, current-code P=N heads peak at 1.872x for
    N=32; selected-position P=1 heads peak at 1.881x. These are
    **GPU-MEASURED acceptance + VOYAGER-MODELED components + ANALYTICAL
    full-model extrapolation**, not Sphinx wall-clock measurements.
  - Details: [`voyager_medusa_results_2026-08-12.md`](voyager_medusa_results_2026-08-12.md).

### H5. Compiler and hardware uncertainties

**Understanding:** introduced

- **H5.1 Full multi-layer export failure** — **introduced**, **OPEN**
- **H5.2 `dram_kv_bytes = 0` reporting problem** — **introduced**, **OPEN**
- **H5.3 Assumed 64 GB/s sustainable bandwidth** — **introduced**, **OPEN**
- **H5.4 Physical scratchpad size/configuration match** — **introduced**, **OPEN**
- **H5.5 Whether silicon GEMV matches Voyager's 64-lane mapping** — **working**, **OPEN**
- **H5.6 Analytical schedule versus measured silicon latency** — **introduced**, **OPEN**

---

## S. Software and speculative decoding

**Understanding:** algorithmic overview solid; project implementations working

### S1. Ordinary autoregressive baseline

**Understanding:** solid at algorithm level

- **S1.1 Prefill prompt and create target KV cache** — **solid**
- **S1.2 Run one target step per output token** — **solid**
- **S1.3 Choose a token and update cache** — **solid**
- **S1.4 Define the baseline output and arithmetic** — **working**
  - Cross-link: X6, because block verification can change floating-point
    arithmetic even when the algorithm is theoretically lossless.

### S2. Common speculative-decoding structure

**Understanding:** solid at algorithm level

- **S2.1 Propose several future-token candidates** — **solid**
- **S2.2 Verify proposals using the target** — **solid**
- **S2.3 Accept a target-endorsed prefix/path** — **solid**
- **S2.4 Append accepted tokens plus correction/bonus token** — **solid**
- **S2.5 Retain only valid KV states** — **working**
- **S2.6 Repeat until EOS or token cap** — **working**

### S3. Medusa

**Understanding:** working

- **S3.1 Target hidden state feeds multiple Medusa heads** — **introduced**
- **S3.2 Heads predict rank-indexed future-token candidates** — **introduced**
- **S3.3 Candidate paths form a prefix-closed tree** — **introduced**
- **S3.4 Target verifies all tree nodes in one forward** — **working**
- **S3.5 Posterior evaluation chooses the longest accepted path** — **introduced**
- **S3.6 Selected tree KV entries are compacted into linear history** — **introduced**
- **S3.7 Greedy versus typical/nucleus acceptance** — **introduced**
- **S3.8 EOS within an accepted block** — **introduced**, known code issue
- **S3.9 Tree-size and candidate-choice design** — **unvisited**
- Implementation: [`decoders/medusa_speculative_decoder.py`](../decoders/medusa_speculative_decoder.py).

### S4. EAGLE

**Understanding:** introduced

- **S4.1 Feature/token-pair drafter input** — **introduced**
- **S4.2 Sequential depth expansion with parallel frontier widths** — **introduced**
- **S4.3 Static candidate tree** — **introduced**
- **S4.4 Target tree verification and feature carry** — **introduced**
- **S4.5 Drafter-cache maintenance** — **unvisited**
- **S4.6 EOS handling issue in stored experiment** — **working**
- Implementation: [`decoders/eagle_speculative_decoder.py`](../decoders/eagle_speculative_decoder.py).

### S5. Draft-model assisted decoding

**Understanding:** introduced

- **S5.1 Sequential draft token generation** — **introduced**
- **S5.2 Parallel target verification of draft block** — **introduced**
- **S5.3 Prefix-match acceptance and bonus/correction token** — **introduced**
- **S5.4 Assistant and target cache maintenance** — **unvisited**
- Implementation:
  [`decoders/stripped_down_llama_assisted_decoder.py`](../decoders/stripped_down_llama_assisted_decoder.py).

### S6. Software measurement and correctness

**Understanding:** working

- **S6.1 Run fixed prompts and record every speculative step** — **working**
- **S6.2 Aggregate output tokens / speculative steps into `tau`** — **working**
- **S6.3 Separate global aggregation from per-prompt statistics** — **introduced**
- **S6.4 Compare greedy output with ordinary baseline** — **working**
- **S6.5 Measure quality for non-lossless sampling variants** — **introduced**
- **S6.6 Control prompts, turns, categories, seeds, and token caps** — **introduced**
- Runner: [`tools/run_medusa_mtbench.py`](../tools/run_medusa_mtbench.py).
- Component exporter: [`tools/export_component_log.py`](../tools/export_component_log.py).

---

## X. Cross-domain interfaces

These are edges between the two main branches, not a third independent domain.

### X1. Predicted Sphinx speedup

**Understanding:** working

```text
tau      = output tokens appended / speculative steps      <- S6
C1       = cycles for one ordinary target step             <- H4.1
Cspec    = sum(component count x compiled component cost)  <- S3/S4/S5 + H4

predicted speedup = tau x C1 / Cspec
```

Important distinction: this is a composition of **GPU-MEASURED** algorithm
behavior and **VOYAGER-MODELED** component cycles. It is not measured Sphinx
wall-clock speedup.

### X2. Software step to hardware component accounting

**Understanding:** introduced

```text
decoder trace
  -> identify component invocations and tensor widths
  -> look up or compile each component cost
  -> sum them into Cspec
```

This interface decides whether important work such as Medusa heads, EAGLE
depths, KV gathers, or cache updates has been omitted.

### X3. Quantization affects both branches

**Understanding:** working

- Hardware: changes bytes, tile capacity, conversions, and sometimes supported
  throughput.
- Software: can change target logits, candidate ranking, acceptance, generated
  output, and quality.
- Current state: latency uses a quantized compiler model, while acceptance was
  measured using GPU FP16/BF16 arithmetic.

### X4. Tree width and shape

**Understanding:** working

- Software side: a larger tree changes the chance and length of acceptance.
- Hardware side: N changes GEMV/GEMM classification, utilization, activation
  traffic, and number of tiles.

### X5. Context and KV state

**Understanding:** introduced

- Software side: accepted paths require cache selection and compaction.
- Hardware side: context length changes attention and KV traffic.
- Current compiler report's zero KV category makes this connection **OPEN**.

### X6. Losslessness versus deployed arithmetic

**Understanding:** working

- Algorithmic verification can be lossless relative to its target logits.
- Different batch shapes, kernels, or quantization can produce different target
  logits from a sequential baseline.
- The paper must distinguish mathematical losslessness, verifier-relative
  losslessness, and empirical token identity.

---

## Active focus and next zoom

**Current focus:** H4.9, reconciling target verification, Medusa-head schedules,
measured acceptance, and the limits of the 32-layer extrapolation.

**Current concrete example:** one N=1 Vicuna `q_proj` tile.

```text
tile MACs                    = 524,288
mapped compute resource     = 64-lane vector unit
ideal cycles                = 524,288 / 64 = 8,192
modeled utilization         = 0.99225
effective compute duration  = ceil(8,192 / 0.99225) = 8,256 cycles

quantized weight-tile load  = 262,144 bytes
DRAM duration               = 100 + 262,144 / 64 = 4,196 cycles
```

The next weight tile loads while the current tile computes. The operation is
therefore compute-limited in steady state: roughly 8,256 cycles per tile, not
8,256 + 4,196. This example is **VOYAGER-MODELED**.

**Following zoom:** Trace this `q_proj` example forward through:

```text
H3.1.1 normalized hidden vector -> 32 query vectors
  -> H3.2 exported operation and tensor shapes
  -> H3.3 quantized weights, activations, and scales
  -> H3.4 fused compiler node
  -> H3.5 selected tile dimensions
  -> H3.6 DMA/load/compute/store loop
  -> H3.8 scheduled resource events and cycles
  -> X1 contribution to speculative-step cost
```

### Active questions

1. What exactly is a logical tensor versus a physical tile?
2. What data for `q_proj` resides in DRAM, scratchpad, and local PE buffers?
3. How does Voyager choose tile dimensions under the scratchpad constraint?
4. How are quantized values and their block scales loaded and consumed?
5. What makes N=1 use the GEMV path and N=64 use the GEMM path?
6. Which transfers overlap `q_proj` compute, and which waits land on the
   critical path?

## Reconciliation log

- **R1 — “The chip is 8.192 TOPS” versus “N=1 uses about 64 MACs/cycle.”**
  - The first is absolute array peak; the second is the current Voyager mapping
    for a batch-one GEMV shape. Physical peak, achievable shape utilization,
    and compiler mapping are distinct.
- **R2 — “Four-bit weights are four times smaller than FP16” versus “four-bit
  inference is not automatically four times faster.”**
  - Weight-transfer time can fall by four, while total completion time is set by
    the critical path containing compute, transfers, waits, and conversions.
- **R3 — “The compiler includes quantization” versus “quantized performance is
  not fully validated.”**
  - Voyager models the quantized hardware graph and traffic. The current GPU
    acceptance and quality experiments do not use the same deployed quantized
    arithmetic.
- **R4 — “The report contains thousands of event durations” versus “total
  latency is 5.8 million cycles, not their sum.”**
  - Independent resources and asynchronous DMA overlap. Total latency follows
    dependency/resource availability and is the schedule's critical-path
    completion time.

## Change log

- **2026-08-11:** Initial project-rooted map created. Added the Sphinx/hardware
  and software/speculative-decoding branches, cross-domain interfaces, current
  understanding overlay, compiler code anchors, and the planned `q_proj` trace.
- **2026-08-11:** Focused H3.8 on Voyager's resource scheduler and recorded the
  first concrete N=1 `q_proj` tile: 8,256 compute cycles overlapping a 4,196-cycle
  quantized weight-tile load.
