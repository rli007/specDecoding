# Voyager / Sphinx: why quantization helps decode more than verification

**All timing, traffic, occupancy, and utilization numbers here are compiler estimates, not silicon or GPU measurements.** No new compiler runs were launched. Scope: the Llama-3.1-8B target in the saved September 29 campaign. The numbered parts follow your requested order.

[Trace viewer](trace_viewer.html) · [All-kernel rankings](part2_all_kernels.md) · [Figures](part5_figures_viewer.md)

## Reading conventions and hardware vocabulary

I call Voyager's `mma` resource the **MU**: Sphinx's 64×64 **systolic array**, a grid that passes operands between neighboring arithmetic cells in a regular, staggered rhythm. A **PE**, or processing element, is one such cell; here its peak is one multiply–accumulate per cycle. I call Voyager's `vector` resource the **MVU**, using the requested equivalence to Sphinx's 128-lane matrix–vector unit. The hardware document also lists a separate general Vector Unit; whether Voyager's single `vector` resource correctly represents both physical functions is an open question in Part 3. [Hardware source](/Users/rli7/Desktop/specDecoding/docs/sphinx_hardware_parameters.md), “Presentation-stated hardware” and “Voyager mapping”; run `hardware.pe_array_size`, `hardware.vector_unit_width`.

A **tile** is a rectangular subset of a tensor computed or transferred together. A **chunk** here is one outer DRAM tile, potentially containing many smaller MU tiles. The **scratchpad** is explicitly managed on-chip storage: the compiler chooses what to keep there. A **bank** is a separately addressed part of that storage with a limited-width access port. **Double buffering** reserves two storage slots so one holds current work while the other receives the next chunk. These runs set `scratchpad_size=2097152`, `num_banks=16`, `bank_width=128` bytes, and both buffering flags true. The bank capacity is consequently 131072 bytes. These are run configuration values, not all presentation-stated specifications. [NF4 N7 operations](/Users/rli7/Desktop/specDecoding/research/specmquant_20260929/runs/target_nf4_n7/operations.json), `hardware`; [hardware source](/Users/rli7/Desktop/specDecoding/docs/sphinx_hardware_parameters.md), “Unknowns”.

A **loop partition** assigns a dimension across physical PEs. **Loop blocking** divides its remaining iterations into groups that fit each storage level. **Loop order** says which group varies fastest: this determines which operands can stay put and be reused. In this source, `IC` is the reduction/input-feature dimension, `OC` the output-feature dimension, and `OX` represents token rows for a linear operation. Level 0 is the PE partition; levels 1 and 2 organize on-chip reuse; level 3 counts outer DRAM chunks. An order rank of 0 means innermost. See `tiler.py:_extent`, `_l3_blocks`, `_l3_loads`.

A resource is **bound** when its service demand limits the rate at which repeated work can finish. Voyager's printed `bound` is a particular period-based comparison, explained below; `compute` includes local operand movement and cannot be read as “all multipliers saturated.”

**Source notation.** `O(run)` means `runs/run/operations.json` under the source root `/Users/rli7/Desktop/specDecoding/research/specmquant_20260929`; `A(run)` means the entry with that `name` in [analysis.json](/Users/rli7/Desktop/specDecoding/research/specmquant_20260929/analysis.json). Each table states its source fields once for all cells. A kernel name in a table is the exact lookup key unless a stated prefix is shortened. Times use the recorded 1 GHz frequency: 1,000,000 cycles = 1 ms. Full-target values multiply only decoder-block spans by 32; head and setup run once. Source: each run's `summary.json:probe_layers,extrapolated_layers,extrapolation`; [analyze.py](/Users/rli7/Desktop/specDecoding/research/specmquant_20260929/analyze.py):`one`.

## Part 1 — Read the cost model

### What is, and is not, saved

The requested exports save `operations[].detail` tile shapes, `ideal_cycles`, `utilization`, `count`, and `total_compute_cycles`; they also save events and folds. **They do not save `mapping.loop_partitionings`, `mapping.loop_blockings`, `mapping.loop_orders`, or `bank_groups`.** The N7 workbook has Summary, Kernels, Operations, Events, and Architecture sheets; none contains those mapping objects. The log contains no mapping dump. `signature_text` even prints `grid=()`, so it is not a substitute for the lost mapping.

Consequently I can reproduce the exact 946,400-cycle charge, identify its dominant 66-cycle mechanism, and give the dimensions the hidden mapping must satisfy. I cannot truthfully quote the *actual* full internal blocking/order arrays or independently assign the final few cycles among fill/skew/drain/bank sharing. Those details are **unknown from the existing runs**. I will not manufacture them or run the compiler to recover them. This is the one missing input to the fully literal mapping reconstruction you requested.

### 1.1 What sets the minimum MU weight-tile time?

Source: [`codegen/transform/tiling/tiler.py`, lines 1107–1107, 1109–1114, 1116–1122](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/transform/tiling/tiler.py:1107).

```python
1107          sa_weight_loading_time = partitionings[le.IC][0] + 2
...
1109          first_non_ox_oy_index = 6
1110          for i in range(le.NUM):
1111              if i == le.OX or i == le.OY:
1112                  continue
1113              if orders[i][1] < first_non_ox_oy_index:
1114                  first_non_ox_oy_index = orders[i][1]
...
1116          weight_reuse_tile_size = 1
1117          for i in range(le.NUM):
1118              if orders[i][1] < first_non_ox_oy_index:
1119                  weight_reuse_tile_size *= blockings[i][1]
1120          weight_reuse_tile_time = max(
1121              sa_weight_loading_time, weight_reuse_tile_size
1122          )
```

`blockings`, `orders`, and `partitionings` are the selected mapping, not tensor values. `partitionings[IC][0] + 2` charges the input-feature partition plus two cycles to ingest a weight tile. With a 64-row reduction partition, this is 66 cycles. The **+2 is hard-coded**, and no dtype appears in this expression.

`first_non_ox_oy_index` finds the first non-spatial loop at level 1. Only spatial loops inside that boundary can reuse the same weight tile without changing its weights. The product of their blocking factors is `weight_reuse_tile_size`, physically the number of token/spatial rows served while those weights stay resident. `max(load, reuse)` assumes internal loading and row processing overlap: it charges whichever takes longer. At a reuse length below 66, adding rows need not increase this term. The sentinel `6` and the order rule are source decisions; mappings can change through tiling constraints/configuration, but changing the timing law requires source changes.

### 1.2 How are internal passes accumulated?

Source: [`codegen/transform/tiling/tiler.py`, lines 1124–1129, 1176–1179, 1227–1229](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/transform/tiling/tiler.py:1124).

```python
1124          num_remaining_l1_tiles = 1
1125          for i in range(le.NUM):
1126              if orders[i][1] >= first_non_ox_oy_index:
1127                  num_remaining_l1_tiles *= blockings[i][1]
1128          num_remaining_l1_tiles *= blockings[le.IC][2]
1129          computation_l1_time = weight_reuse_tile_time * num_remaining_l1_tiles
...
1176          l2_blocks = 1
1177          for i in range(le.NUM):
1178              if i != le.IC:
1179                  l2_blocks *= blockings[i][2]
...
1227          block_time = max(
1228              computation_l1_time, self._bank_cycles(words, bank_groups)
1229          )
```

The first product counts level-1 loops that cannot share one weight tile; multiplying by `blockings[IC][2]` adds the outer on-chip reduction passes. Their count times `weight_reuse_tile_time` is `computation_l1_time`.

`l2_blocks` multiplies outer on-chip loops except the reduction, already counted above. `block_time` compares the MU's service against the busiest scratchpad bank's service. Thus an MU event can be long because of **bank traffic**, even when 66-cycle weight ingestion is not the limiting subterm. The `max` rules are hard-coded; buffer sizes, bank width/count, and array shape can change the chosen operands of the max.

### 1.3 What are the extra cycles around the steady passes?

Source: [`codegen/transform/tiling/tiler.py`, lines 1264–1278](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/transform/tiling/tiler.py:1264).

```python
1264          buffer_fill = self._bank_cycles(loads, bank_groups)
1265          skew = partitionings[le.IC][0] + partitionings[le.OC][0] - 2
1266          drain = (
1267              output_size * vector_beats
1268              if self.double_buffered_accum_buffer
1269              else 0
1270          )
1271          overhead = buffer_fill + skew + drain
1272          steady = l2_blocks * block_time
1273  
1274          if not self.double_buffered_l2:
1275              return steady + overhead
1276  
1277          normalize_factor = self._l3_blocks(mapping) if num_k == 1 else num_k
1278          return steady + overhead / normalize_factor
```

`buffer_fill` prices the first L1 operand loads, which have no previous computation to overlap. `skew = IC_partition + OC_partition - 2` models propagation across the array; its `-2` is hard-coded. `drain` counts finished-output vectors times bus beats when the accumulator is double buffered. `steady` is the repeated block work.

With single-buffered L2, every priced step pays the overhead directly. With double-buffered L2, the model spreads it over all outer chunks when the reduction is whole (`num_k == 1`), or over the reduction chunks otherwise. This amortization is a model rule, not a separately observed event. Buffering is configurable; the amortization rule is source code. The later reporting ceil converts fractional amortized cycles to whole cycles.

### Exact gate-projection accounting, with the missing mapping made explicit

Source for this table: `O(target_nf4_n7).operations[key="model_model_layers_0_mlp_gate_proj_fused"]`, and the matching `kernels[]` row.

| Quantity | Value | Interpretation |
|---|---:|---|
| Input / weight / output shapes | `[1,7,4096]` / `[4096,256]` / `[1,7,256]` | One outer compute invocation |
| Weights per chunk | 4096×256 = 1,048,576 | Derived from `detail.weight` |
| Outer chunks | 56 | `count`, also `trip_count` |
| MACs per chunk | 7,340,032 | `detail.macs` |
| Ideal MU cycles | 1,792 | `ideal_cycles` = MACs / 4096 PEs |
| Charged cycles per chunk | 16,900 | `kernels.analytic_per_iteration`; `records.end-start` |
| Utilization | 10.603595% | `utilization` = 1792 / 16900 |
| Compute service across chunks | **946,400 cycles** | `total_compute_cycles` = **56×16,900** |
| Whole kernel span | 955,635 cycles | `kernels.span`, including exposed transfers |

A 4096×256 chunk contains `(4096/64)×(256/64) = 256` full 64×64 weight tiles. If their row reuse fits under the ingestion limit, the steady term is **256×66 = 16,896 cycles**. The saved charged result is **4 cycles higher per chunk**. This agrees with the source's amortized fill/skew/drain and ceiling structure. It is **not enough evidence to uniquely identify those subterms**: the missing bank partition and L1/L2 split determine them. The full gate service is equivalently `56×16896 + 224 = 946400` cycles. Treat 224 as the difference from this reconstructed ingestion baseline, not as a directly recorded “drain” event.

The recoverable constraints on the hidden mapping are `p_IC×b_IC1×b_IC2=4096`, `p_OC×b_OC1×b_OC2=256`, and row extent 7, with 56 outer output chunks and a whole reduction in each chunk. The 64×64 partition interpretation explains the observed dominant term. **Which factors sit at level 1 versus level 2, and their exact order, remain unknown.** For example, putting four output-column passes at level 1 or splitting them across levels can preserve these outer shapes while changing fill/drain accounting.

At N=60 the saved charge is **16,904**, not exactly 16,900: `O(target_nf4_n60).operations[gate].total_compute_cycles=946624`, `count=56`, `ideal_cycles=15360`, `utilization=0.9086760306272501`. Its 90.867603% utilization rises because more useful rows occupy almost the same charged time. This is a step-shaped tile cost, not an eightfold increase in MU service.

### 1.4 Does vector_cycles price the N=1 GEMV?

Source: [`codegen/transform/tiling/tiler.py`, lines 1292–1306](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/transform/tiling/tiler.py:1292).

```python
1292          blockings = mapping.loop_blockings
1293          output_size = 1
1294          for loop in [le.OC, le.OY, le.OX]:
1295              output_size *= blockings[loop][1] * blockings[loop][2]
1296          oc_dim = mapping.loop_partitionings[le.OC][0]
1297          widths = [self.output_dtype_width, self.accum_dtype_width]
1298          widths += [bits for _, bits in self.tail_specs]
1299          lane_bytes = max(widths) / 8 * oc_dim
1300          lanes = output_size * math.ceil(lane_bytes / self.dram_bandwidth)
1301          words = self._tail_words(mapping, 2)
1302          if blockings[le.IC][3] > 1 or self.staged_tail:
1303              words["scratch"] = self._bus_words(
1304                  output_size * oc_dim, self.accum_dtype_width
1305              )
1306          return max(lanes, self._bank_cycles(words, bank_groups))
```

**No: this function prices the vector tail of a matrix mapping**, particularly a split-reduction or staged tail. `output_size` counts output vectors in an outer tile; `oc_dim` is the mapped output-column partition. `max(widths)` uses the widest value touched, including partial sums and fused operands. `lane_bytes` is bytes per such vector. `ceil(lane_bytes / dram_bandwidth)` limits its rate using the DRAM-bandwidth-derived number even though the text describes local vector traffic. `_tail_words` and optional `scratch` add bank-port demand; the final max charges the slower path.

Here `dram_bandwidth` is already bytes/cycle, whereas `sram_bandwidth` elsewhere is bits/cycle. Changing the external bandwidth config therefore also changes this vector-tail cost. Decoupling those rates requires source/config-model changes. The N=1 GEMV instead uses the next two snippets.

### 1.5 How does GEMV become a per-tile compute charge?

Source: [`codegen/transform/tiling/cost.py`, lines 499–510](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/transform/tiling/cost.py:499).

```python
 499      lanes = config.vector_lanes
 500      ideal = math.ceil(math.prod(tile_sizes) / lanes)
 501      util = vector_op_utilization(node, lanes, bpc, ideal)
 502      compute = math.ceil(ideal / util)
 503  
 504      steps = math.prod(grid)
 505      if config.double_buffered_l2:
 506          latency = _sweep_cycles(dmas, steps, compute)
 507      else:
 508          latency = sum(count * cycles for cycles, count in dmas)
 509          latency += steps * compute
 510      return latency, traffic
```

`lanes` is the configured MVU width. `prod(tile_sizes)` counts this GEMV tile's MACs; divide by lanes and ceil for ideal arithmetic cycles. `vector_op_utilization` reduces that ideal rate. A second ceil creates the actual compute charge. `steps` includes batch and tile-loop counts. With double buffering the sweep overlaps DRAM with compute, including exposed ends; otherwise it adds all transfer and compute services. `gemv_op_tiling` chooses a tile using this same formula, so agreement between search and report is consistency, not independent validation.

### 1.6 Why is BF16 GEMV utilization about one quarter?

Source: [`codegen/transform/tiling/cost.py`, lines 127–132, 138–148](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/transform/tiling/cost.py:127).

```python
 127      anchor = get_anchor_node(node) or node
 128      if is_fully_connected(anchor):
 129          bound = bound_operands(node, node.meta.get("submodule"))
 130          weight = anchor.args[1]
 131          widths = [_node_dtype_bits(bound.get(weight, weight))]
 132      else:
...
 138      # A multi-output node contributes one width per output.
 139      bits = [b for w in widths for b in (w if isinstance(w, list) else [w])]
 140      total_bytes = vector_lanes * max(bits, default=16) / 8
 141      num_passes = OP_PASSES.get(anchor.target, 1)
 142      fetch_cycles = num_passes * math.ceil(total_bytes / bytes_per_cycle)
 143      util = min(1.0, 1.0 / fetch_cycles)
 144      if not ideal_cycles:
 145          return util
 146      return ideal_cycles / (
 147          ideal_cycles / util + num_passes * KERNEL_LAUNCH_OVERHEAD
 148      )
```

For a fully connected operation the formula inspects **weight width only**, after resolving the fused anchor to its real operand. Other vector operations use the widest allocated input/output. `total_bytes` is bytes in one lane group. `num_passes` is a hard-coded operation lookup; ordinary GEMV defaults to one. `fetch_cycles` is the number of cycles needed for that group at `bytes_per_cycle`. The reciprocal limits utilization, capped at one. Finally each pass adds 64 fixed cycles (`KERNEL_LAUNCH_OVERHEAD`, line 49), so small tiles have lower utilization.

NF4 gate N1: `128×4/8=64` bytes per group and 64 bytes/cycle give one fetch cycle. Its ideal 8192 cycles become `8192+64=8256`, giving **99.224806%**. BF16 gate N1 uses a different tile: `[1,1,16]×[14336,16]`, 229376 MACs, ideal 1792 cycles. A group contains `128×16/8=256` bytes, hence four fetch cycles. Charge `4×1792+64=7232`; utilization `1792/7232=24.778761%`. Sources: respective `operations[gate].detail,ideal_cycles,utilization`; BF16 has one bare and 255 fused reduction invocations, each at that rate.

The bandwidth is **the DRAM config reused as a local vector-feed bandwidth**. Bank width is 128 bytes but does not set this denominator. This is why a precision-independent peak of 128 MACs/cycle does not imply precision-independent achieved compute service. The dtype, lane width and DRAM bandwidth are settings; using this rate for all vector feeding, weight-only sizing for GEMV, and the 64-cycle overhead are hard-coded rules.

### 1.6a Which vector pass counts are fixed in source?

Source: [`codegen/transform/tiling/cost.py`, lines 40–49](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/transform/tiling/cost.py:40).

```python
  40      torch.ops.aten.layer_norm.default: 4,
  41      torch.ops.aten.softmax.int: 3,
  42      torch.ops.quantized_ops.layer_norm.default: 4,
  43      torch.ops.quantized_ops.softmax.default: 3,
  44  }
  45  
  46  # Cycles a tile costs the vector unit whatever it holds: instruction issue and
  47  # pipeline fill/drain.  Fixed per tile, so a tile too small to amortise it is
  48  # dominated by overhead.
  49  KERNEL_LAUNCH_OVERHEAD = 64
```

The lookup assigns four passes to both layer-norm spellings and three to both softmax spellings. Other anchors use the default one-pass rule in line 141, including the standalone quantizer. `KERNEL_LAUNCH_OVERHEAD = 64` is charged per pass per invocation, not once per entire layer. These values encode assumed instruction/pipeline behavior and need source edits to change; increasing MVU lanes does not remove them. The `max(bits, default=16)` fallback in the preceding snippet assumes 16 bits if no widths are available; the saved typed kernels do not rely on that fallback.

### 1.7 Which shapes dispatch to the MVU?

Source: [`codegen/node_info.py`, lines 212–224](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/node_info.py:212).

```python
 212  def is_fully_connected(node: Node) -> bool:
 213      if is_linear(node):
 214          input_shape = node.args[0].shape
 215          return all(s == 1 for s in input_shape[:-1])
 216  
 217      if is_matmul(node):
 218          input_shape = node.args[0].shape
 219          if is_bmm(node):
 220              return input_shape[-2] == 1
 221          else:
 222              return all(s == 1 for s in input_shape[:-1])
 223  
 224      return False
```

For a linear, all input dimensions before the feature dimension must be one. For a batched attention matmul, only the row dimension `[-2]` must equal one, so many heads can still take the GEMV path. A non-batched matmul again requires every leading dimension to equal one. This is a shape test, **not simply the request batch size**: our request batch remains one at N7 and N60, but their token-row dimension is greater than one. Some setup kernels are exceptions to a blanket “all N1 work is GEMV” statement because their actual padded shapes have multiple rows.

### 1.8 Where does that shape test choose the tiler?

Source: [`codegen/transform/tiling/tiler.py`, lines 2196–2202](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/transform/tiling/tiler.py:2196).

```python
2196      # on the vector unit and has a search of its own.
2197      constraint = tiler.constraints.get(anchor)
2198      if is_fully_connected(anchor):
2199          counts = gemv_op_tiling(node, tiler.config, constraint)
2200          return gemm_batch + counts, None
2201  
2202      key, search = _prepare_search(node, tiler, constraint)
```

A fully connected anchor goes directly to `gemv_op_tiling` and returns its tile counts. Everything else eligible for matrix tiling continues into the Interstellar search. There is no cost-based MU-versus-MVU comparison here and no dispatch threshold flag. A shape-sensitive dispatch policy needs a compiler change, plus compatible builders and hardware support.

### 1.9 Where do bandwidth, access latency, and bank width enter?

Source: [`codegen/reporting/cost.py`, lines 85–89](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/reporting/cost.py:85).

```python
  85  def dram_cycles(n_bytes: int, cost: AcceleratorConfig) -> int:
  86      # GB/s == bytes/ns, so n_bytes / dram_bandwidth is the transfer time in ns;
  87      # add the access latency (ns) and convert to cycles with frequency (GHz).
  88      time_ns = cost.dram_access_latency + n_bytes / cost.dram_bandwidth
  89      return math.ceil(time_ns * cost.frequency)
```

Each DRAM event pays `dram_access_latency` in ns plus bytes divided by GB/s (numerically bytes/ns), then multiplies by GHz and rounds up. These three inputs are configuration fields. **Bank width does not enter this external-DRAM formula.** It enters scratchpad word counts, bank allocation/padding, and mapping feasibility. `hardware_config.py:109–114` defines `bytes_per_cycle = dram_bandwidth/frequency` and `access_latency_cycles = dram_access_latency*frequency`.

### 1.10 How are scale transfers and bank words charged?

Source: [`codegen/transform/tiling/tiler.py`, lines 1393–1401, 1754–1758](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/transform/tiling/tiler.py:1393).

```python
1393          lat = self.dram_access_latency_cycles
1394  
1395          def transfer(*sizes):
1396              """Cycles to move each of ``sizes`` as its own DMA: one fixed
1397              access latency apiece plus the bytes.  A microscaling operand's
1398              block scales are such a DMA -- a few hundred bytes, a whole
1399              latency."""
1400              sizes = [s for s in sizes if s]
1401              return len(sizes) * lat + sum(sizes) / self.dram_bandwidth
...
1754      sram_bandwidth = (
1755          tiler.config.bank_width * 8
1756          if tiler.config.bank_width
1757          else min(tiler.config.pe_array_size) * if_bits
1758      )
```

The search's `transfer` charges a fixed latency for each nonzero operand, including scales as a separate transfer. A packed NF4 weight chunk is 524288 payload bytes plus 16384 scale bytes. At the saved 64 GB/s and 100 ns latency the two costs are `100+524288/64=8292` and `100+16384/64=356`, totaling **8648 cycles**. These values are directly visible in N7 gate records 927–928. The full layer's gate weights contain 58720256 values, so the scale count is consistent with one byte per 64 weights; the scale format is specified in the hardware document and quantization setup, while event categories do not separately label scales.

The bank path converts configured bytes/port/cycle to bits/port/cycle with `bank_width*8`; absent that setting it falls back to an array-row-width rule. `_bus_words` (`tiler.py:888–895`) rounds operand bits to these bank words; `_bank_cycles` (`:873–886`) sums roles sharing a bank and takes the busiest bank. Thus 16 banks do not imply that one operand can consume all 16 ports simultaneously.

Your 33-cycle NF4 tile number is the **payload+scale bandwidth component**: `(2048+64)/64=33`. BF16's is `8192/64=128`. These exclude transfer startup. The actual DRAM operates on large chunks here; applying a separate 100-cycle startup to every internal 64×64 tile would be wrong.

### 1.11 How does reporting turn the mapping into utilization?

Source: [`codegen/reporting/cost.py`, lines 117–125, 181–183, 186–189](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/reporting/cost.py:117).

```python
 117      tiling = node.meta.get("interstellar_tiling")
 118      if "mma" in units and tiling is not None and ideal_cycles > 0:
 119          per_tile = node.meta["runtime_calculator"].matrix_cycles(
 120              tiling[0], node.meta.get("bank_groups")
 121          )
 122          return min(1.0, ideal_cycles / per_tile)
 123      return vector_op_utilization(
 124          node, cost.vector_lanes, cost.bytes_per_cycle, ideal_cycles
 125      )
...
 181          # (folds batch dims; works for linear / matmul / bmm).
 182          inp = _shape(anchor.args[0])
 183          macs = math.prod(out) * inp[-1]
...
 186          fc = is_fully_connected(anchor)
 187          divisor = vec_lanes if fc else mma_macs
 188          ideal = math.ceil(macs / divisor)
 189          units = ("vector",) if fc else matrix_units
```

For a mapped MU op, call `matrix_cycles` on the selected mapping and divide ideal cycles by that cost, capped at one. Otherwise use the vector formula. MAC count is output elements times reduction depth; ideal throughput is MVU lanes for the shape-selected GEMV and MU PE count otherwise. `OpInfo.analytic_cycles` then does `ceil(ideal_cycles/utilization)` (`reporting/model.py:70–73`). Utilization is a model-derived efficiency **within the compute event**, not compute-busy/whole-kernel-span and not measured PE activity. Comparisons across MU and MVU use different ideal denominators.

### 1.12 What does fused mean for occupancy?

Source: [`codegen/reporting/cost.py`, lines 149–152](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/reporting/cost.py:149).

```python
 149      # A fused submodule drives the vector unit too (its tail runs on the VU,
 150      # even a bare reshape); a bare matrix op occupies only the matrix unit.
 151      fused = isinstance(node.meta.get("submodule"), GraphModule)
 152      matrix_units = ("mma", "vector") if fused else ("mma",)
```

A fused kernel wraps an anchor operation and its surrounding tail in an FX `GraphModule`. The report reserves **both MU and MVU for the entire charged matrix event**, even when the tail is just a reshape, as the source comment explicitly states. It does not time every internal tail instruction separately or expose a fine-grained MVU release point. GEMV still chooses MVU only via the shape branch. This makes the summed MU+MVU busy time double-count simultaneous intervals; use the union for elapsed comparisons.

### 1.13 How is that reservation enforced?

Source: [`codegen/reporting/scheduler.py`, lines 165–167, 172–175, 188–190](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/reporting/scheduler.py:165).

```python
 165          op = self.get_op(node)
 166          units_free = [self._unit_free(u) for u in op.units]
 167          if self.in_commit:
...
 172              start = max(self.commit_now, *units_free)
 173          else:
 174              start = max(self.now, *units_free)
 175          end = start + op.effective_cycles
...
 188          self.records.append(rec)
 189          for u in op.units:
 190              self._occupy(u, end)
```

A committed asynchronous compute starts once dependencies and every claimed unit are free. Ordinary compute additionally waits for the program clock. `end` adds the op's whole charged duration. `_occupy` sets each claimed unit's availability to the same end. Therefore a fused tail need not actually perform MVU arithmetic throughout the interval for that interval to be reported MVU-busy. Changing this requires resource/stage modeling, not merely changing plot labels.

### 1.14 What does the printed bound actually compare?

Source: [`codegen/reporting/summary.py`, lines 49–55, 117–122](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/reporting/summary.py:49).

```python
  49      @property
  50      def bound(self) -> str:
  51          if not self.period_cycles:
  52              return ""
  53          if self.compute_per_period >= self.dram_per_period:
  54              return "compute"
  55          return "dma"
...
 117              row.compute_per_period = sum(
 118                  r.end - r.start for r in template if r.kind == "compute"
 119              )
 120              row.dram_per_period = sum(
 121                  r.end - r.start for r in template if r.resource == ("dram",)
 122              )
```

No periodic loop evidence means an empty string: **unknown/unclassified**, not “overhead-bound.” Otherwise compare summed compute-event durations with summed DRAM-event durations in the chosen folded template. A tie is `compute`; the other label is `dma`. `_main_skip` (`:65–69`) chooses the fold covering most iterations. This is a steady-period service comparison; it does not classify fill/drain, distinguish arithmetic from local ingestion, or prove the bottleneck of every sub-operation. Different nested loops can also make displayed `period_cycles` and template service totals refer to different summaries.

### 1.15 How are busy_compute and busy_dram counted?

Source: [`codegen/reporting/busy.py`, lines 24–28, 203–213](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/reporting/busy.py:24).

```python
  24  _LANES = {
  25      "compute": lambda r: r.kind == "compute",
  26      "dram": lambda r: r.resource == ("dram",),
  27      "any": lambda r: r.kind == "compute" or r.resource == ("dram",),
  28  }
...
 203      out = []
 204      for lane, picks in _LANES.items():
 205          walked = [
 206              (r.start, r.end) for r in records if picks(r) and r.end > r.start
 207          ]
 208          families = [
 209              fam
 210              for i, fam in _families(records, skips, lane).items()
 211              if i not in nested
 212          ]
 213          out.append(_lane_union(walked, families))
```

The compute predicate selects compute events once, regardless of how many units they claim. DRAM selects its own resource events. `any` selects either. Walked intervals are combined with folded repeat families, nested folds are excluded as independent top-level families, and `_lane_union` measures their union. `interpret.py:830` invokes this and stores the three totals. A Control wait bar is not another physical resource busy interval and is not extra latency to add.

For these saved schedules, the additive expansion used by `analyze.py` also matches the union totals exactly: compute events do not overlap other compute events. Its repeat accounting adds every template event `skip.repeats` times. The viewer additionally reconstructs timestamps as `template.start/end + j*skip.shift` for `j=1..repeats`; no interpolation is needed. The raw Perfetto file lacks template IDs, so the companion `operations.json` supplies them. This also avoids interpreting long folded Control bars as idle compute.

### Part 1 takeaway

The two precisions do not uniformly scale every stage. BF16 GEMV's local-feed model spends four cycles per lane group; NF4 spends one. Multirow verification switches to a different engine, whose 66-cycle weight-ingestion law does not shrink with weight precision. DRAM compression therefore uncovers a service limit that the ideal external-memory/arithmetic roofline omits. This is separate from the FP16/W8A8 thought experiment: these profiles compare BF16 with NF4/INT6, and do not model an automatic doubling of peak MU MACs/cycle.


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


## Part 3 — Open questions and assumptions

### Taking the model at face value

Within this model, the explanation is internally consistent: NF4 reduces external transfer service, the N1 MVU formula benefits strongly from narrower weights, and N>1 projections retain a precision-independent MU ingestion floor. The 8×64 gate result follows the predicted tile-count × startup relationship; higher bandwidth leaves most projection time intact. Those statements describe the model as written. The following questions determine how far the interpretation transfers to a real implementation.

### What remains unconfirmed, what would settle it, and what changes

| Assumption / unresolved question | Evidence currently available | Evidence needed to settle it | Which conclusions change if wrong? |
|---|---|---|---|
| **A weight tile takes `IC_partition+2` cycles to ingest, independent of precision.** | `tiler.py:1107`; N7 gate reconstructed steady 16,896 cycles versus charged 16,900; 8×64 control reconstructed 20,480 versus charged 20,482. | MU RTL/cycle traces showing weight-port width, serialization, scale decoding, handshake overhead, and whether packed values load in parallel. Sweep actual precision and tile geometry in a hardware microbenchmark. | The principal quantized-verification floor and most projection/head opportunity estimates. If packed NF4 loads faster, the modeled NF4 gap can be substantially overstated. |
| **Internal load and row processing overlap as `max(load,reuse)`.** | `tiler.py:1120–1122`. | A timing diagram for the weight registers/buffers and valid/ready flow showing which tile can ingest while which tile computes. | Plateau width and the predicted 8×64 result. If overlap is impossible the model underestimates cost; if more overlap/parallel ingest exists it may overestimate it. |
| **The actual saved gate mapping uses the reconstructed full-array ingestion pattern.** | Outer shapes, counts and duration support it, but no saved partition/order/bank-group objects. | A mapping dump captured during the original compilation, if one exists elsewhere; otherwise a future instrumented run, outside this briefing's no-new-run constraint. | Exact internal subterm attribution, the allocation of the extra four cycles, and claims about why one internal mapping won. Exact exported 946,400-cycle service remains intact. |
| **Buffer capacities and ping-pong interpretation match Sphinx.** | `hardware` fields and hardware document's explicitly provisional conversion to 512/1152/512 elements. | Confirmation whether presentation capacities include both halves, operand/accumulator bit widths, and how capacity distributes across array dimensions. | Tile feasibility, selected chunk sizes, spills, re-reads, and possibly all latency ratios. |
| **Bank geometry/rate is correct.** | 16 banks, 128-byte port width, 2 MiB total in run config; `_bank_cycles` models shared single ports. | SRAM organization, ports, bank conflicts, arbitration, and achievable simultaneous accesses. | Whether ingestion or bank movement sets each matrix event; bounds and retile behavior. |
| **64 GB/s and 100 ns are the appropriate external memory model.** | Hardware document labels DRAM parameters assumptions; `reporting/cost.py:85–89` charges every transfer. | Memory-controller traces for transaction granularity, outstanding requests, burst length, contention, and overlap of access startup. | DRAM floor, exposed small-copy overhead, BF16 spans, and the precision ratio. The 66-cycle source rule itself is unchanged. |
| **BF16 GEMV should achieve only 24.8% modeled utilization.** | Weight-sized lane group consumes four `bytes_per_cycle` beats; `tiling/cost.py:127–148`; BF16 gate `ideal=1792`, charge 7232. | Independently documented MVU local feed bandwidth, precision throughput, and BF16 support. Price local feed separately from external DRAM, then validate a GEMV microbenchmark. | AR's 3.37× quantization benefit, hence the verification/AR ratios and SD break-even denominator. Low utilization here is baked into the formula; it is not evidence of a measured BF16 pipeline inefficiency. |
| **One Voyager vector resource represents the physical MVU and general Vector Unit correctly.** | Hardware document lists them separately; reporting uses a single `vector` lane/resource. | A compiler-resource-to-RTL-unit map and whether MAC, nonlinear, reduction and conversion paths can operate independently. | All MVU occupancy and overlap claims; potential to run vector work while matrix tails proceed. |
| **Fused kernels occupy the MVU for their entire MU duration.** | `reporting/cost.py:149–152`; `scheduler.py:164–191`. Fold-expanded NF4 N7 reservations: **111.829504 ms fused projection work**, **9.030656 ms fused attention products**, **120.860160 ms all fused work**, **124.778208 ms total MVU busy**, within **137.238828 ms** elapsed. | Tail-stage start/end traces and resource hazards, plus a dependence schedule showing which independent work can use idle physical MVU slots. | Occupancy and overlap opportunities. Merely correcting the accounting need not reduce elapsed time: dependencies may still serialize work. The requested “~112 of 137 ms” applies to fused projections, not total MVU reservation. |
| **KV traffic is absent (`dram_kv_bytes=0`).** | **False for these runs.** Probe values are **5,802,768 / 5,819,760 / 5,969,856 bytes** at NF4 N1/N7/N60 and **8,392,704 / 8,417,280 / 8,634,368** at BF16 N1/N7/N60. Sources: `O(run).dram_kv_bytes`. | No experiment is needed to reject the zero premise. To validate semantic attribution, reconcile root-buffer tags with transformed graph allocations and transfer addresses. | Conclusions premised on “attention ignores KV traffic” do not apply. Imperfect tagging can change category counts without changing recorded transfer times. |
| **All persistent KV remains BF16 after transformation.** | Packed K code/scale writes and smaller QKᵀ reads contradict that blanket characterization; full BF16 V read remains. `quant_folding.py:10–13` supports quantization folded into cache writes. | The transformed graph / allocation map, scale axes, mutable buffer dtypes, and write/read aliases. | Cache-byte floors, conversion-elimination proposals, numerical equivalence. “No KIVI” remains distinct from “no quantized cache representation.” |
| **The 256-lane result describes an intrinsically slower wider MVU.** | It does not. Saved N60 control adds **8.859328 ms** total. Quantize/layout/cache rises **4.848288 ms**, norm/rotary/other **3.991072 ms**, attention **0.019968 ms**; projection/head costs are identical. V quantizer input doubles **4,194,304→8,388,608 bytes**; its input last dimension changes **128→256**. `padding.py:595–629` rounds that dimension to hardware unroll and later slices it back. | A mapping that masks unused lanes or packs two independent 128-wide rows without changing quantization groups, followed by physical throughput verification. | The wider-lane architecture conclusion. Current evidence supports a padding/mapping regression. Avoiding padding may recover an overhead budget; it does not establish a new speedup over the 128-lane baseline. |
| **Vector pass counts and launch charges are realistic.** | `OP_PASSES`: softmax 3, norm 4; fixed 64 cycles/pass, default one pass for other vector anchors (`tiling/cost.py:40–49`). Fused tails priced mainly through anchors. | Microcode/RTL instruction counts, pipelining of reductions/nonlinear operations, and quantize scale-estimation latency. | Attention/softmax growth, small-kernel overhead, and the residual beyond projections. Some fused work may be undercounted even while occupancy is over-reserved. |
| **The bandwidth control isolates external DRAM.** | False as an isolation claim: the same config rate enters `vector_op_utilization` and `vector_cycles`. It also triggers a new mapping. | Separate external-DRAM and local-vector-feed settings and fixed-mapping replay in future controls. | Attribution of the control's 17.807773 ms gain. It remains a valid result for the existing combined config change. |
| **Layout copies, constant folding, and traffic-root labels reflect actual execution.** | Some setup/copy kernels contain only DRAM events; embedding-derived intermediates inherit weight tags. `interpret.py:191–228`. | Instruction stream / address trace with tensor provenance, including whether views can be free and where constants reside. | Traffic category labels and small-kernel overhead; potentially larger savings if removable transfers are currently materialized. |
| **Static allocation length is the work length.** | Attention shapes use 2048 slots despite 1024 prefix; masks do not reduce dense tensor dimensions. | Live-prefix-aware kernel bounds and masking/grouping correctness at each cache length. | Attention/softmax and V-quantization costs; projection ingestion floor stays. |
| **The constrained search finds the relevant optimum.** | `search.py:318–360,645–653`; 1% runtime tolerance at `:49`; shape/alignment/bank constraints. No rejected candidates saved. | Search candidates, chosen mapping, objective components, and a wider legal search at fixed hardware. | Claims that the measured schedule is the best possible software use of the existing hardware; not the accounting of the schedule that was exported. |
| **One decoder layer scales linearly to the whole target.** | The campaign's saved two-layer check is reported in `profile_report.md`; current calculations reproduce `analysis.json` exactly. | Full-network instruction schedule, cross-layer buffering/persistence, memory capacity, and controller costs. | Absolute full-target latency and any opportunity relying on overlap across kernels/layers. |
| **BF16 reference throughput is a physically available Sphinx mode, and precision changes no other peak.** | `op_info` uses the same MU PE count regardless of dtype; hardware source describes an MXINT6 array. | Supported precision modes and operations/cycle per mode on the actual datapath. | Interpretation of the BF16/NF4 speedup as a hardware performance prediction. The cost-model comparison itself remains reproducible. |
| **Quantized packed verification computes the intended target distributions.** | These are seeded-weight schedule exports, not trained-model sequential-versus-tree equivalence tests. Existing project research notes record a masked-sibling scale issue elsewhere. | Matched trained-model AR/chain/tree distributions, fixed masks and candidates, scale axes/group boundaries, and live committed-token traces for each numerical target. | Whether any fast verification schedule can be used for exact SD; acceptance and practical end-to-end benefit. A cost-only profile cannot establish it. |
| **The omitted decoder/controller work is negligible.** | Profile scope excludes sampling, acceptance, compaction and host work. | End-to-end traces on the same target, quantization and cache policy. | SD break-even thresholds are lower bounds; the target kernel explanation remains applicable to the included work. |

No acceptance rate is inferred in this briefing. The saved cost schedules and the round thresholds in Part 4 do not measure how many tokens a trained model commits.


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


## Part 5 — Figures and trace viewer

Each figure is provided as SVG for editing, PDF for slides/publication, and PNG for quick viewing. Captions identify source fields. The figures describe the saved target schedules and do not include drafter work.

### A. Per-category latency for all seven schedules

![Per-category target latency](a_category_time.svg)

[SVG](a_category_time.svg) · [PDF](a_category_time.pdf) · [PNG](a_category_time.png). Source: `analysis.json[name].components_ms`. FFN and projection growth dominates the NF4 transition to multirow verification; attention/softmax becomes more visible as N grows. This is elapsed kernel-span attribution, so stacked categories add to total latency.

### B. Per-kernel utilization

![Kernel utilization heatmap](b_utilization.svg)

[SVG](b_utilization.svg) · [PDF](b_utilization.pdf) · [PNG](b_utilization.png). Source: `operations[].ideal_cycles × count / total_compute_cycles`, aggregated over the semantic kernel's compute variants. NF4/BF16 at N1/N7/N60 are shown. “Copy” has no arithmetic denominator; a dash means the kernel is absent. The exhaustive per-op values and units remain in [Part 2's supplement](part2_all_kernels.md). MU and MVU percentages use different peak-throughput denominators.

### C. Elapsed and busy time

![Resource busy time](c_resource_busy.svg)

[SVG](c_resource_busy.svg) · [PDF](c_resource_busy.pdf) · [PNG](c_resource_busy.png). Source: folded event unions in `operations.json:records,skips`, extrapolated with the decoder-block factors. Compute union and DRAM busy overlap. MU and MVU reservations overlap too, especially for fused kernels. None of those bars should be added together.

### D. Gate-projection chunk overlap

![Gate-projection timeline comparison](d_gate_timeline.svg)

[SVG](d_gate_timeline.svg) · [PDF](d_gate_timeline.pdf) · [PNG](d_gate_timeline.png). Three recurring chunk intervals are drawn for each run, starting at its fourth compute chunk. They show MVU waiting on DRAM at NF4 N1, DRAM waiting on MU ingestion at NF4 N7, and MU waiting on BF16 loads. Each panel has its own cycle scale; the BF16 chunk contains fewer weights. Sources: gate-kernel `records.{start,end,resource,bytes,category}` plus `skips.{template,repeats,shift}`.

### E. Open the self-contained trace viewer

Open **[trace_viewer.html](trace_viewer.html)** in Chrome, Edge, or another modern desktop browser. Double-clicking the file is enough; no server, installation, internet connection, or separate JSON download is needed. The original seven Perfetto exports and their companion fold metadata are embedded.

1. Choose a schedule; the default is NF4 N7.
2. Click **Gate chunk loop** or choose any kernel to focus it.
3. Toggle **Expand folded iterations** to compare original Control fold bars with reconstructed events on MU, MVU and DRAM.
4. Drag to pan, scroll to zoom, or use the buttons. Hover bars for bytes, direction, cycles, kernel category, original event ID, and reconstructed-repeat provenance.
5. Read per-unit idle/busy figures for the current time window. Open **Whole-target occupancy and source details** for the layer-extrapolated totals.

The timeline remains the **actual one-layer probe**, including setup/head once. It is not silently stretched into a 32-layer trace. The full-model totals are displayed separately. Idle calculations always include folded work, even when drawing the compact original view. Control waits and folded bars do not themselves represent a physical execution unit.

Validation: every original Perfetto event was checked against the matching operation record; expanded interval unions match the saved compute/DRAM/any totals; every kernel's expanded read/write bytes match its summary; all full-target factors match `analysis.json`. The local headless-browser check passed schedule switching, fold toggle, idle invariance, kernel focus, zoom, pan, reset, and hover checks. See [validation.json](validation.json) and [viewer preview](viewer_preview.png).


## Part 6 — Related work already cited in the project

This comparison is restricted to works explicitly linked in [research_notes.md](/Users/rli7/Desktop/specDecoding/research/specmquant_20260929/research_notes.md) and the [September 23 follow-up](/Users/rli7/Desktop/specDecoding/docs/sd_quant_hardware_novelty_followup_2026-09-23.md). The linked primary pages were checked; TransKV's full text remains unavailable. “What this profile adds” means a specific observation about these saved Voyager schedules, not proof that the wider literature lacks the idea.

| Work | What it established | What applies to this gap | What this profile adds / what the work does not settle here |
|---|---|---|---|
| [SpecMQuant / HierSpec](https://arxiv.org/html/2505.22179v2) | Quantization and speculation need not yield multiplicative gains; broad verification becomes relatively expensive for low-bit weight models. A hierarchy reduces the large target's verification breadth. | Verification/AR is an essential ratio; reducing bytes can expose a different limiting stage. Its GPU W8A8 case remains distinct from this NF4/INT6 Sphinx comparison. | Here the projection cost is traced to shape dispatch, a fixed internal ingestion law, and bank/vector formulas. The paper's aggregate GPU curves do not validate those Sphinx rules or prove that W8A8 changes the target's bottleneck. |
| [QSpec](https://aclanthology.org/2025.emnlp-main.240/) | Combines low-precision weight/activation drafting with higher-precision activation verification, sharing weights and KV state. | Precision must be specified by operation and phase; a nominal weight format is not enough to predict service demand. | Shared weights do not remove the target's internal weight-tile delivery cost. This profile quantifies that target-side limit, rather than establishing a new complementary-precision algorithm. |
| [QuantSpec](https://arxiv.org/abs/2502.10424) | Self-speculation with quantized weights and a hierarchical quantized KV cache, directed at long-context inference. | Persistent cache representation and conversion frequency can control attention traffic. | These saved runs reveal full V-cache conversion and asymmetric transferred K/V representations at a fixed allocated extent. They do not implement or evaluate QuantSpec's hierarchy, and QuantSpec's results do not calibrate this MU's ingestion time. |
| [SPEQ](https://arxiv.org/abs/2510.18525) | Uses a subset of full-model weight bits for a quantized draft and a reconfigurable PE array for the two phases. | Precision savings depend on delivery and execution hardware, not merely tensor storage size. | The saved Sphinx model has no automatic dtype-dependent MU peak increase. The profile exposes its fixed-feed floor; it does not establish a novel bit-sharing or reconfigurable-array concept. |
| [SPECTRA](https://arxiv.org/abs/2609.24847) | Per-kernel systolic/vector execution modes and runtime adaptation of tile count, partitioning and communication. | This is the closest prior art to shape-aware execution. Verification spans intermediate shapes between GEMV and large GEMM. | Voyager here hard-dispatches one-row work to MVU. Its narrow-array control shows why improving utilization alone can still worsen latency. The specific NF4/BF16 ingestion and local-feed assumptions need their own validation; adaptive execution itself is already established. |
| [Verification-Aware Training](https://arxiv.org/abs/2608.30135) | Uses simulated verification outcomes, a survival-prediction head, and first-rejection-aware weighting during training. | Better committed-token yield can compensate for costly target verification; the optimization objective must respect sequential rejection. | This profile supplies a non-smooth cost side of that objective. It contains no acceptance measurements and cannot show that a training improvement pays for a larger verification shape. |
| [Acceptance-Aware Draft Model Training](https://arxiv.org/abs/2609.24150) | Direct acceptance-length objectives tailored to greedy versus sampling verification, rather than only token-level distribution matching. | Expected useful tokens must be paired with the actual cost of the chosen verification width. | A tile plateau makes an extra position's cost depend on shape and dispatch. Generic acceptance-aware training is not new, and these profiles neither train nor evaluate a policy. |
| [LLM-42](https://arxiv.org/abs/2601.17768) | Uses shape-consistent verification and rollback to address floating-point nondeterminism under changing execution shapes. | A cheaper tile/layout choice must preserve the selected target's numerical contract. | Quantization-group visibility is an additional issue: a masked sibling can influence a scale before masking. Timing-only traces cannot distinguish that from reduction-order changes or establish correctness. |
| [DeepSeek-V4 tree adaptation](https://arxiv.org/abs/2609.24698) | Branch-aware verification, temporary compressed-state isolation, and accepted-path refresh for tree speculation with compressed attention. | “Masking the scores” is not enough if branches have already altered shared compressed state. | These Llama profiles expose conversion/cache costs but contain no branch-state correctness proof or accepted-path refresh timing. They do not justify claiming compressed-state isolation as new. |
| [H-Spec](https://arxiv.org/abs/2609.24197) | A parallel drafter reuses target context without a separate drafter KV cache. | Architectural changes outside the target can reduce round overhead, but cannot by themselves erase target verification service. | The target's fixed-ingestion floor survives any choice of proposal mechanism at the same verified shape. No H-Spec drafter or end-to-end comparison is performed here. |
| [FR-Spec](https://arxiv.org/abs/2502.14856) | Compresses the draft vocabulary using token-frequency ranking to reduce draft output-projection work while retaining target verification. | Vocabulary projection deserves separate accounting instead of being hidden in “other.” | The full target head remains part of exact verification and contributes 8.482396 ms at NF4 N60 (`A(target_nf4_n60).components_ms["Vocabulary head"]`). Reducing a draft shortlist is not a valid way to delete target logits. |
| [DynaSpec](https://arxiv.org/abs/2510.13847) | Selects a context-dependent draft vocabulary shortlist, with the target still checking the full vocabulary. | Adaptive proposal cost and target-head cost are separate quantities. | The target head's MU service plateau is visible here; dynamic shortlisting does not explain or remove its fixed precision-independent ingestion rule. |
| [TransKV — previously linked preprint](https://d197for5662m48.cloudfront.net/documents/publicationstatus/307056/preprint_pdf/197af17fbcff12ca9844d78e933bd197.pdf) | **Unconfirmed from full text.** The project follow-up records an indexed abstract about committed/pending KV separation under paged memory; full-text retrieval failed then and again here. | Transactional cache management is a possible overlap for state-handling proposals. | No defensible claim about its detailed implementation, novelty boundary, or Sphinx timing can be made from the available evidence. Keep this an unresolved comparison. |

The [NVIDIA A100 whitepaper](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf), also linked in `research_notes.md`, serves as hardware background for that document's ideal FP16/INT8 roofline example, not as a speculative-decoding method. GPU peak-throughput ratios are not parameters of the saved Sphinx schedule. No A100 peak is used to explain the numbers in this briefing.

### A research claim these profiles can support

A defensible observation is: **low-bit verification can be limited by internal tile delivery and shape-specific compiler rules even when an external-memory/peak-MAC roofline predicts headroom.** The evidence is the projection plateau, exact event accounting, the gate geometry-control prediction, and the limited gain from the bandwidth control. Parts 1–3 identify the model assumptions that must be validated before calling that a hardware result.

A narrower underexplored combination worth testing is a compiler that preserves quantization-group semantics while selecting internal delivery layouts and staged MU/MVU overlap using a verified cost model. Neither “adaptive speculation,” “mixed precision,” “matrix/vector switching,” nor “cache isolation” alone is a new contribution. These profiles identify an optimization target and a validation burden; they do not yet prove a novel scheduling method or an achieved speedup.


## Decisions hidden in the code

One line per decision below. Paths are relative to the compiler's `src/voyager_compiler/` and link to the inspected source snapshot. Configuration fields are distinguished from formulas/constants that require source changes. This is the set of decisions used in this explanation, including inactive nearby hardware constants that could otherwise be mistaken for calibrated Sphinx facts. Source comments describing measurements do not constitute validation performed by this briefing.

| Decision | Where | Hardware or scheduling assumption / how to change | Numbers that depend on it |
| --- | --- | --- | --- |
| Tile ingestion = IC partition + 2 | [`codegen/transform/tiling/tiler.py:1107`](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/transform/tiling/tiler.py:1107) | Two startup cycles plus one cycle per reduction-partition position, irrespective of stored precision; +2 needs source edit. | 66-cycle limit; gate plateau; NF4 verification penalty; 8×64 prediction. |
| Weight reuse costs max(ingestion, reused rows) | [`codegen/transform/tiling/tiler.py:1109`](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/transform/tiling/tiler.py:1109) | Spatial loops inside the first non-spatial loop reuse weights; ingestion and useful rows overlap fully; source rule/sentinel 6. | N7 versus N60 near-flat projection service. |
| On-chip pass multiplication and bank max | [`codegen/transform/tiling/tiler.py:1124`](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/transform/tiling/tiler.py:1124) | Count non-reused L1 and outer reduction passes, then max with the busiest bank; mapping changes through tiling, formula through source. | 16,896-cycle reconstructed steady chunk; attention and bank-limited variants. |
| Array skew and overhead amortization | [`codegen/transform/tiling/tiler.py:1264`](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/transform/tiling/tiler.py:1264) | Skew = IC+OC−2; fill/drain overhead divided across outer/reduction chunks under L2 double buffering; −2 and amortization are source rules. | Charged 16,900 / 16,904 cycles rather than only 16,896; exact subterms unavailable. |
| Single-buffer output slack = 24 vectors | [`codegen/transform/tiling/tiler.py:69`](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/transform/tiling/tiler.py:69) | Fixed output buffering before tail backpressure; buffering flag configurable, 24 not. | Inactive in the double-buffered-accumulator branch used here; matters to future buffering changes. |
| Partial sums fixed at 16 bits | [`codegen/transform/tiling/tiler.py:61`](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/transform/tiling/tiler.py:61) | PSUM_BITS prices storage and traffic; source comment says accumulate_fp32 is not enabled. | Split-reduction BF16/NF4 mappings, scratch demand and vector tails. |
| Bank transition costs 8 cycles | [`codegen/transform/tiling/tiler.py:76`](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/transform/tiling/tiler.py:76) | Single ordered read streams pay a round-trip on bank changes; source constant. | Matrix bank-service terms and potential tiling/loop-order costs. |
| Sparse row turnaround 8; sparse scale rows 32 | [`codegen/transform/tiling/tiler.py:81`](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/transform/tiling/tiler.py:81) | Fixed SpMM turnaround and scale-buffer capacity; source constants. | No observed sparse/outlier compute path in these saved target records; not evidence for their dense gap. |
| Input scales consume a whole bus word each | [`codegen/transform/tiling/tiler.py:928`](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/transform/tiling/tiler.py:928) | Scale count is not packed into bank words like payload; corresponding output-scale rule at 943–944. | Bank-service floors and fill costs of quantized MU kernels. |
| One-row shape dispatch | [`codegen/node_info.py:212`](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/node_info.py:212) | Linear leading dimensions all one; BMM row dimension one; not a runtime cost comparison or request-batch-only test. | N1 MVU versus N7/N60 MU discontinuity. |
| Dispatch chooses a different search | [`codegen/transform/tiling/tiler.py:2198`](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/transform/tiling/tiler.py:2198) | Fully connected anchors go to gemv_op_tiling; remaining eligible matrices to Interstellar; source policy. | Different chunk shapes and internal compute laws at N1 versus N>1. |
| Ideal GEMM throughput uses lane count or PE product | [`codegen/reporting/cost.py:145`](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/reporting/cost.py:145) | One MAC per lane/PE per cycle, no automatic precision multiplier; counts rounded up. | 128/4096 denominators; BF16/NF4 ideal cycles and all utilization ratios. |
| GEMV feed priced from weight width only | [`codegen/transform/tiling/cost.py:127`](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/transform/tiling/cost.py:127) | Resolve the anchor and bound weight; one lane group uses lanes×weight bits/8; source rule. | NF4 gate 8192+64 versus BF16 4×1792+64; other fused operands not separately represented in this utilization denominator. |
| Vector local feed reuses external bandwidth setting | [`codegen/transform/tiling/cost.py:140`](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/transform/tiling/cost.py:140) | ceil(lane bytes / config.bytes_per_cycle); hardware_config.py:109–110 derives it from DRAM GB/s / GHz; decoupling needs source/config changes. | 99.2% NF4 versus 24.8% BF16 GEMV; INT6 two-beat rule; bandwidth-control confound. |
| Softmax 3 passes; layer norm 4; others default 1 | [`codegen/transform/tiling/cost.py:40`](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/transform/tiling/cost.py:40) | Hard-coded per-anchor pass count, not a measured instruction sequence. | Softmax growth and norm/quantization utilization. |
| Fixed 64-cycle launch per vector pass | [`codegen/transform/tiling/cost.py:49`](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/transform/tiling/cost.py:49) | Instruction/pipeline startup is constant across tile sizes; source edit required. | 8256-cycle NF4 GEMV chunk; short-vector penalties. |
| Vector width fallback and dtype fallback | [`hardware_config.py:102`](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/hardware_config.py:102) | Absent vector_unit_width uses array columns; vector cost defaults to 16-bit width if the width list is empty (tiling/cost.py:140). | Explicit 128-lane/typed runs avoid these fallbacks; missing settings could silently change results. |
| Matrix vector tails also use DRAM-derived rate | [`codegen/transform/tiling/tiler.py:1297`](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/transform/tiling/tiler.py:1297) | Widest touched type, including accumulator, sets lane bytes; max against bank service. | Split-reduction tails and wider-bandwidth control; vector_cycles is not the main GEMV path. |
| Fused matrix wrapper claims both resources | [`codegen/reporting/cost.py:149`](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/reporting/cost.py:149) | Any GraphModule wrapper, even reshape-only, reserves MU and MVU for the entire event; scheduler.py:189–190 enforces it. | 111.829504 ms fused projection reservation, 120.860160 ms all fused at NF4 N7; cannot infer true MVU arithmetic duty. |
| Utilization = ideal / modeled event cost, capped at one | [`codegen/reporting/cost.py:117`](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/reporting/cost.py:117) | Mapped MU uses matrix_cycles; other paths vector_op_utilization; model.py:70–73 rounds ideal/util to charged cycles. | All utilization percentages; high utilization does not prove low latency. |
| Printed bound is a periodic service comparison | [`codegen/reporting/summary.py:50`](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/reporting/summary.py:50) | Blank without period; compute wins ties; largest folded-iteration template supplies service counts. | Compute/dma labels; blank attention bounds are not overhead classifications. |
| Busy time is an interval union, including folds | [`codegen/reporting/busy.py:197`](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/reporting/busy.py:197) | Compute event counted once even if fused; DRAM separately; any excludes Control waits. | Busy/idle tables and figures; adding MU+MVU+DRAM is invalid. |
| DRAM event = ceil((latency + bytes/bandwidth)×frequency) | [`codegen/reporting/cost.py:85`](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/reporting/cost.py:85) | Bandwidth, latency and frequency are settings; fixed startup per event and linear transfer law are source assumptions. | 8292+356=8648 weight+scale cycles; BF16 transfer floors and small-copy costs. |
| Scale tensors incur distinct DRAM startups | [`codegen/transform/tiling/tiler.py:1393`](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/transform/tiling/tiler.py:1393) | Every nonzero payload/scale operand is a separate transfer in the search cost. | NF4 compression is not exactly fourfold in time; extra small-transfer latency. |
| One serialized DRAM lane for reads and writes | [`codegen/reporting/scheduler.py:216`](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/reporting/scheduler.py:216) | All DRAM events start after dram_free and advance that same resource; no independent read/write channel. | 8756/8804-cycle gate recurring DRAM service, including previous output store. |
| Bank port width is independent of element precision | [`codegen/transform/tiling/tiler.py:1754`](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/transform/tiling/tiler.py:1754) | Configured bank_width bytes becomes bits/cycle; fallback is array-row bits. _bus_words rounds; _bank_cycles serializes roles sharing a port. | Local feed/bank bounds; bank_width does not enter the external dram_cycles formula directly. |
| Whole-bank allocation and least-sharing retry | [`codegen/transform/tiling/search.py:318`](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/transform/tiling/search.py:318) | Double buffering divides usable capacity; operand groups consume banks; search tries progressively more sharing. | Which NF4/BF16 outer tiles fit and why width changes retile. |
| Near-best-runtime tie preference | [`codegen/transform/tiling/search.py:49`](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/transform/tiling/search.py:49) | Default 1% tolerance; prefer less traffic within it (:349–353). Matrix tiler exposes runtime_tolerance in its API; not a recorded hardware field. | A selected tile need not be the strict minimum-cycle candidate; no saved runner-up proof. |
| GEMV output alignment and search order | [`codegen/transform/tiling/search.py:610`](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/transform/tiling/search.py:610) | Reduction aligns to scale blocks; output to lcm(lanes,head_dim); output-only search precedes reduction split (:651). | Different gate chunking at BF16 N1 and NF4 N1; not an unconstrained global optimum. |
| Batch outermost, reduction innermost at DRAM level | [`codegen/transform/tiling/tiler.py:97`](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/transform/tiling/tiler.py:97) | Default non-reduction order M,N; batch/reduction positions are builder rules. | Weight/KV reuse and refetches, especially retiled attention. |
| Quantizer dimension padding to lane/block multiples | [`codegen/transform/padding.py:602`](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/transform/padding.py:602) | Last dimension rounds to unroll and quantization axes to block-size lcm; pads can be folded into cache then outputs sliced. | 128→256 value-cache dimension and 256-lane regression. |
| Root-based traffic tags | [`codegen/reporting/interpret.py:211`](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/reporting/interpret.py:211) | Trace through layout and quantization to cache get_attr, other get_attr, or activation; role is provenance, not exact semantic type. | Nonzero KV tags; embedding/residual bytes labeled weight; aggregate traffic labels need interpretation. |
| Raw Perfetto timestamps are cycles; folds omit templates | [`codegen/reporting/perfetto.py:29`](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/reporting/perfetto.py:29) | ts=start and dur=end−start; Control fold bars store period/repeats but not template IDs. | Viewer uses hardware frequency and companion operations.json, not a presumed Perfetto microsecond scale. |

Outside the compiler, full-target extrapolation is another explicit rule: `analyze.py:one` multiplies decoder-block kernel spans and services by `extrapolated_layers/probe_layers`, leaving setup/head once. The `32` comes from target architecture metadata, not the MU scheduler. Static cache extent and quantization choice come from the saved run configuration; changing them is a different workload, not a plot correction.

Source provenance: [compiler_source_audit.json](/Users/rli7/Desktop/specDecoding/research/specmquant_20260929/compiler_source_audit.json) identifies compiler commit `67a0e907f02c8af29ec4061187e786fb89b97d23`, with all 150 tracked source files matching the inspected snapshot. The snapshot has no own `.git`; asking Git for its revision from inside that directory can return the parent project's revision instead. The existing runs and source files were not modified.
