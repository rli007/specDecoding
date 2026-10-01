# Voyager / Sphinx: why quantization helps decode more than verification

**All timing, traffic, occupancy, and utilization numbers here are compiler estimates, not silicon or GPU measurements.** No new compiler runs were launched. Scope: the Llama-3.1-8B target in the saved September 29 campaign. The numbered parts follow your requested order.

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
