# Sphinx hardware parameters for Voyager

Last reviewed: 2026-08-13  
Primary source: `Sphinx Presentation.pdf` (43 slides)

This is the source of truth for mapping the Sphinx presentation onto Voyager.
It separates numbers stated by the deck from compiler mappings and modeling
assumptions. Do not describe an assumed number as a Sphinx hardware spec.

## Presentation-stated hardware

| Item | Value | Source |
|---|---:|---|
| Process | TSMC 7 nm | slide 42 |
| Die area | 2 mm² | slide 42 |
| Clock | 1 GHz+ | slide 42 |
| Peak matrix throughput | 8.192 TOPS | slide 42 |
| Matrix Unit | 64×64 MXINT6 systolic array | slides 7, 12 |
| Matrix-Vector Unit (MVU) | 128-wide INT6 vector MAC PE | slides 7, 39 |
| Sparse unit | CSR decoder/fetcher and 64-wide MAC array | slide 32 |
| General scratchpad | 2 MB on-chip scratchpad | slide 7 |
| Total on-chip SRAM | 0.75 MB → 2.5 MB | slide 42 |
| Matrix input buffer | 24 KB, double-buffered | slide 7 |
| Matrix weight buffer | 54 KB, double-buffered | slide 7 |
| Matrix accumulation buffer | 64 KB, double-buffered | slide 7 |
| Vector Unit | four-stage pipeline | slide 7 |
| Tapeout target | March 2026 | slide 42 |

The 8.192 TOPS figure is consistent with 4,096 MACs/cycle × 2 operations/MAC
× 1 GHz. The deck's `2.5 MB` is **total on-chip SRAM**, not the capacity of
Voyager's general `scratchpad_size`. Use the slide-7 `2 MB` value for that
field.

## Data formats and data flow

The intended mixed-precision path is:

1. NF4/codebook-encoded linear weights and inputs are read with FP8 E5M3
   microscaling scales.
2. The hardware decodes them into the MXINT6 datapath.
3. The 64×64 Matrix Unit handles matrix-shaped work. The 128-wide MVU handles
   matrix-vector work such as batch-one decode.
4. The Vector Unit fuses surrounding elementwise, reduction, quantization, and
   filtering work where the compiler permits it.
5. Activation outliers are routed to the CSR/SpMM sparse path.
6. L2 and the matrix-local buffers use ping-pong buffering to overlap data
   movement with execution (slide 13).

Presentation formats by operation (slide 11):

- LayerNorm and Softmax: BF16.
- Q/K/V and MLP/output linear operations: NF4/codebook representation.
- Attention BMMs, scaling, and masking: INT6/MXINT6.
- Residual paths: FP8 in the diagram.
- Matrix Unit inputs: 2-, 4-, or 6-bit, packed when using 6-bit values; FP8
  E5M3 scales (slide 12).
- KV cache: KIVI-style 2-bit storage, keys per-channel and values per-token,
  fused into MXINT6 attention. With scale overhead, effective storage is about
  2.25 bits/parameter for the shown block sizes (slides 34–38).

For a first base Vicuna-7B compile, use `kv_bits=16` to establish a clean
baseline. Treat the 2-bit KIVI path as a separate experiment because it changes
the exported cache representation and compiler graph.

## Voyager mapping

Voyager's `AcceleratorConfig` uses bytes for the whole physical L2
`scratchpad_size`, but its three matrix-local buffer sizes are counts of
elements per array dimension. Its `vector_unit_width=None` fallback is the PE
array column count (64), so leaving it unset does not represent the deck's
128-wide MVU.

| Voyager field | Initial value | Confidence/reason |
|---|---:|---|
| `pe_array_size` | `(64, 64)` | stated by slides 7 and 12 |
| `vector_unit_width` | `128` | intended mapping of slide-39 MVU; confirm Voyager uses this field for the same unit |
| `frequency` | `1.0` GHz | conservative use of the stated 1 GHz+ |
| `scratchpad_size` | `2 * 1024**2` bytes | slide-7 general scratchpad; do not use total 2.5 MB SRAM |
| `double_buffered_l2` | `True` | slide 13 |
| `input_buffer_size` | `512` elements | inferred below |
| `weight_buffer_size` | `1152` elements | inferred below |
| `accum_buffer_size` | `512` elements | inferred below |
| `double_buffered_accum_buffer` | `True` | slide 7 says the accumulation buffer is double-buffered |

Provisional buffer conversion, assuming the deck's capacities are total
binary KiB, input/weight storage is packed INT6, accumulation is 16-bit, and
capacity is distributed across 64 array rows or columns:

```text
input:  24 KiB × 8 / 6 bits / 64 rows = 512 elements per input dimension
weight: 54 KiB × 8 / 6 bits / 64 cols = 1152 elements per output dimension
accum:  64 KiB × 8 / 16 bits / 64 cols = 512 elements per output dimension
```

These three values are **inferences**, not direct presentation parameters.
Before treating them as final, confirm whether each slide capacity includes
both ping-pong halves and whether Voyager counts packed values exactly this
way.

The best initial presentation-derived mapping is therefore:

```python
AcceleratorConfig(
    pe_array_size=(64, 64),
    vector_unit_width=128,
    frequency=1.0,
    input_buffer_size=512,       # inferred
    weight_buffer_size=1152,     # inferred
    accum_buffer_size=512,       # inferred
    double_buffered_accum_buffer=True,
    scratchpad_size=2 * 1024**2,
    double_buffered_l2=True,
    # DRAM and bank parameters remain assumptions until confirmed.
)
```

## Unknowns that must stay labeled as assumptions

The presentation does not specify:

- DRAM bandwidth, capacity, or access latency.
- Scratchpad bank count or bank width.
- Whether the three matrix-buffer capacities include both ping-pong halves.
- Whether `1 GHz+` should be modeled above 1.0 GHz.
- Whether Voyager's `vector_unit_width` is exactly the deck's MVU width for
  every scheduled operation.

The two relevant entry points currently use different incomplete assumptions:

- `specDecoding/tools/voyager_common.py` overrides the compiler CLI to 64 GB/s
  bandwidth and 2.5 MiB L2 (the latter now known to need correction). It
  inherits 100 ns latency and 16 GB capacity; bank count and width remain
  unset. It also inherits 1024-element matrix buffers and a 64-lane vector
  fallback.
- Voyager's `benchmarks/common.py` uses 64 GB/s, 100 ns, 64 GB capacity,
  16 banks, 1024-element matrix buffers, and the same 64-lane vector fallback.

All of these are compiler/modeling assumptions. They are useful starting
points, not Sphinx specifications. Pass them explicitly and record the final
`AcceleratorConfig` so results from different entry points remain comparable.

## Impact on existing profiling results

Existing reports under `voyager_out/*_64gbs_current` are historical and should
remain reproducible with their recorded parameters. They were generated with:

- 64 GB/s assumed DRAM bandwidth;
- 2.5 MiB passed as Voyager's L2 scratchpad, based on the earlier mistaken
  interpretation of slide 42;
- no explicit 128-wide vector setting, so Voyager fell back to 64 lanes;
- other compiler defaults such as 100 ns DRAM latency and 16 GB capacity; L2
  bank count and width were left unset by these scripts.

Do not relabel those reports as presentation-faithful Sphinx results. Rerun the
base decode, standard speculative decode, and Medusa sweeps after the Sphinx
configuration is corrected. Record the full `AcceleratorConfig`, compiler
commit, quantization mode, model/layer scope, sequence/node count, context
length, and output length with every latency.
