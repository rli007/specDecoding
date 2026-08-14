# Llama standard speculative decoding on the Sphinx/Voyager model

Last run: 2026-08-14  
Machine-readable result: [`comparison.json`](../voyager_out/llama_assisted_sphinx_ctx512_20260814-004300/comparison.json)

## Result

This experiment compares normal decode with standard draft-model speculative
decode for the exact pair already used by the repository's GPU acceptance run:

- target: `meta-llama/Meta-Llama-3.1-8B`
- draft: `meta-llama/Llama-3.2-1B`

The "1B Llama 3.1" name in earlier planning was imprecise. The actual 1B
checkpoint is **Llama 3.2 1B**. The model IDs are confirmed by
`scripts/run_on_modal.py`, the assisted run configuration, and the completed
HF differential log.

| Configuration | Step latency | Output tok/step | Latency/output token | Throughput | Speedup vs matching normal |
|---|---:|---:|---:|---:|---:|
| Normal BF16 | 248.785 ms | 1.0000 | 248.785 ms | 4.020 tok/s | 1.000x |
| Standard speculative BF16, k=5 | 458.283 ms | 4.7996 | 95.483 ms | 10.473 tok/s | **2.606x** |
| Normal Sphinx-quantized | 68.930 ms | 1.0000 | 68.930 ms | 14.507 tok/s | 1.000x |
| Standard speculative Sphinx-quantized, k=5 | 190.094 ms | 4.7996 projected | 39.606 ms | **25.249 tok/s** | **1.740x** |

Quantization reduces the normal target step by 3.609x and the complete
speculative step by 2.411x. Standard speculation is more promising on the
BF16 baseline because the memory-bound 8B target leaves more latency to hide.
After quantization, the sequential 1B draft passes consume a larger fraction
of the shorter target baseline, so the speculative factor shrinks from 2.606x
to 1.740x. The quantized speculative configuration is nevertheless the highest
projected absolute throughput in this table.

These are Voyager schedule estimates, not measured RTL or silicon latency.

## Acceptance provenance and semantics

Acceptance was measured independently on an A10G with FP16 models using greedy
standard speculative decoding, constant requested budget `k=5`, 20 MT-Bench
questions, two turns per question, and up to 512 generated tokens per turn.

Source files:

- `run_logs/modal/gpu_suite_limit20_llama31/assisted_k5_answers.run_config.json`
- `run_logs/modal/gpu_suite_limit20_llama31/assisted_k5_answers.steps.csv`
- `run_logs/modal/gpu_suite_limit20_llama31/assisted_k5_answers.components.csv`
- `run_logs/modal/gpu_suite_limit20_llama31/assisted_k5_answers.traces.jsonl`

Exact totals:

| Quantity | Total | Per speculative step |
|---|---:|---:|
| Speculative steps | 4,267 | — |
| Sequential draft calls | 21,197 | 4.9677 |
| Accepted assistant tokens | 16,213 | 3.7996 |
| Appended/output tokens | 20,480 | **4.7996** |

The trace satisfies the greedy invariant
`16,213 accepted assistant tokens + 4,267 target correction/bonus tokens =
20,480 appended tokens`. Therefore output tokens per step are
`20,480 / 4,267 = 4.799625`.

The requested assistant budget and actual drafted length differ on a few EOS
steps. Costing uses the **actual** component trace, not the requested budget:

| Actual target verification width | Step count |
|---:|---:|
| 1 | 8 |
| 2 | 14 |
| 3 | 7 |
| 4 | 6 |
| 5 | 9 |
| 6 | 4,223 |
| **Total** | **4,267** |

For every step, the component trace validates:

```text
target verification width = actual sequential draft calls + 1
speculative step cost = target_verify(width) + draft_calls * draft_decode(N=1)
```

The extra target position is the correction/bonus position already included in
the target verification forward. It must not be charged as another target
decode. The runner's full-sequence `draft_prefill` and `target_cache_rebuild`
events are implementation artifacts. The hardware estimate replaces every
logical assistant call, including the first one, with a warm one-token draft
decode and charges exactly one target verification.

The BF16 throughput uses FP16-measured acceptance as a close proxy. The
quantized throughput is explicitly a **projection**: quantization can change
draft rankings, target logits, and therefore acceptance, so its 4.7996
tok/step must still be measured on quantized models.

## Component costs and arithmetic

| Component | BF16 | Sphinx-quantized |
|---|---:|---:|
| Target normal decode, N=1 | 248.785 ms | 68.930 ms |
| Target verify, weighted over actual N=1..6 histogram | 248.430 ms | 127.796 ms |
| One sequential 1B draft decode | 42.244 ms | 12.541 ms |
| 4.9677 draft calls per step | 209.853 ms | 62.299 ms |
| Complete speculative step | **458.283 ms** | **190.094 ms** |

Example BF16 calculation:

```text
weighted target verify = 248.429889 ms
weighted draft work    = 4.9676588 * 42.243840 = 209.852983 ms
speculative step       = 458.282872 ms
latency/output token   = 458.282872 / 4.799625 = 95.483057 ms
throughput             = 1000 / 95.483057 = 10.473062 tok/s
speedup                 = 248.785288 / 95.483057 = 2.605544x
```

Example quantized calculation:

```text
weighted target verify = 127.795640 ms
weighted draft work    = 4.9676588 * 12.540860 = 62.298713 ms
speculative step       = 190.094353 ms
latency/output token   = 190.094353 / 4.799625 = 39.606084 ms
throughput             = 1000 / 39.606084 = 25.248646 tok/s
speedup                 = 68.929874 / 39.606084 = 1.740386x
```

Break-even acceptance is complete speculative step latency divided by the
matching normal target latency:

- BF16: `458.282872 / 248.785288 = 1.8421` output tokens/step
- quantized: `190.094353 / 68.929874 = 2.7578` output tokens/step

The observed unquantized 4.7996 output tok/step is above both thresholds.

### Target width detail

| Verify width N | BF16 target | Quantized target |
|---:|---:|---:|
| 1 | 248.785 ms | 68.930 ms |
| 2 | 246.919 ms | 126.530 ms |
| 3 | 247.309 ms | 126.922 ms |
| 4 | 247.683 ms | 127.284 ms |
| 5 | 248.087 ms | 127.624 ms |
| 6 | 248.438 ms | 127.914 ms |

The quantized N=1 to N=2 jump is a compiler mapping discontinuity, not a
language-model effect. The N=1 linear schedule uses the matrix-vector-style
weight layout, while N>=2 switches to a matrix layout (`weight_layout='ck'`)
for the 64x64 array. This result says the current Voyager scheduling of tiny
quantized verification batches has a large fixed array-mapping cost; it should
be investigated rather than treated as an immutable Sphinx hardware property.

## Scope and extrapolation

Both precisions use the same graph scope:

```text
precomputed token embeddings
-> decoder layers against a warm static BF16 KV cache
-> final RMSNorm
-> lm_head
```

The indexed token embedding lookup/gather is omitted for both precisions. The
final model norm was added to the wrapper before this comparison; this fixes a
scope mismatch in the earlier quantized Vicuna sweep, where the custom wrapper
had omitted it. Prefill is not included because this is steady-state decode.

To keep memory bounded, every point was run in a fresh subprocess. One- and
two-layer schedules were compiled independently, then additive metrics were
affinely extrapolated:

```text
full metric = metric_L1 + (full_layer_count - 1) * (metric_L2 - metric_L1)
```

The target uses 32 layers and the draft uses 16. This formula preserves the
fixed final norm and `lm_head` cost once; multiplying the entire L1 graph by
the layer count would incorrectly multiply those fixed components.

## Hardware and precision parameters

| Parameter | Value | Status |
|---|---:|---|
| Context / populated KV length | 512 tokens | experiment parameter |
| Cache allocation | 640 tokens | 512 + 128 headroom, lane-rounded |
| PE array | 64x64 | presentation-stated |
| Vector width | 128 | presentation-to-Voyager mapping |
| Frequency | 1.0 GHz | conservative presentation value |
| General scratchpad | 2 MiB | presentation-stated |
| Input / weight / accumulation buffers | 512 / 1152 / 512 elements | provisional mapping |
| L2 and accumulation double buffering | enabled | presentation-derived |
| DRAM bandwidth | 64 GB/s | assumption, not in presentation |
| DRAM latency | 100 ns | assumption, not in presentation |
| DRAM capacity | 64 GB | assumption, not in presentation |
| L2 banks / bank width | 16 / 128 bytes | assumptions |
| KV cache | BF16 | controlled first comparison |

Sphinx quantization used by the quantized rows:

- NF4/codebook (`nf4_6`) linear inputs and weights, block 64, FP8 E5M3 scales
- INT6 attention matmuls with FP8 E5M3 scales
- INT6 activation plus NF4 weight for `lm_head`
- INT1 additive attention mask
- BF16 KV cache; 2-bit KIVI is a separate experiment

The run logs contain NF4/INT6 operators and an INT1 mask in every quantized
probe. The BF16 logs contain no explicit quantize/dequantize, NF4, or INT6
tensor formats. Both target and draft logs contain the final RMSNorm.

## Reproduction

Complete resumable runner:

```bash
python tools/run_llama_assisted_sphinx_comparison.py \
  --output-dir voyager_out/llama_assisted_sphinx_ctx512_20260814-004300 \
  --resume
```

The runner forces Hugging Face offline mode because both gated checkpoints are
already cached locally. It launches this probe template sequentially for
`N=1..6`, `L=1,2`, and both precisions:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python tools/voyager_milestone1_decode_sweep.py \
  --model_name_or_path meta-llama/Meta-Llama-3.1-8B \
  --context_length 512 --nodes <N> --num_layers <L> \
  --output_dir <probe-directory>
```

For BF16, append:

```text
--no-enable_mixed_precision --no-quantize_attention_mask
```

For the 1B draft, use the shared target tokenizer for deterministic
calibration:

```text
--model_name_or_path meta-llama/Llama-3.2-1B
--tokenizer_name_or_path meta-llama/Meta-Llama-3.1-8B
```

The original acceptance command is recorded in the run-config JSON. Its core
parameters were:

```bash
python tools/run_assisted_mtbench.py \
  --target-model meta-llama/Meta-Llama-3.1-8B \
  --assistant-model meta-llama/Llama-3.2-1B \
  --num-assistant-tokens 5 --assistant-schedule constant \
  --mode greedy --limit 20 --max-new-tokens 512 \
  --device cuda --dtype float16 --prompt-style plain
```

## Caveats and next steps

1. **KV accounting is unresolved.** Voyager reports `dram_kv_bytes=0` for all
   cached-attention probes. Cache traffic may be unclassified as activation
   traffic or incompletely modeled. Absolute latency and context-length trends
   should not be presented as closed until this is reconciled.
2. **Affine extrapolation is not a direct full-model compile.** It assumes the
   incremental layer schedule remains additive across 32 target or 16 draft
   layers and does not capture cross-layer overlap or whole-graph memory-plan
   effects.
3. **Quantized acceptance is unmeasured.** Run the actual quantized pair, or a
   numerically faithful emulator, and regenerate output tok/step before quoting
   25.249 tok/s as anything other than projected.
4. **Dynamic work is omitted.** Acceptance comparison, cache crop/compaction,
   controller synchronization, and loop overhead are not compiled here.
5. **The quantized N=2 layout jump needs investigation.** Inspect the
   GEMV-to-GEMM layout policy and test whether forcing the vector path or a
   fused small-M systolic schedule removes the 58 ms discontinuity.
6. **Measure context sensitivity.** Repeat at multiple populated KV lengths
   after KV traffic accounting is fixed.
7. **Validate against RTL/silicon.** Voyager's schedule is a compiler estimate;
   op-by-op RTL and eventual Sphinx measurements are the validation target.

