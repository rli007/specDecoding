# Vicuna-7B EAGLE-1 Sphinx projection

- Measured workload: 40 turns, 31414 output tokens, 10071 EAGLE steps
- Measured output yield: **3.119253 tokens/step**
- Target verification: N=26 dense tree-cost proxy
- Tree frontiers: `[4, 8, 8, 3, 2]` plus one incremental cache-carry forward between steps
- Context/KV length: 512; KV cache remains BF16

| Precision | Normal ms/token | Target ms/step | Tree draft ms/step | Carry ms/step | Total ms/step | ms/output | tok/s | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bf16 | 219.623101 | 229.231943 | 60.331673 | 11.992070 | 301.555686 | 96.675600 | **10.344** | **2.272x** |
| sphinx_quantized | 74.003206 | 133.627639 | 31.117175 | 6.144471 | 170.889285 | 54.785318 | **18.253** | **1.351x** |

## Matched Vicuna snapshot

| Precision | Method | N | tokens/step | tok/s | Speedup |
|---|---|---:|---:|---:|---:|
| bf16 | EAGLE-1 | 26 | 3.1193 | 10.344 | 2.272x |
| bf16 | Medusa-1 P=1 projection | 64 | 2.4039 | 8.953 | 1.966x |
| sphinx_quantized | EAGLE-1 | 26 | 3.1193 | 18.253 | 1.351x |
| sphinx_quantized | Medusa-1 P=1 projection | 32 | 2.2817 | 16.060 | 1.188x |

The existing Vicuna-160M standard-SD run has measured acceptance but not yet a scope-matched compiled draft cost, so it is intentionally absent from this latency table.

## Important caveats

- These are Voyager latency projections plus FP16 GPU-measured acceptance, not measured Sphinx wall-clock throughput.
- The BF16 N=26 target and the quantized N=26 target are 1-/2-layer affine extrapolations to 32 decoder layers.
- The quantized target wrapper omits embedding lookup and is not perfectly scope-matched to the full-HF BF16 target graph.
- Quantized acceptance is assumed equal to the measured FP16 acceptance; quantization quality is deliberately deferred.
- Candidate construction, top-k selection, posterior evaluation, accepted-path KV compaction, and controller overhead remain excluded.
- Voyager reports dram_kv_bytes=0 for the quantized cached-attention graphs, so KV traffic is absent or misclassified.
- The incremental EAGLE carry cost assumes a deployable persistent drafter cache; the current reference decoder rebuilds that cache from the full prefix for inspectability.
