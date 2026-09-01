# Stage 2 — context scaling and KV accounting

Status: **complete**

Scope: one Llama-3.1-8B decoder layer + final norm + `lm_head`, with
N={1,6,60}, context={128,1024,2048}, and both BF16 and Sphinx NF4/INT6.
Every point ran in a separate process with a 60-second cooldown.

## Latency

| Precision | N | Context 128 ms | Context 1024 ms | Context 2048 ms | 128→2048 |
|---|---:|---:|---:|---:|---:|
| BF16 | 1 | 23.986398 | 24.228602 | 24.505114 | +0.518716 |
| BF16 | 6 | 24.015083 | 24.185639 | 24.379911 | +0.364828 |
| BF16 | 60 | 24.740716 | 25.078712 | 25.608899 | +0.868183 |
| Sphinx quantized | 1 | 6.367929 | 6.479758 | 6.616983 | +0.249054 |
| Sphinx quantized | 6 | 12.155404 | 12.290702 | 12.452427 | +0.297023 |
| Sphinx quantized | 60 | 12.625064 | 12.949857 | 13.328445 | +0.703381 |

## KV classification finding

`dram_kv_bytes` is zero at all 18 points, but the context-dependent payload
appears in `dram_weight_bytes`:

- BF16 weight bytes increase by exactly 7,864,320 bytes from context 128 to
  2048 at every N. Dividing by 1,920 added tokens gives **4,096 bytes/token**.
  That exactly matches one layer of Llama-3.1-8B GQA BF16 K+V:
  `2 × 8 KV heads × 128 head_dim × 2 bytes = 4,096 bytes/token`.
- Quantized weight bytes increase by exactly 3,010,560 bytes, or
  **1,568 bytes/token**. That exactly matches INT6 K+V data plus one-byte
  scales per 64-value block:
  `2 × 8 × 128 × 6/8 = 1,536 data bytes`, plus `32 scale bytes`.

Conclusion: for these graphs the main KV payload is **charged but
misclassified as weight traffic**, rather than wholly omitted. Additional
context-dependent score/intermediate traffic appears in activation reads and
writes. The reporting category remains wrong and should be fixed before using
the KV column directly.

Machine-readable source: `context_sweep.csv`.

