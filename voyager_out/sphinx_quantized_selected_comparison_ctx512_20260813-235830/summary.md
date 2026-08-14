# BF16 versus Sphinx-quantized Vicuna/Medusa latency

- Model: `lmsys/vicuna-7b-v1.3`
- Context/KV length: 512 tokens
- Target estimates: isolated 1-/2-layer probes extrapolated to 32 layers
- Sphinx quantization: NF4/codebook linears, INT6 attention, FP8 E5M3 scales
- KV cache: BF16 in both comparisons
- BF16 normal baseline: 219.623101 ms
- Quantized normal baseline: 74.003206 ms
- Baseline quantization speedup: 2.968x
- BF16 P=1 heads: 23.788240 ms
- Quantized P=1 heads: 6.281248 ms

| N | BF16 target ms | BF16 Medusa ms | Quant target ms | Quant Medusa ms | Quant vs BF16 Medusa | Quant break-even accepted |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 219.623101 | 243.411341 | 74.003206 | 80.284454 | 3.032x | 1.085 |
| 4 | 220.831434 | 244.619674 | 125.491182 | 131.772430 | 1.856x | 1.781 |
| 8 | 222.376974 | 246.165214 | 126.973856 | 133.255104 | 1.847x | 1.801 |
| 16 | 225.426391 | 249.214631 | 129.926240 | 136.207488 | 1.830x | 1.841 |
| 32 | 231.410015 | 255.198255 | 135.791364 | 142.072612 | 1.796x | 1.920 |
| 64 | 244.708609 | 268.496849 | 147.070595 | 153.351843 | 1.751x | 2.072 |
| 96 | 278.221101 | 302.009341 | 207.309889 | 213.591137 | 1.414x | 2.886 |
| 120 | 327.407146 | 351.195386 | 254.557160 | 260.838408 | 1.346x | 3.525 |
| 128 | 334.612609 | 358.400849 | 270.352606 | 276.633854 | 1.296x | 3.738 |

Medusa rows include all five heads at P=1. Break-even accepted tokens
is `Medusa step latency / matching normal baseline latency`. Dynamic
candidate construction, selection, KV compaction, and controller work
remain excluded. No quantized acceptance measurement is assumed.
