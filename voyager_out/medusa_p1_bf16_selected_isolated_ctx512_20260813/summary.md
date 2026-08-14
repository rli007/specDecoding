# Selected-point BF16 Medusa P=1 latency sweep

- Model: `lmsys/vicuna-7b-v1.3`
- Context/KV length: 512 tokens
- Selected tree nodes: 1, 4, 8, 16, 32, 64, 96, 120, 128
- Target method: independent 1- and 2-layer Voyager schedules, affine-extrapolated to 32 layers
- Process isolation: every N ran in a fresh Python process
- Precision: unquantized BF16 weights, activations, and KV cache
- Medusa heads: all five heads at P=1, compiled independently for every point
- Head latency: 23.788240 ms at every point

| N | Target ms | P=1 heads ms | Static total ms | Target DRAM GB |
|---:|----------:|--------------:|----------------:|---------------:|
| 1 | 219.623101 | 23.788240 | 243.411341 | 13.574920 |
| 4 | 220.831434 | 23.788240 | 244.619674 | 13.636204 |
| 8 | 222.376974 | 23.788240 | 246.165214 | 13.722089 |
| 16 | 225.426391 | 23.788240 | 249.214631 | 13.893858 |
| 32 | 231.410015 | 23.788240 | 255.198255 | 14.231104 |
| 64 | 244.708609 | 23.788240 | 268.496849 | 14.985255 |
| 96 | 278.221101 | 23.788240 | 302.009341 | 16.835283 |
| 120 | 327.407146 | 23.788240 | 351.195386 | 19.185138 |
| 128 | 334.612609 | 23.788240 | 358.400849 | 19.565967 |

`Static total` is target verification plus P=1 head latency. It does not
include accepted-tokens-per-step, normal-baseline comparison, dynamic tree
construction, posterior selection, KV compaction, or controller overhead.

Each `N###` subdirectory contains the raw CSV, JSON, configuration, head
schedule spreadsheet, and Perfetto trace for that independently executed
point.
