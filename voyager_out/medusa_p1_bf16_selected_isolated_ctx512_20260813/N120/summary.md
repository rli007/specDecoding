# Voyager BF16 Medusa P=1 raw latency sweep

- Model: `lmsys/vicuna-7b-v1.3`
- Context: 512 valid tokens
- Tree sizes requested: [120]
- Target method: extrapolate
- Probe layers: [1, 2]
- Precision: unquantized BF16 target, heads, and KV cache
- P=1 head latency compiled once: 23.788240 ms
- Completed target points: 1/1

| N | target ms | P=1 heads ms | static total ms |
|---:|---:|---:|---:|
| 120 | 327.407146 | 23.788240 | 351.195386 |

No acceptance, normal-baseline, per-output-token, throughput, or speedup
calculation is included. Dynamic controller work is also excluded.

The target graph uses a dense causal-mask proxy with the same operation
shapes Voyager assigns to a dense tree mask. This is a latency model, not
a functional end-to-end Medusa export.
