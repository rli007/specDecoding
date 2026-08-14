# Voyager BF16 Medusa P=1 raw latency sweep

- Model: `lmsys/vicuna-7b-v1.3`
- Context: 512 valid tokens
- Tree sizes requested: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128]
- Target method: extrapolate
- Probe layers: [1, 2]
- Precision: unquantized BF16 target, heads, and KV cache
- P=1 head latency compiled once: 23.788240 ms
- Completed target points: 5/128

| N | target ms | P=1 heads ms | static total ms |
|---:|---:|---:|---:|
| 1 | 219.623101 | 23.788240 | 243.411341 |
| 2 | 220.049962 | 23.788240 | 243.838202 |
| 3 | 220.449274 | 23.788240 | 244.237514 |
| 4 | 220.831434 | 23.788240 | 244.619674 |
| 5 | 221.245855 | 23.788240 | 245.034095 |

No acceptance, normal-baseline, per-output-token, throughput, or speedup
calculation is included. Dynamic controller work is also excluded.

The target graph uses a dense causal-mask proxy with the same operation
shapes Voyager assigns to a dense tree mask. This is a latency model, not
a functional end-to-end Medusa export.
