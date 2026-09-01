# Stage 1 — quantized small-N layout diagnostic

Status: **complete**

Model: `meta-llama/Meta-Llama-3.1-8B`  
Scope: one decoder layer + final norm + `lm_head`, context 512, BF16 KV  
Precision: Sphinx NF4/INT6 mixed precision with INT1 attention mask  
Voyager: `2fc1428b0348da5397243cc458338642b5c49501`

## Results

| Layout policy | GEMV weight layout | N=1 ms | N=2 ms | N=4 ms | N=6 ms |
|---|---|---:|---:|---:|---:|
| systolic | kc | 6.413166 | 12.165615 | 12.190423 | 12.211288 |
| systolic | ck | 6.413166 | 12.165615 | 12.190423 | 12.211288 |
| pytorch | kc | 6.413166 | 12.165615 | 12.190423 | 12.211288 |

The three configurations produce **exactly identical cycle and DRAM-byte
reports at every N**.

## Findings

1. The large transition is entirely between N=1 and N=2:
   `12.165615 / 6.413166 = 1.897x`. N=2 to N=6 grows only 0.38%.
2. `--gemv_weight_layout kc|ck` has no effect on this quantized graph.
3. `--layout_policy pytorch` changes the printed `linear_mx` operand
   orientation relative to the systolic IR, but Voyager still selects a
   schedule with exactly the same modeled cost.
4. Weight traffic remains essentially fixed:
   384.529 MB at N=1 and 384.543 MB at N=6. Activation traffic grows from
   0.856 MB to 4.175 MB, far too little to explain the 5.75 ms jump.
5. `dram_kv_bytes` is zero for every point.

## Conclusion

The N=1 to N>1 penalty cannot be repaired with the exposed layout-policy or
GEMV-weight-layout flags. The compiler needs a new small-M mapping choice, such
as keeping N=2--6 on the MVU, batching several vector passes while retaining
the N=1 weight layout, or adding a low-overhead small-M systolic schedule.

Until that exists, quantized standard-SD and EAGLE target-verification
throughput must retain a compiler-artifact caveat.

## Provenance

- `systolic_kc/`: original four-point run
- `systolic_ck/`: original four-point run
- `pytorch_kc/`: N=1 from the safely interrupted multi-point run
- `pytorch_kc/N002`, `N004`, `N006`: isolated low-memory subprocesses

