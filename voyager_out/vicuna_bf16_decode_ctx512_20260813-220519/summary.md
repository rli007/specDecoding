# Voyager Vicuna-7B BF16 decode result

- Model: `lmsys/vicuna-7b-v1.3`
- Scope: full model (32 decoder layers compiled)
- Operation: one normal decode token, no speculative decoding
- Batch: 1
- Context/KV length: 512 tokens
- Precision: unquantized BF16 weights, activations, and KV cache
- Quantization check: PASS: no quantize/dequantize nodes found
- Estimated latency: **219.623101 ms**
- Estimated cycles: **219,623,101** at 1.0 GHz
- DRAM traffic: 13.574920 GB total
- Weight traffic: 13.214759 GB
- Activation traffic: 24.093 MB
- KV traffic: 336.069 MB
- Peak planned scratchpad: 1.365 MiB

This is a Voyager schedule estimate, not measured RTL or silicon latency.
DRAM timing and L2 bank geometry are modeling assumptions.
