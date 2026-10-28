# Current testbench and parameter map

## What “the testbench” currently consists of

There is not yet one unified DSE engine. The repository has four connected layers:

1. **Numerical execution:** Hugging Face/official decoder code runs real checkpoints, collecting target reference tokens, draft predictions, confidence, features, and per-round traces. Historical GPU runs use FP16; newer studies use BF16 and fake quantization. CPU probes isolate numerical mechanisms.
2. **Policy and proposal evaluation:** chain policies are replayed from saved predictions; tree/EAGLE studies generate actual proposals or replay saved trees against a sequential reference. This produces acceptance distributions and physical work counts.
3. **Hardware cost modeling:** PyTorch graphs are exported and quantized, then Voyager selects tilings, assigns buffers, plans scratchpad memory, and reports a schedule. Most recent target profiles compile one decoder layer plus the final norm/head and extrapolate the layer span.
4. **Joining acceptance and cost:** summarizers assign a compiled cost to each observed draft/verification/carry shape and divide committed output tokens by total modeled time.

The fifth layer needed for the paper—validation against cycle-accurate hardware or a measured deployment—is not established by the saved headline throughput results. A GPU used to collect acceptance is not automatically a GPU performance baseline.

```mermaid
flowchart LR
    A[Checkpoint + prompts + numerical contract] --> B[Sequential references / actual proposals]
    B --> C[Round traces: accepted tokens and physical shapes]
    D[Model graph + precision + hardware manifest] --> E[Voyager tiling and schedule]
    C --> F[Cost join and policy ranking]
    E --> F
    F --> G[Predicted latency per committed token]
    H[HLS / RTL or measured deployment] --> I[Model validation]
    E --> I
```

## Hardware configurations that must remain separate

| Configuration | Array / clock | DRAM BW | General scratchpad | Vector width / banks | Cache and workload basis |
| --- | --- | ---: | ---: | --- | --- |
| Presentation Sphinx target | 64×64 / about 1 GHz | Not specified by presentation | 2 MB general; 2.5 MB total SRAM | 128-wide MVU | Architectural target, not a complete experiment manifest |
| Legacy July–August and context-512 comparisons | Usually 64×64 / 1 GHz | Usually 64 GB/s | Early runs sometimes 2.5 MiB; later corrected to 2 MiB | 64 or corrected 128, depending on run | Context 512; many rates reuse FP16 acceptance |
| September 7 standard-SD/EAGLE searches | 64×64 / 1 GHz | 32 GB/s | 1,835,008 B = 1.75 MiB | Unspecified vector width falls back to 64; 16 banks × 32 B | Context 1024, 2048 allocated cache slots; standard SD KIVI2, EAGLE BF16 cache |
| September 23 compiler sensitivity | 64×64 / 1 GHz, with interventions | 64 GB/s baseline | 2 MiB baseline | 128 baseline; 16 banks × 32 B | Context 512, 2048 slots; KIVI enabled; accumulation double buffering off |
| September 29 controlled profile | 64×64 / 1 GHz | 64 GB/s baseline | 2 MiB | 128; 16 banks × 128 B | Context 1024, 2048 slots; BF16 persistent cache; KIVI disabled |

September 29 additionally sets local input/weight/accumulator buffer parameters to 512/1152/512, enables L2 and accumulator double buffering, and sets the DRAM access-latency parameter to 100. Its 16 GB DRAM capacity is a model setting. Earlier profiles often inherit 1024 local-buffer entries. Entry counts are not interchangeable with bytes; derive byte capacity from the HLS packing, precision, and number of banks/copies. The presentation’s 24/54/64 KB local capacities and the compiler’s corresponding entries need this explicit reconciliation.

At 64×64 and 1 GHz, 8.192 TOPS counts two operations per MAC. This is peak arithmetic under the assumed native mode, not achieved throughput or a precision-independent rate. “Vector width” in a compiler configuration also does not establish the physical utilization of every vector stage.

Evidence: [Sphinx parameters](../../docs/sphinx_hardware_parameters.md), [standard profiler](../../tools/profile_standard_sd_cost.py), [controlled override](../../research/specmquant_20260929/run_profile.py), and each run’s `summary.json`. Use the explicit hardware object in the result.

## Models and tensor dimensions

The following dimensions come from locally cached configurations; [the JSON index](cached_model_shapes.json) identifies their snapshot paths. Model identity remains distinct even where tensor dimensions match.

| Model / role | Layers | Hidden H | FFN I | Query / KV heads | Head dimension | Vocabulary |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| Llama-3.1-8B base / Instruct target | 32 | 4096 | 14336 | 32 / 8 | 128 | 128256 |
| Llama-3.2-1B draft | 16 | 2048 | 8192 | 32 / 8 | 64 | 128256 |
| JackFram-160M draft | 12 | 768 | 3072 | 12 / 12 | 64 | 32000 |
| JackFram-68M draft | 2 | 768 | 3072 | 12 / 12 | 64 | 32000 |
| AMD-135M draft | 12 | 768 | 2048 | 12 / 12 | 64 | 32000 |
| Qwama-0.5B-Instruct draft | 24 | 896 | 4864 | 14 / 2 | 64 | 128256 |
| Vicuna-7B v1.3 target / Llama-2 shape proxy | 32 | 4096 | 11008 | 32 / 32 | 128 | 32000 |
| EAGLE-3 adapter cost graph | 1 | 4096 | 14336 | 32 / 8 | 128 | Compiled reduced draft head: 32000 |

Where old configs omit KV heads, ordinary multi-head attention supplies the query-head count. Llama-3.2-1B and Qwama use tied embeddings in their cached configs; a cost model must distinguish shared storage from repeated reads. EAGLE-3’s adapter config may list the target vocabulary; its cost graph explicitly constructs the reduced 32000-way draft head.

### Symbols and actual shapes

- **B:** independent requests in a serving batch. Existing headline studies use B=1.
- **N:** physical rows in a target verification call, including the pending root. For chain SD with k guesses, N=k+1.
- **A:** accepted draft tokens. The usual committed advance is A+1, subject to EOS and final truncation.
- **C:** live committed context. **S:** allocated cache capacity; current profiles often have S=2048 even when C=512 or 1024.
- **D / K:** EAGLE expansion depth / frontier width. K here does not denote key tensors.
- **P:** committed feature rows processed by EAGLE carry.

For Llama-3.1-8B:

| Operation | Input and weight shapes | Output / work |
| --- | --- | --- |
| Q projection | X[B,N,4096], Wq[4096,4096] | [B,N,4096] → Q[B,32,N,128] |
| K or V projection | X[B,N,4096], Wkv[1024,4096] | [B,N,1024] → [B,8,N,128] |
| FFN gate/up | X[B,N,4096], W[14336,4096] | [B,N,14336] |
| FFN down | X[B,N,14336], W[4096,14336] | [B,N,4096] |
| Logit head | X[B,N,4096], W[128256,4096] | [B,N,128256], unless output rows are explicitly pruned |
| Attention scores | Q[B,32,N,128] × expanded/reused K[B,32,S,128]ᵀ | [B,32,N,S] |
| Persistent KV | Two tensors [B,8,S,128] per layer | Capacity differs from live-prefix work |

At B=1, N=24, S=2048, a full BF16 attention-score tensor occupies 3 MiB; N=60 gives 7.5 MiB. These exceed a 2 MiB general scratchpad. A tiled/fused implementation need not materialize the whole tensor, so this is a scheduling pressure, not proof of unavoidable DRAM traffic.

For this GQA target, all 32 layers’ K+V storage is 128 KiB per token in BF16, 64 KiB in ideal 8-bit, and 32 KiB in ideal 4-bit. Scale metadata, alignment, and residual storage are additional. A 128-token BF16 residual alone occupies 16 MiB across the model. Do not apply these numbers to the MHA 7B target: it has four times as many KV heads.

EAGLE carry uses embeddings[1,P,4096] and three-layer features[1,P,12288], projects the features to 4096, then applies a one-layer adapter; carry projects only the last row through its vocabulary head. A frontier call consumes K sibling rows and projects K logits. With D=5,K=6, the candidate-score pool is K+D·K²=186, while expansion calls process D·K=30 neural rows. A 24-node target tree verifies 24 physical rows, not all 186 scored candidates. These are different quantities.

## Precision and cache parameters: implemented versus proposed

| Axis | Existing implementation/evidence | Still needed |
| --- | --- | --- |
| Dense weights/activations | BF16 and Voyager block-64 NF4/INT6 variants; named qconfigs; standalone W4A4/W4A8 block-32 diagnostics | Native-format validation, per-layer and per-operator allocation under a quality bound |
| NVFP4 | No established native execution in these results | Implement exact encoding/scaling/accumulation; validate numerics, packing, bandwidth and supported hardware |
| KV cache | BF16; native KIVI2/residual128 in standard-SD searches; structural scale/rollback probes | Matched KV8/KV4; separate K/V sensitivity, residual and group-size sweeps, exact tree commits |
| Norms and softmax | BF16 in pinned cost probes | Controlled alternatives only if sensitivity and hardware support justify them |
| Quantization granularity | Quantizer axis, group size, codebook and scale rounding affect semantics | Record each in the run contract; test layout/branch invariance |
| Layer-specific precision | Small CPU draft-layer repair diagnostic | Full trained-checkpoint screen; separate draft acceptance from target quality |

The portable EAGLE quantizer quantizes a matmul’s left operand on axis −1 and right operand on axis −2. For attention, a reduction axis can span token rows. Masked siblings can therefore affect scales before their contribution is masked. A causal mask alone does not guarantee numerical isolation. The six failed live-quantized EAGLE checks make this a prerequisite for an exact decoder, not a minor numerical footnote.

“Quantize more → fewer accepted tokens” is a hypothesis, not a law. Acceptance depends on the relative draft and target distributions; saved INT6-activation rescues help some small drafters and hurt another. Quantizing the target also changes the reference model. Report target-quality loss separately from draft agreement.

## Software and execution provenance

Main entry points:

| Job | Source / saved outputs |
| --- | --- |
| Conventional draft/reference collection and policy replay | [standard_sd_search.py](../../tools/standard_sd_search.py); [search outputs](../../voyager_out/standard_sd_search_20260907); [raw logs](../../run_logs/standard_sd_search_20260907) |
| Standard tree and stopping policies | [tree search](../../tools/standard_sd_tree_search.py), [stopping](../../tools/standard_sd_stopping.py); corresponding `voyager_out/` and `run_logs/` folders |
| EAGLE numerical/proposal collection | [eagle3_search.py](../../tools/eagle3_search.py), [quantizer](../../tools/eagle3_quantization.py); [search outputs](../../voyager_out/eagle3_search_20260907) |
| Target cost | [profile_standard_sd_cost.py](../../tools/profile_standard_sd_cost.py), [tree wrapper](../../tools/profile_standard_sd_tree_cost.py) |
| EAGLE carry/frontier cost | [profile_eagle3_cost.py](../../tools/profile_eagle3_cost.py) |
| Controlled mapping audit | [run_profile.py](../../research/specmquant_20260929/run_profile.py); [campaign](../../research/specmquant_20260929/campaign.json) |
| Cloud execution | [scripts](../../scripts); local downloads under [run_logs](../../run_logs) |
| Hardware source | [local Voyager checkout](/Users/rli7/Desktop/voyager); not the same thing as a pinned compiler snapshot |

Historical compiler identities include inferred `2fc1428b`, recompiled `4c6579f`, a transient `4439baa`, pinned `67a0e907f02c8af29ec4061187e786fb89b97d23`, and a separate `9dc7e5...` comparison. The pinned compiler directory is a copied snapshot without its own Git repository. Running `git rev-parse` there can report the parent repository’s identity. The September 29 wrapper checks 150 source-file hashes against the intended Git blobs; preserve that identity method.

Current `tools/eagle3_quantization.py` and `tools/eagle3_search.py` have local modifications, and the tree replay tool is untracked in the captured status. The atlas describes the present source. A historical run is reproduced by its recorded source hashes/snapshot, not merely by rerunning today’s file.

## Cost and acceptance accounting

For a fully specified round:

```text
Tround = Tdraft serial calls + Ttarget verify(N,C,B)
       + Tcarry/catch-up + TKV commit/fold/rollback
       + Tselection/control + Ttransfers not already in those schedules

Predicted decode tok/s = total committed tokens / total modeled seconds
Latency per committed token = total modeled time / total committed tokens
```

Charge only the critical-path time of overlapping operations, not their summed busy times. Report any assumed overlap and validate it. In ordinary chain replay, the first proposal comes from carried logits, so there are usually k−1 draft decode calls; catch-up is often one or two rows and must respect residual-fold boundaries. Final rounds and initial prefill have different accounting.

For a one-layer target probe, current code uses `Tfull = Trest + (Lfull/Lprobe)·Tlayer_span`. The head belongs in `Trest`; multiplying the entire probe by 32 is wrong. A second-layer/full-model check is needed when inter-layer overlap or memory residency changes.

The existing workload is primarily MT-Bench subsets with one or two turns and caps of 128, 160, or 512 generated tokens. Base-model repetitions inflate long-tail acceptance. The October audits also reuse prior “held-out” sets for diagnosis, so those sets are no longer untouched final tests. Use fresh splits for final claims and report per-category, first-128-token, and full-output results.

## What to record in every future run

Save a manifest with: run ID; parent/control ID; source and compiler hashes; model/tokenizer revisions; prompt IDs and split; seeds; B,C,S and generation limits; decode algorithm and controller; quantization format/group/axis/scale/accumulator details; exact hardware capacities/bandwidths/buffering; validity status; and measured-versus-modeled provenance.

Save three linked tables: (1) per-round acceptance/proposals/physical shapes and failure reason; (2) per-kernel schedule/traffic/padding/spill/resource counters; (3) aggregate quality, latency and confidence intervals. Retain the actual command, source snapshot, raw trace path, and failure log. A compact proposed schema is in [the experiment plan](experiment_plan.md).

