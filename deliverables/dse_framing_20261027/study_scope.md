# Study scope behind the DSE introduction

October 27, 2026. These are proposed scope decisions, not completed experiments.

## Representative design space

| Axis | Initial coverage | How to keep the study bounded |
| --- | --- | --- |
| Architecture scale | Sphinx; a mobile-scale systolic design; a server-scale systolic design informed by a commercial accelerator | Select three coherent resource bundles before varying individual parameters. SRAM capacity, SRAM bandwidth, DRAM capacity, and DRAM bandwidth remain separate quantities. |
| Execution organization | Matrix engine, vector/GEMV engine, and software-managed scratchpad | First validate the existing mapping, then test a small number of alternative schedules or hardware changes. |
| Decode method | Sequential; conventional draft-model SD; EAGLE-3-style tree SD | Use the same target within each comparison and retune each method within an equal search budget. |
| Algorithm parameters | Draft length; tree budget, depth, and width | Screen using actual accepted-length distributions and costs, then validate selected configurations on fresh workloads. |
| Numerical precision | Uniform reference; selected low-bit formats; limited layer-wise upgrades; 4-bit and 8-bit KV storage plus a reference | Screen sensitive operations or layer groups before testing combinations; validate interactions among the selected upgrades. Specify the numerical format, grouping, scales, accumulation, and conversion path. |
| Workload | Batch one plus representative server batches; short and long contexts | Choose points around bottleneck transitions and memory limits. Use the same prompt set, generation rules, and output-length accounting within each comparison. |

Target precision and draft precision answer different questions. Target precision changes the reference model and requires quality evaluation. Draft precision changes proposal cost and agreement with that reference. A decrease in precision does not imply a universal, monotonic decrease in accepted length; the relationship must be measured. KV storage precision is also distinct from the precision used to compute K/V projections and attention.

The existing Sphinx NF4/INT6 path is distinct from NVFP4. NVFP4 should be an explicit numerical configuration where it can be executed or modeled faithfully. Any unsupported native format requires an explicit conversion/emulation path and its cost. Trainium2 documentation lists its supported tensor-engine formats; NVIDIA documents NVFP4 hardware support on Blackwell. Neither a shared bit width nor a byte-count reduction establishes equal arithmetic throughput. [Trainium2 architecture](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/arch/neuron-hardware/neuron-core-v3.html), [NVFP4](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/).

## Comparison and modeling rules

- **Fix the numerical target within each decoding-method comparison.** Record greedy agreement or the appropriate sampling correctness checks, including quantization-group and KV rollback behavior. A sequential-target oracle can screen proposals but does not establish correctness of packed verification.
- **Use distinct latency and serving objectives.** Batch-one evaluation reports time per committed token. Batched serving reports aggregate committed tokens/s together with per-request latency and the batching policy. A batch-one server run is a useful diagnostic; the serving comparison also needs realistic batching.
- **Separate architectural isolation from product comparison.** Controlled models can match compute throughput at specified precisions and memory resources. Native devices differ in resource balance, supported formats, kernels, and scheduling. Report both kinds of evidence with their own assumptions.
- **Charge the complete critical path.** Include drafting, verification, quantization/conversion, accepted-state maintenance, tree management, synchronization, and transfers. Account for overlap through dependencies; overlapping busy times cannot simply be summed.
- **Make GEMV reuse concrete.** Reusing a weight tile across several ready vectors can reduce repeated transfers. Candidate vectors or independent requests provide this opportunity. Serial token dependencies and scratchpad capacity constrain reuse across successive autoregressive steps. Adding vector lanes alone does not guarantee shared weight delivery.
- **Validate the model before optimizing it.** Inspect compiler dispatch, generated schedules and code, buffer traffic, and pipeline timing. Use kernel measurements and available RTL/HLS evidence to check the internal feed and overlap assumptions. Voyager occupancy or latency estimates alone do not prove physical hardware behavior.
- **Measure search quality.** Reserve small subspaces for exhaustive evaluation and hold out additional workload/hardware settings. Report latency prediction error, selected-configuration performance gap, experiment count, and exploration time. Layer-isolation screens are a first stage; mixed-precision interactions need subsequent validation.

## Figures that would support the paper

| Figure | Main question answered |
| --- | --- |
| End-to-end time per committed token and phase breakdown for the three decoding methods | Where does each method spend time, and why does the winner change? |
| Verification width versus latency, internal/DRAM traffic, and effective utilization | Which additional positions are inexpensive, where are the discontinuities, and which engine or transfer path causes them? |
| Layer-precision sensitivity versus execution cost | Which precision changes affect target quality or draft acceptance enough to justify their cost? Use separate panels for those two effects. |
| Best-method maps over batch size and context length, with separate hardware/KV-precision panels | How do request batching and cache traffic shift the useful region for speculation? |
| Accepted-length survival curves and stop-cause breakdowns | Are useful continuations limited by first-token disagreement, tree budget, depth, EOS, or state-management constraints? |
| Search effort versus selected-configuration performance gap | Does the DSE tool find strong configurations with substantially fewer evaluations? |

These are figure specifications. No unmeasured values or prospective gains should be plotted as results.

## Candidate improvements to test after characterization

1. Shared weight delivery to multiple GEMV lanes for verification or independent requests.
2. Shape-dependent selection or partitioning between matrix and vector resources.
3. Precision upgrades for layers or state-producing operations whose acceptance/quality benefit exceeds their measured execution cost.
4. Draft/tree policies that respond to the measured verification cost curve, including batch and context effects.

Each candidate must be compared with a retuned baseline under the same resource and quality constraints. Generic hardware-aware tree selection and matrix/vector reconfiguration already have direct precedents in [Sequoia](https://arxiv.org/abs/2402.12374), [SMART](https://arxiv.org/abs/2604.09731), and [SPECTRA](https://arxiv.org/abs/2609.24847). A more specific mechanism and new evidence are needed to establish an additional contribution.
