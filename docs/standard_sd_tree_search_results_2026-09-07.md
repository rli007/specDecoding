Standard-SD tree search — September 7, 2026

**Result:** the useful shapes are narrow trees with a strong main chain. Broad balanced trees lose. The 8B candidate benefits from using a small tree on uncertain prefixes and an adaptive chain on confident prefixes. The 7B adaptive chain remains the stronger default. These are Sphinx projections, not measured hardware throughput.

Screened **2,139 topology/controller candidates across three drafters**: JackFram 160M and 68M for Llama-2-7B, and Llama 3.2 1B for Llama-3.1-8B base. Drafts use NF4 weights / INT6 activations; target precision remains `mxnf4_attn_head_int6`, BF16 norms/softmax and KIVI. Hardware is 32 GB/s, 1.75 MiB scratchpad, context 1024, 2048 cache slots, 64×64 matrix array, inherited vector width 64 and 1 GHz.

**Selected using tuning questions 81–83, then evaluated on 84–85:**

| Drafter / target | Selected tree policy, all questions | Prior tuning-selected chain | All-question change | Held-out change |
|---|---:|---:|---:|---:|
| jack160 / 7B | 34.15 tok/s | 35.32 tok/s | -3.3% | -3.8% |
| jack68 / 7B | 31.05 tok/s | 31.05 tok/s | +0.0% | -3.2% |
| llama1b / 8B | 17.32 tok/s | 16.56 tok/s | +4.6% | -3.7% |

The alternate 8B controller using the same tree with a +2/−1 chain schedule reaches **17.69 tok/s** and 25.22 tok/s on held-out questions. It was a near-leading tuning finalist, not the tuning winner; choosing it after examining held-out results would consume that holdout. The earlier best-screened INT6 chain is about 16.79 tok/s, so the tree improvement is modest rather than a new large speedup.

**Concrete 8B tree:** 15 draft nodes, maximum depth 4, with draft forward widths **3, 3, 2**. Children are selected by their rank under their own parent prefix. The tree favors rank 1, includes rank 2 alternatives near the root, and includes limited rank 3 alternatives. It needs 16 target verification positions including the pending root.

![Selected 8B rank tree](../voyager_out/standard_sd_tree_search_20260907/tree_llama1b.png)

Use this tree when the carried draft maximum probability is below 0.8. Otherwise choose a chain of length 12 if recent acceptance is at least 0.8, or length 4 otherwise. Initialize recent acceptance to 0.5 and update it after each nonempty step as `0.75 * old + 0.25 * accepted / active_depth`. The alternate controller starts its chain budget at 8, adds 2 after reaching the active depth, subtracts 1 otherwise, and clamps to [2,24]. Both controllers reset per turn and use only information available before verification.

**Concrete 7B tree:** 22 nodes, depth 15, mostly a rank 1 chain with short rank 2 branches near the root. Its selected hybrid uses the tree below confidence 0.6 and an adaptive chain bounded to [4,32] above it. Neither that tree nor the cheaper 68M tree justifies replacing the current 160M adaptive chain on this workload.

![Selected 7B rank tree](../voyager_out/standard_sd_tree_search_20260907/tree_jack160.png)

**Shape comparison:** each row below is the shape from that family selected on tuning questions, with all-question throughput shown. These rows are fixed trees/chains; the confidence-switch controllers above are separate.

| Drafter | Shape family | Draft nodes | Maximum depth | Projected tok/s |
|---|---|---:|---:|---:|
| jack160 | refined | 22 | 15 | 33.29 |
| jack160 | comb | 22 | 16 | 33.12 |
| jack160 | weighted | 16 | 13 | 33.00 |
| jack160 | learned | 16 | 12 | 32.99 |
| jack160 | chain | 14 | 14 | 33.39 |
| jack160 | root_fan | 24 | 12 | 29.86 |
| jack160 | balanced | 30 | 4 | 20.53 |
| jack68 | refined | 17 | 13 | 30.89 |
| jack68 | weighted | 16 | 13 | 30.96 |
| jack68 | comb | 16 | 12 | 30.69 |
| jack68 | learned | 16 | 15 | 30.39 |
| jack68 | chain | 14 | 14 | 30.49 |
| jack68 | root_fan | 24 | 12 | 27.58 |
| jack68 | balanced | 30 | 4 | 20.26 |
| llama1b | refined | 17 | 5 | 15.53 |
| llama1b | weighted | 16 | 4 | 15.15 |
| llama1b | comb | 11 | 4 | 15.26 |
| llama1b | learned | 16 | 4 | 15.05 |
| llama1b | root_fan | 8 | 4 | 14.87 |
| llama1b | balanced | 14 | 3 | 13.92 |
| llama1b | chain | 4 | 4 | 14.73 |

The chain family in the initial shape grid used depths {4,6,8,12,14,16,20,24,32}; the controls in the first table come from the previous complete 1–32 chain/controller sweep. This distinction matters for 8B, whose best fixed length was 7.

**Efficient search procedure:**

1. Collect top 8 draft token IDs/probabilities and the target token rank at every committed target prefix. All 15,360 positions reproduced the prior validated chain argmax exactly. Reuse the existing quantized target traces; no target generation was needed.
2. Enumerate chains, root fans, balanced binary/ternary trees, main-chain trees with short side branches, weighted-rank trees, and prefix-frequency trees learned only from tuning questions. Search at most 64 draft nodes, depth 32, rank 8.
3. Refine leading trees with two rounds of leaf deletion/addition/exchange. Then screen a small set of confidence switches between each leading tree and fixed, recent-acceptance, or +2/−1 chains. Choose on tuning throughput, not held-out throughput.
4. Validate selected policies by executing every actual draft branch with residual-cache rollback and comparing accepted paths and confidence decisions with the rank-table predictions. These GPU timings are validation costs, not the projected Sphinx execution schedule.

**Why rank replay is sufficient for this search:** the topology is a fixed prefix-closed set of rank tuples selected before drafting. The true target continuation follows one rank path through that tree. Its ranks determine accepted depth; all off-path forward widths are fixed by topology. The controller never looks at future target ranks. This argument would not price a dynamically expanded tree whose pruning depends on off-path confidence; that more general search was not claimed here.

**Costs and hardware constraints included:**

- Target verification costs N=`draft nodes + 1`, not logical tree depth. Draft expansion costs one full forward for each nonempty internal-node frontier, priced at its actual width. Leaf nodes need no draft forward until they are selected for commit.
- After verification, an accepted internal node needs one correction forward. An accepted leaf needs its own forward plus the bonus token, priced as width 2 unless a residual boundary requires two width 1 forwards. Initial prefill is excluded.
- Unverified nodes use contiguous physical residual-cache slots. A node cannot trigger an irreversible KIVI fold. Trees are pruned in their saved parent-before-child priority order to fit both remaining physical slots and remaining output depth. No hypothetical unlimited branch buffer is assumed.
- Additional tree costs include read/write traffic for selected target/draft BF16 residual KV, an extra vocabulary scan for branching parents, and an assumed controller allowance of 10 microseconds per candidate. Controller arithmetic and DMA performance are not compiled measurements. Sensitivity at 0, 10, 50, 100 microseconds/candidate is saved for each finalist.
- New causal cost anchors cover target N=49,65 and draft frontier N=4,8,16,32. Existing matched anchors cover the smaller widths. Other widths are interpolated. Explicit runtime tree masks and independent depth position IDs were also compiled for target N=33 and drafter N=4: all passed, and their cost differences from causal proxies were below 0.4%. Additional direct probes confirm the leading N=16/23 target and N=3 frontier costs; final tables use these confirmations.
- Costs still extrapolate decoder-layer schedules to full depth. Target 7B probes use seeded random, architecture-matched weights. The previous one-/two-layer consistency checks apply; this is not silicon validation.

**Limits and interpretation:** five writing questions are a screen. The selected 8B tree helps the tuning questions but loses some held-out speed; the alternate controller looks better overall but needs fresh evaluation data before promotion. Broad balanced trees spend verification work on alternatives while limiting accepted depth. The 68M drafter is cheap, but its weaker agreement still prevents it from becoming the 7B leader. First-128-token rates, per-turn timings, and overhead sensitivity are in `comparison.json`.

Actual compiled quantized tree verification, batched draft frontier numerical equivalence, KIVI commit/fold behavior, and whole-request prefill/controller/transfer time remain unvalidated. The GPU branch check uses the sequential quantized draft with rollback and saved sequential target outputs. Compiler success establishes that explicit masks and positions can be scheduled; it does not establish end-to-end numerical equivalence.

**Artifacts:** [ready-to-load rank topology/configuration](../voyager_out/standard_sd_tree_search_20260907/selected_trees.json), [full comparison](../voyager_out/standard_sd_tree_search_20260907/comparison.json), [search and validator](../tools/standard_sd_tree_search.py), [explicit tree compiler probe](../tools/profile_standard_sd_tree_cost.py), [Modal runner](../scripts/run_standard_sd_tree_on_modal.py).

Run `python tools/prepare_standard_sd_tree_costs.py` to assemble initial costs; run `python tools/standard_sd_tree_search.py search --agreement <ranks.json> --costs <costs.json> --output <search.json>` for each drafter. Then `python tools/report_standard_sd_tree_search.py` regenerates this report and figures. Raw rank/validation files live in gitignored `run_logs/standard_sd_tree_search_20260907/` and the existing Modal results volume. The compiler is pinned to `67a0e907f02c8af29ec4061187e786fb89b97d23`.

**Completed validation:** 3 finalist policies, 2,334 verification steps, and 21,204 actual draft branch forwards matched rank replay. Ten local tests passed, including rank-tree acceptance, chain equivalence, argmax ties, physical cache capacity, and correction/bonus accounting. The 68M screen finalist was not promoted to full branch validation.

**Compute:** 6 recorded A100 invocations, approximately $0.83 in timed GPU/CPU/memory resources. Startup and image build are excluded; this is an estimate, not an invoice. Rank collection and finalist checks used Modal; topology search and compiler probes ran locally. See [spend.json](../voyager_out/standard_sd_tree_search_20260907/spend.json).
