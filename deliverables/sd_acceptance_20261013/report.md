# Where standard SD and tree decoding gain and lose tokens

Analysis of saved September 7–8 runs · prepared October 13, 2026

**The tree improves average accepted length in all three pairs, but only the 8B hybrid improves overall projected throughput. All three selected hybrids lose to their adaptive chains on the original held-out questions.** The most useful alternatives start near the root and then follow first-ranked continuations. A new diagnostic points to an overly long low-confidence tree trunk in the 7B/160M policy.

| Pair | Draft accepts / round: SD → hybrid | Rounds: SD → hybrid | Projected tok/s: SD → hybrid | All-question change | Held-out change |
|---|---|---|---|---|---|
| 7B / 160M | 6.25 → 6.53 | 706 → 680 | 35.32 → 34.15 | -3.32% | -3.82% |
| 7B / 68M | 4.40 → 4.57 | 948 → 920 | 31.05 → 31.05 | +0.00% | -3.17% |
| 8B / 1B | 4.33 → 4.70 | 960 → 899 | 16.56 → 17.32 | +4.62% | -3.66% |

Here “SD” is the frozen adaptive single-chain policy, and “hybrid” is the frozen tuning-selected tree/chain controller. Fixed-length SD is also included throughout the charts and CSVs. Each pair uses the same 5,120 output tokens in every replay. These are **Sphinx cost projections**, not measured GPU throughput or end-to-end hardware execution.

**The frequency chart shows both how often a length occurs and how many useful tokens it supplies.** Accepted length excludes the one target-supplied correction or bonus token. A round accepting four draft tokens emits five output tokens.

![Accepted length frequencies and contribution to accepted tokens](figures/01_accepted_length_frequency.png)

For 7B/160M, adaptive SD accepts at least eight tokens in just **35.8% of rounds**, but those rounds deliver **77.8% of all accepted draft tokens**. Protecting long successful chains matters more than a small improvement in mean length. For 8B, the peaks at four and twelve reflect the controller’s chosen budgets and the tree’s depth limit; they are censored by the policy, not intrinsic limits on model agreement.

The selected 8B hybrid’s length-zero count falls from **223/960 rounds (23.2%) to 113/899 (12.6%)**. Both include 51 rounds where the cache/output guard offers no draft nodes. Among rounds that actually offer candidates, the zero-accept rate falls from **18.9% to 7.3%**. The corresponding 7B/160M change is **18.3% to 13.6%**, and 7B/68M is **22.0% to 12.3%**. Round starts differ between policies, so these are operational rates, not paired measurements of the same prefixes.

**“Tokens gained” means more output per verification, not more total output.** All policies emit the same target sequence. Over a complete replay, accepted draft tokens + target-supplied tokens = 5,120, and target-supplied tokens = number of rounds. The 8B hybrid therefore replaces 61 target-supplied steps with 61 additional draft accepts. Its branches rescue 245 draft tokens at its own tree-mode starting prefixes, but that is a different, local counterfactual: resegmentation and controller feedback reduce the net saving to 61 rounds.

| Pair / policy | Accepted drafts | Target-supplied tokens | Proposed draft nodes | Unused nodes | Node utilization |
|---|---|---|---|---|---|
| 7B / 160M / chain | 4414 | 706 | 7086 | 2672 | 62.3% |
| 7B / 160M / hybrid | 4440 | 680 | 9103 | 4663 | 48.8% |
| 7B / 68M / chain | 4172 | 948 | 11367 | 7195 | 36.7% |
| 7B / 68M / hybrid | 4200 | 920 | 13840 | 9640 | 30.3% |
| 8B / 1B / chain | 4160 | 960 | 5656 | 1496 | 73.6% |
| 8B / 1B / hybrid | 4221 | 899 | 9555 | 5334 | 44.2% |

![Accepted and unused proposals](figures/02_proposal_utilization.png)

**The 7B tree loses on drafting cost; the 8B tree wins by reducing costly sequential drafting.** The table below is hybrid minus adaptive SD for the full 5,120-token output. Positive time is worse.

| Pair | Target verification Δ | Draft + catch-up Δ | Gather/controller Δ | Total Δ |
|---|---|---|---|---|
| 7B / 160M | -0.231 s | +5.159 s | +0.047 s | +4.975 s |
| 7B / 68M | +0.233 s | -0.426 s | +0.188 s | -0.005 s |
| 8B / 1B | -2.786 s | -10.941 s | +0.083 s | -13.644 s |

The 7B/160M hybrid saves 26 verification calls but proposes **2,017 extra nodes**. Wider verification nearly consumes the target-call saving; drafting adds 5.16 seconds. Its throughput is lower on **every one of the five questions**. The 68M hybrid is effectively tied overall: its entire modeled saving is about **4.6 milliseconds over 165 seconds**, much smaller than the uncertainty in runtime overhead.

The 8B hybrid proposes **3,899 extra nodes**, yet saves **10.94 seconds of draft time** because multiple branches share batched frontiers. Candidate count is not proportional to latency. It also saves 2.79 seconds of target time. This benefit is workload dependent: it helps tuning questions 81–83 by **10.9%, 7.5%, and 5.0%**, and loses on both held-out questions by **4.4% and 2.9%**.

![Projected costs and question-level effects](figures/03_costs_and_question_effects.png)

**Most wasted chain proposals are after the first wrong guess.** A failed chain has one first mismatch; later proposals sit behind that mismatch and cannot be committed in that verification. Their individual agreement with the true target continuation is not known from this replay and is not counted as independent rejection.

| Adaptive SD pair | First wrong proposals | Invalidated proposals after first wrong | Total unused | Tail share of unused |
|---|---|---|---|---|
| 7B / 160M | 428 | 2244 | 2672 | 84.0% |
| 7B / 68M | 768 | 6427 | 7195 | 89.3% |
| 8B / 1B | 442 | 1054 | 1496 | 70.5% |

Adaptive length already removes substantial waste relative to fixed SD: **1,491 unused proposals** for 7B/160M and **857** for 8B/1B. On 7B/160M it even accepts ten fewer draft tokens than fixed k=14, yet runs **5.8% faster**. Optimizing accepted length alone would miss that gain. Per-token stopping is a plausible next experiment, but these saved tables do not contain all wrong-path confidence trajectories needed to price it faithfully.

**The branch diagrams separate utilization from conditional usefulness.** A node’s utilization is accepts / times actually proposed. Conditional acceptance instead divides by times its parent was reached while the child was available. A side child may have low utilization but excellent acceptance after its rare parent succeeds. Paths are one-based draft ranks: `2.1.1` means second-ranked token, then first-ranked under that prefix, then first-ranked again. All node statistics below exclude hybrid rounds that selected a chain.

| Pair | Tree-mode rounds / all | Tree-mode accepted tokens | Side-path accepts | Side share of tree-mode accepts | Side accepts / all hybrid accepts |
|---|---|---|---|---|---|
| 7B / 160M | 171 / 680 | 466 | 65 | 13.9% | 1.5% |
| 7B / 68M | 662 / 920 | 2653 | 173 | 6.5% | 4.1% |
| 8B / 1B | 441 / 899 | 1090 | 245 | 22.5% | 5.8% |

![8B tree node utilization](figures/04_tree_usage_llama1b.png)

For **8B/1B**, the root-rank-2 subtree supplies **128 of 245 side-path accepts (52.2%)**: 62 at `2`, 41 at `2.1`, and 25 at `2.1.1`. Conditional on reaching its parent, `2.1` accepts **41/61 (67.2%)**, and `2.1.1` accepts **25/41 (61.0%)**. This is the clearest useful alternative path. The main spine still supplies **845/1,090 tree-mode accepts (77.5%)**; high-confidence chain mode supplies another 3,131 accepts.

The weakest 8B leaf is `1.1.1.2`: **7 accepts from 382 proposals (1.8%)**, only **4.2%** conditional on reaching the parent. Removing it improves projected throughput by just **0.022%**. Its low usage identifies it as expendable, but its marginal cost is also tiny because it adds no new draft frontier. Pruning low-usage leaves alone will not create a large speedup.

![7B/160M tree node utilization](figures/04_tree_usage_jack160.png)

For **7B/160M**, the root-rank-2 subtree supplies **49 of 65 side-path accepts (75.4%)**. The `1.2` subtree contributes eleven, and `1.1.2` contributes five. The tree runs only below confidence 0.6, where the root’s first-ranked candidate succeeds **71/165 times (43.0%)**. Nevertheless, this low-confidence tree drafts a rank-1 spine to depth 15. The depth-15 node is used **10/146 times (6.8%)**. That long conditional draft chain is the main allocation problem revealed by the replay.

![7B/68M tree node utilization](figures/04_tree_usage_jack68.png)

For **7B/68M**, the root-rank-2 subtree contributes **106/173 side-path accepts (61.3%)**. Its `2.1` continuation succeeds **48/58 times (82.8%)** after reaching `2`. The drafter is cheap, but weaker agreement requires 948 adaptive-chain verification rounds versus 706 for 160M. Target verification is **91.8%** of its adaptive-chain modeled time, versus **76.1%** for 160M; reducing draft parameter count does not compensate for the extra expensive verifier calls.

![Side-node absolute and conditional contributions](figures/05_side_node_contributions.png)

**Full-replay branch ablations identify a more useful 7B change than pruning tiny side leaves.** Removing main-spine depths 5–15 from the selected 7B/160M tree leaves an 11-node, depth-4 tree with the same side branches and confidence switch. It projects **35.67 tok/s**, up **4.46%** from the original hybrid and **1.00%** above adaptive SD. On the original held-out subset it reaches **40.89 versus 40.82 tok/s** for SD, a small **0.16%** difference. On first-128 runs it reaches **23.38 versus 22.53 tok/s** for SD. This is an exploratory candidate discovered on already examined data, not a new validated winner.

For 8B, deleting the entire `2` subtree drops throughput from **17.32 to 16.77 tok/s (−3.19%)**; removing all side branches drops it to **16.42 tok/s (−5.22%)**. The same 15-node tree used on every prefix reaches only **15.18 tok/s** and requires **1,223 rounds**, compared with 899 for the hybrid. The confidence switch preserves long easy continuations: a depth-4 tree on every prefix truncates useful chains.

![Full-replay branch-removal ablations](figures/06_branch_removal_ablation.png)

**More coverage does not automatically pay.** At the original 8B tree starting prefixes, the missing fifth rank-1 node would cover 134 observed stops. Appending that node nevertheless loses **1.19%** overall in full replay, although it gains **1.44%** on the old held-out subset. Adding `2.2` covers only ten observed stops but gains **0.55%** overall in this diagnostic. These are evidence about where to investigate, not grounds to widen the tree broadly. The full extension table is saved for inspection.

There is also a controller interaction: the recent-acceptance controller divides accepted length by the active tree’s maximum depth. Adding a deeper node changes this denominator even when that branch is never taken. The heuristic controller’s “full acceptance” test changes when maximum depth changes too. The ablations above replay the existing controller faithfully, so their effects include both topology and subsequent budget decisions. A clean next comparison should freeze or explicitly redesign that feedback convention before attributing all gains to a branch.

**Planned leaves, real misses, and cache boundaries need different treatment.** In 8B tree mode, 244 of 441 rounds end at a planned leaf, 157 miss an offered rank, 22 stop because cache pruning removes a needed path, and 18 are output/no-candidate guards. A leaf exit produces a target bonus; it is not a failed proposal. Among all 8B hybrid rounds, 51 offer no drafts at all. For 7B/160M the corresponding count is 46.

![Why acceptance stops](figures/08_stop_causes.png)

The original cache guard prevents unverified nodes from forcing an irreversible KIVI fold. Guard rounds are a real cost, but the data does not establish that removing them is safe. In the same-prefix comparison, physical tree-slot consumption loses only **0, 1, and 4 main-spine accepts** for 160M, 68M, and 1B respectively. On these traces, guard accounting matters for honest rejection statistics; it is not the main explanation for the 7B tree’s loss.

**Repeated continuations account for much of the easy agreement.** I marked a target position as repeated when the four-token sequence ending there had appeared earlier in the same turn. The first three positions per turn are excluded. This is a repetition diagnostic, not a language-quality score.

| Pair | Repeated 4-grams, all positions | Repeated after token 128 | Top-1 agreement on repeated | Top-1 agreement on first occurrences |
|---|---|---|---|---|
| 7B / 160M | 84.4% | 94.4% | 94.8% | 73.9% |
| 7B / 68M | 84.4% | 94.4% | 88.2% | 65.7% |
| 8B / 1B | 70.1% | 80.7% | 97.5% | 74.7% |

The two 7B drafters share the same target sequences, so their repetition rates are identical. For 160M, repeated-sequence agreement is **94.8%** versus **73.9%** on first occurrences; for 1B it is **97.5%** versus **74.7%**. Overall top-1 agreement is also not the same as acceptance at round starts: difficult prefixes occur disproportionately at verification boundaries.

![Horizon and workload sensitivity](figures/07_horizon_and_diverse_workload.png)

The frozen 7B adaptive chain falls from **35.32 tok/s on writing/full-512 to 22.53 on writing/first-128**; the separate diverse-five set gives **30.90 and 21.60** respectively. For 8B, writing rates are **16.56 and 13.80**, and diverse rates are **15.68 and 13.14**. On diverse coding, 8B accepts only **1.65 drafts per round** and reaches **10.03 tok/s**; diverse math accepts **9.45** and reaches **24.00 tok/s**. Each category contains only one question with two turns. Tree top-k rank traces were not saved for the diverse set, so its tree performance cannot be recovered from top-1 agreement alone.

**The next useful experiment is a frozen comparison on fresh diverse rank traces.** Keep adaptive SD as the 7B reference; include the compact 11-node low-confidence tree as a candidate. For 8B, keep the root-rank-2 continuation and the confidence switch, and test controller calibration before spending on broad expansion. Record accepted node IDs, proposed nodes, stop cause, active depth, requested budget, cache pruning, frontier widths, catch-up work, and per-stage measured time. This would test whether the current projected gains survive realistic continuations and actual block verification.

**Scope and reproducibility.** The primary comparison uses questions 81–85, two turns each, 512 output tokens per turn. Questions 81–83 originally selected policies; 84–85 were held out then. They are now reused for diagnostics, so the newly proposed changes require a fresh holdout. Drafts use NF4 weights / INT6 activations; targets, output traces, KIVI guards, tie rules, and confirmed cost anchors remain fixed within each pair. The benchmark contains only five independent question clusters; its thousands of rounds do not justify treating it as a large independent sample.

| Pair | Fixed SD | Adaptive SD | Selected hybrid |
|---|---|---|---|
| 7B / 160M | k=14 | heuristic_4_32 | 22 nodes, depth 15 below confidence 0.6; heuristic chain otherwise |
| 7B / 68M | k=14 | confidence_4_16_0.4 | 18 nodes, depth 13 below confidence 0.95; k=14 otherwise |
| 8B / 1B | k=7 | recent_4_12_0.8 | 15 nodes, depth 4 below confidence 0.8; recent-acceptance chain otherwise |

“Same tree, always on” is the selected hybrid’s exact topology with its switch disabled, not a separately reselected best fixed tree. The selected 68M topology has 18 nodes; the older report’s 17-node refined-family entry is a different fixed-tree finalist. This avoids mixing policies or rewarding a tree by comparing it only against an untuned long chain.

The analysis reproduces saved fixed-SD, adaptive-SD and selected-hybrid token counts, verification counts, modeled costs and throughput to 1e−10 relative tolerance. Node accepts sum to tree-mode accepted tokens, and chain mismatches plus invalidated tails sum to unused proposals. The original 160M and 1B finalists had sequential GPU branch validation; the 68M tree and these new modifications did not. No new GPU jobs were launched. Compiled multi-token numerical equivalence, full cache commit/fold behavior and end-to-end runtime remain outside what these traces establish.

Source files and SHA-256 hashes are in [manifest.json](data/manifest.json). The original replay implementations are `tools/standard_sd_search.py` and `tools/standard_sd_tree_search.py` in the source project. Primary results come from `voyager_out/standard_sd_tree_search_20260907/comparison.json` and the three `run_logs/standard_sd_tree_search_20260907/**/ranks.json` files. The separate diverse agreement files are also listed in the manifest.

Reproduce with `python analyze.py --repo /path/to/specDecoding` and `python make_report.py`. Dependencies: Python, NumPy, Matplotlib and Markdown. Outputs are local analysis artifacts; source experiments and decoder logic are unchanged.

**Downloadable analysis tables:** [accepted-length frequencies](data/accepted_length_frequency.csv), [every verification round](data/rounds.csv), [node usage](data/node_usage.csv), [policy totals](data/policy_summary.csv), [branch-removal results](data/branch_ablations.csv), [all subtree-removal results](data/all_node_subtree_ablations.csv), [single-node extension diagnostics](data/exploratory_single_node_extensions.csv), [missing edges](data/tree_missing_edges.csv), [depth survival](data/depth_survival.csv), [repetition](data/repetition_diagnostics.csv), [diverse follow-up](data/diverse_followup.csv), and [full numerical summary](data/summary.json).
