# EAGLE acceptance, unused work, and tree depth

Analysis of saved EAGLE-1 and EAGLE-3 experiments · October 13, 2026

**The best supported EAGLE-3 tuning choice remains the compact 24-position tree.** It accepts fewer drafts per round than the original 60-position tree, but reduces verification and candidate-management cost enough to project **20.24 versus 19.53 tokens/s (+3.6%)**. The 28-position alternative is almost tied. Deeper trees, reserved long paths, copied branches, and BF16 drafting do not improve the selected configuration in these saved experiments.

These are acceptance measurements from saved traces combined with a compiler-based decode cost model. **The modern quantized results use a sequential-target oracle; actual quantized tree verification failed exact agreement in all six saved checks.** Thus the speed figures describe tuning candidates, not a demonstrated lossless implementation. No new inference was run for this analysis.

**How to read the counts.** Accepted length here means **draft tokens emitted**, excluding the one target-supplied root emitted in each round: `accepted = appended_width − 1`. The useful output is `accepted + 1`. A zero-accept round still emits that root. `N / D / K` means target verification positions including the root / recurrent draft expansion rounds / frontier width. Initial draft prediction precedes the D expansions, so D5 can supply **six draft tokens**, or seven total output tokens. A proposal omitted before verification and a verified branch that is not emitted are different sources of unused work; neither should automatically be called a target rejection.

**What data can be compared.** Historical official EAGLE-1 uses Vicuna-7B-v1.3 and EAGLE-3 uses Llama-3.1-8B-Instruct: 20 writing/roleplay questions, two turns each, a 512-token cap, FP16 execution. Those models generate different output streams. The controlled modern EAGLE-3 comparison replays the **same 1,820 token IDs** across 12 first-turn prompts in six categories, with a 256-token cap. Six prompts were used for tuning and six held out. Natural end-of-sequence makes lengths unequal. The October runs reproduce the original control's complete accepted-block sequence, and all ten retrieved raw files match their previously saved SHA-256 hashes.

**Accepted-length frequency**

![Accepted draft-length frequency and each length’s contribution to useful accepted tokens](figures/01_accepted_length_frequency.png)

| EAGLE-3 N / D / K | Rounds | Drafts accepted / round | Total output / round | Zero-accept rounds | Projected tok/s | Held-out tok/s |
| --- | --- | --- | --- | --- | --- | --- |
| 60 / 5 / 10 | 378 | 3.815 | 4.815 | 6.9% | 19.53 | 20.46 |
| 24 / 5 / 6 — frozen selection | 424 | 3.292 | 4.292 | 11.1% | 20.24 | 20.94 |
| 28 / 5 / 6 — alternative | 416 | 3.375 | 4.375 | 10.8% | 20.32 | 20.90 |

All three rows emit the same 1,820 tokens. The 60-position tree contributes 1,442 accepted draft tokens plus 378 roots; the 24-position tree contributes 1,396 accepted drafts plus 424 roots. The extra 46 accepted drafts in the larger tree therefore save 46 target invocations, but do not reduce overall modeled time.

| Drafts accepted | 60 / 5 / 10 count (%) | 24 / 5 / 6 count (%) | 28 / 5 / 6 count (%) |
| --- | --- | --- | --- |
| 0 | 26 (6.9%) | 47 (11.1%) | 45 (10.8%) |
| 1 | 39 (10.3%) | 44 (10.4%) | 37 (8.9%) |
| 2 | 50 (13.2%) | 82 (19.3%) | 81 (19.5%) |
| 3 | 49 (13.0%) | 61 (14.4%) | 59 (14.2%) |
| 4 | 40 (10.6%) | 49 (11.6%) | 49 (11.8%) |
| 5 | 48 (12.7%) | 37 (8.7%) | 38 (9.1%) |
| 6 | 126 (33.3%) | 104 (24.5%) | 107 (25.7%) |

The deepest six-token accepts matter: they supply **52.4% of all accepted drafts** for the 60-position tree and **44.7%** for the 24-position tree. Removing the final round of every answer, to reduce EOS/length-censoring effects, leaves zero-accept rates of **6.3% versus 10.4%**. The larger tree improves agreement across the distribution; its loss is economic, not lower acceptance.

In the historical official traces, EAGLE-1 accepts **2.61 drafts/round**, with 10.7% zero accepts; EAGLE-3 accepts **4.13**, with 5.8% zero accepts. EAGLE-1 reaches its maximum five drafts in 19.6% of rounds, supplying 37.5% of its accepted tokens. EAGLE-3 reaches six in 42.4% of rounds, supplying 61.6%. These describe each recorded model/workload; they do not isolate an EAGLE-1-to-3 algorithm improvement. The main histograms include final blocks; uncensored-prefix summaries are exported separately.

**Where tokens and work are gained or lost**

![Candidate scoring, verified nodes, accepted tokens, and modeled cost per output token](figures/02_candidate_work_and_cost.png)

| Work over the common 1,820-token output | 60 / 5 / 10 | 24 / 5 / 6 |
| --- | --- | --- |
| Candidate scores considered | 192,780 | 78,864 |
| Candidates omitted from selected neural tree | 170,478 | 69,112 |
| Draft nodes verified | 22,302 | 9,752 |
| Draft tokens accepted | 1,442 | 1,396 |
| Verified draft nodes not emitted | 20,860 | 8,356 |
| Neural frontier rows | 18,900 | 12,720 |
| Sequential frontier calls | 1,890 | 2,120 |

Only **6.47%** of the larger tree's verified draft nodes become output, versus **14.32%** for the compact tree. This is node utilization, not an independent per-token correctness probability: alternatives can be useful insurance while only one path is emitted. Candidate-score counts also are not neural-forward counts. Each expansion scores K children for each of K frontier rows, yielding `K + D×K²` pool entries, while it runs only `D×K` frontier rows. Counting scored candidates as separate model calls would severely exaggerate compute.

| Modeled seconds for 1,820 output tokens | 60 / 5 / 10 | 24 / 5 / 6 | 24 minus 60 |
| --- | --- | --- | --- |
| Target verification | 74.072 | 70.470 | -3.601 |
| Draft expansion | 13.787 | 15.174 | +1.387 |
| Accepted-feature carry | 2.910 | 3.271 | +0.361 |
| Controller allowance | 2.155 | 0.890 | -1.264 |
| Extra data movement | 0.259 | 0.136 | -0.124 |
| Total decode model | 93.183 | 89.942 | -3.241 |

The compact tree removes **12,504 target verification positions**, saving 3.60 seconds in target work despite 46 more invocations. Candidate-management allowance saves another 1.26 seconds. Draft expansion becomes **1.39 seconds more expensive**, even with fewer rows, because it needs 230 more serial frontier calls. The compiled width-6 and width-10 frontiers cost roughly 7.16 and 7.30 ms per call: narrower batches do not proportionally reduce weight traffic or latency. Total saving is 3.24 seconds, producing the 3.6% throughput gain. Target verification still accounts for **78.4%** of selected-tree modeled time; expansion is 16.9%, and accepted-feature carry is 3.6%.

The token accounting also avoids a misleading interpretation: unused proposals are speculative work, not missing output. All modern candidates ultimately emit the same reference stream. The meaningful net gain is fewer expensive rounds for that stream, after paying for every draft and verifier operation.

**Which parts of the trees earn their cost**

![Prefix survival, EAGLE-1 depth allocation, and observed accepted length versus the deepest selected node](figures/03_depth_usage.png)

For EAGLE-3, nonfinal prefix survival at draft depths 1–6 is **93.7%, 83.1%, 69.7%, 56.8%, 46.4%, 33.6%** for 60 positions, and **89.6%, 78.9%, 59.2%, 45.4%, 33.5%, 25.2%** for 24 positions. Much of the compact tree's acceptance loss occurs at depths 3–5, while its reduction in verified alternatives more than compensates under the current cost assumptions.

The compact tree contains a depth-six node in 304/424 rounds, yet only 104 rounds accept six drafts. In nonfinal rounds, acceptance reaches the tree's global maximum depth **27.7%** of the time, versus **34.4%** for the 60-position tree. This is limited evidence for benefit from adding depth. Stopping below the global maximum does not establish a rejection: the accepted path could terminate at a shallower leaf while another branch extends deeper.

The official EAGLE-1 preset has 25 draft nodes plus its root. Its depth allocation and observed aggregate use are:

| Draft depth | Nodes offered | Rounds reaching depth | Accepted / offered nodes at depth |
| --- | --- | --- | --- |
| 1 | 4 | 89.3% | 22.3% |
| 2 | 8 | 72.0% | 9.0% |
| 3 | 8 | 52.1% | 6.5% |
| 4 | 3 | 27.8% | 9.3% |
| 5 | 2 | 19.6% | 9.8% |

Depths 2 and 3 consume **16/25 = 64%** of the draft-node budget and provide **47.6%** of accepted tokens. Depth 3 has the lowest aggregate node utilization, 6.5%. That makes the middle branching structure a sensible place to investigate, but these totals do not justify pruning a particular branch: a rarely selected parent may support valuable deeper continuations.

**Exact branch identities are unavailable.** The saved traces record accepted lengths, pool sizes and maximum selected depth, but not selected node IDs, parent/rank paths or rejected siblings. The heatmaps therefore show depth use, not fabricated branch-rank attribution. We cannot tell whether rank-2 at depth 1, a particular spine, or an individual alternative supplied each accepted token.

**The October deeper-tree, spine, and copied-branch experiments**

![Acceptance tails and compute costs for deeper EAGLE-3 trees, reserved spines and copied branches](figures/05_deeper_trees_and_copying.png)

All variants retain 24 neural verification positions. Copy variants can add positions up to a budget of 60. A reserved spine forces a longest beam path into the selected tree before filling the remaining positions by cumulative score.

| Variant | Rounds | Drafts / round | Rounds accepting >6 | Max drafts accepted | Projected tok/s | Vs control |
| --- | --- | --- | --- | --- | --- | --- |
| Control D5/K6 | 424 | 3.292 | 0 | 6 | 20.24 | +0.0% |
| Control + short copies | 422 | 3.313 | 5 | 8 | 19.94 | -1.5% |
| Control + long copies | 422 | 3.313 | 3 | 12 | 19.93 | -1.5% |
| D9/K4 | 415 | 3.386 | 67 | 10 | 18.29 | -9.6% |
| D9/K4 + reserved spine | 421 | 3.323 | 69 | 10 | 18.03 | -10.9% |
| D9/K4 + spine + copies | 416 | 3.375 | 70 | 10 | 17.93 | -11.4% |
| D13/K4 | 415 | 3.386 | 67 | 10 | 16.32 | -19.4% |
| D13/K4 + reserved spine | 434 | 3.194 | 57 | 11 | 15.60 | -22.9% |
| D13/K2 | 442 | 3.118 | 61 | 11 | 15.47 | -23.6% |
| D13/K2 + reserved spine | 459 | 2.965 | 57 | 11 | 14.89 | -26.4% |

**More depth does produce longer accepts, but mostly redistributes where agreement occurs.** D9/K4 has 67 rounds accepting more than six drafts; their beyond-six portions contribute 118 drafts. Its mean acceptance rises only 3.29→3.39, and it saves nine rounds across the full stream. Target time falls by 1.50 seconds, while draft expansion adds **11.30 seconds**. Throughput falls **9.6%**. The 118 tail tokens are not 118 net saved rounds, because the policies visit different prefixes and give up other successful accepts.

Going from D9/K4 to D13/K4 leaves the total at **415 rounds** and the same mean acceptance, although a few individual block lengths change. It adds **11.76 seconds** of draft expansion. Despite a possible depth of 14, the globally selected maximum averages only **6.89**: most extra depth is generated and then discarded by score selection. This is the clearest evidence of wasted expansion in the saved runs.

Forcing the D13/K4 spine preserves a 14-deep path every round, but **no round accepts all 14 drafts; the maximum observed is 11**. It actually needs 434 rounds, ten more than the control. Mean acceptance falls to 3.19 and projected speed falls 22.9%. At D9, forcing the spine likewise changes 415→421 rounds. These controlled comparisons suggest that reserving long paths displaces more useful alternatives within the 24-node budget. The absent node identities prevent naming exactly which alternatives were displaced.

Long-copy branches add **2,119 verified rows** and eight accepted tokens at the prefixes where the copies are tested. Overall they reduce 424→422 rounds: subsequent boundaries and draft histories change, so local extra matches do not translate one-for-one into net savings. Target work increases 1.41 seconds and speed falls 1.5%. Only three rounds exceed six accepted drafts, although one reaches 12. Short copies have almost identical economics. These variants already lose while their extra CPU lookup/spine-selection overhead is omitted from the original model.

The common target stream has repeated 4-grams at **4.26%** of its eligible positions. This is a rough repetition diagnostic, not a direct measure of lookup coverage: copies may match the prompt, and not every repeated phrase is proposed at a visited prefix. It does show why assuming widespread long-repeat benefits would be unwarranted here.

![Static tree topology screen and the survival tradeoff of longer reserved paths](figures/08_topology_and_depth_tradeoff.png)

The original tuning screen agrees with the later tests: moderate 24–28-position trees occupy the strongest region, while narrow deep chains lose too much time to serial drafting. Six recent-acceptance switching policies were also screened. The best, `recent3_N16_N24`, projects **20.13 tok/s** versus **20.28** for fixed 24/5/6 on that same shorter tuning workload, with 3.21 versus 3.30 drafts accepted per round. The switching results range down to 18.52 tok/s; they do not establish a better default. These tuning rates use 602 tokens and should not be mixed with the 1,820-token final table.

**Early stopping: exact savings, usually too small at the selected depth**

![Skipped frontier calls and throughput sensitivity to the early-stop controller cost](figures/06_exact_early_stopping.png)

The probability bound skips expansion when descendants cannot enter the selected top tree. All 11 paired variants retain the same accepted blocks; the saved validation also records **98 exact comparisons of tokens, paths, masks and positions**. Across 1,536 replay steps, 233 frontier calls are skipped. This is a tree-construction equivalence check, separate from the target-verifier correctness problem below.

At selected 24/5/6, just **8 of 700** configured expansion calls are skipped, saving 57.3 ms of draft work. The 560 bound checks add enough controller allowance to outweigh that: **20.28→20.23 tok/s (−0.27%)** at 10 µs per controller item. The estimated break-even allowance is about **4.18 µs/item**; even zero controller cost yields only a 0.20% gain. D7/K4 gains 1.22% at 10 µs, but remains below the fixed-tree leader. Early stopping is useful for avoiding some waste in deeper searches, not evidence that deeper trees now win.

**Higher draft precision does not repair the economics**

![Matched quantized-versus-BF16 drafter acceptance and projected throughput](figures/07_drafter_precision.png)

The controlled precision check holds the quantized target features and all 602 output token IDs fixed, changing only draft precision and its cost.

| Configuration | Accepted drafts: quantized → BF16 | Projected tok/s: quantized → BF16 | Throughput change |
| --- | --- | --- | --- |
| N16_D3_K4 | 2.716 → 2.763 | 19.55 → 14.26 | -27.1% |
| N60_D5_K10 | 3.778 → 3.855 | 19.39 → 13.61 | -29.8% |
| N24_D5_K6 | 3.300 → 3.270 | 20.28 → 13.26 | -34.6% |

BF16 drafting slightly improves agreement in two configurations and slightly worsens it in the selected one. In each case its added cost dominates. A separate BF16 target-and-draft screen exists, but changes the target stream as well; it cannot establish the causal value of draft precision. Likewise, historical projections that combine FP16 acceptance with quantized costs are not measurements of a quantized decoder's acceptance.

**Prompt variation and confidence in the small gain**

![Per-question throughput gains and acceptance by prompt category](figures/04_prompt_and_category_effects.png)

The selected tree's strongest agreement is coding (**4.45 accepted drafts/round**) and math (**4.06**); roleplay (**2.15**) and reasoning (**2.57**) are weaker. There is just one tuning and one held-out question in each category. The compact tree wins on nine of twelve individual prompts, but loses on held-out roleplay, reasoning and extraction. The extraction loss is about 22.8% on an answer only **nine tokens** long; it should not be weighted like a 256-token coding answer when estimating total-throughput gain.

Aggregate throughput is total tokens divided by total modeled time. The selected configuration gains **2.3% on the six held-out prompts**; the saved descriptive paired-question bootstrap interval is **−3.1% to +9.7%**. This is consistent with a modest improvement but does not establish general superiority. The 28-position variant's 20.32 tok/s combined rate is just 0.4% above the selected one and has a slightly lower held-out rate. It does not overturn the frozen tuning choice.

**Correctness boundary: acceptance replay is not actual tree verification**

The oracle determines how far a proposed path matches precomputed sequential target tokens and supplies the target feature stream. The EAGLE draft expansions are real recorded neural executions, but an oracle `greedy_equal=True` is guaranteed by the reference stream. It does not test whether evaluating a quantized target over a speculative tree produces the same outputs as sequential decoding.

All six saved actual quantized tree checks diverged from their corresponding sequential target:

| Tree policy | Question | Matching prefix length (tokens) | Generated tokens |
| --- | --- | --- | --- |
| N28_D5_K6 | 82 | 18 | 121 |
| N28_D5_K6 | 112 | 6 | 110 |
| N60_D5_K10 | 82 | 18 | 121 |
| N60_D5_K10 | 112 | 6 | 107 |
| N24_D5_K6 | 82 | 2 | 128 |
| N24_D5_K6 | 112 | 6 | 95 |

A separate diagnostic changes a committed attention output from **0.96875 to 0.0** by adding a fully masked speculative value of 1000. The value changes INT6 scales shared across token positions before attention masking. This proves that masking alone does not isolate committed values under that quantization scheme. It does not prove that this mechanism accounts for every observed divergence; that attribution was not isolated. The current prototype stores BF16 KV, but uses quantized attention intermediates; it does **not** implement native KIVI cache semantics.

The historical official FP16 runs also have imperfect exact-answer checks: EAGLE-1 matches 33/40 turns against its own baseline; EAGLE-3 matches 27/40. Those string comparisons do not establish bitwise losslessness. The older local EAGLE-1 implementation is excluded from this acceptance report because it matched the official implementation on only 4/40 turns in its separate 1,024-token comparison.

**What the evidence supports doing next**

Keep 24/5/6 as the compact EAGLE-3 tuning candidate, with 28/5/6 as a close alternative. The saved data favor better useful agreement within that budget over longer reserved paths or more costly draft precision. Fix speculative/committed quantization-scale isolation and verify actual accepted-path commit semantics before making lossless speed claims; then recollect acceptance on the corrected target execution.

To identify the best branches directly, a future trace needs the selected node IDs, parent IDs, logical depth, sibling rank and cumulative score; the accepted node path; the target next token and first mismatch; the stop reason (leaf, mismatch, EOS or length limit); and per-stage timing. For copied paths it should also retain the source span and local base-tree acceptance. Those fields would distinguish useful alternatives from unused branches and avoid mistaking early leaves for target rejections. This analysis does not modify the decoder or launch that follow-up experiment.

**Cost assumptions and reproducibility**

Modern projections preserve the saved assumptions: 32 GB/s DRAM, 1.75 MiB scratchpad, 64×64 array, vector width 64, 1 GHz, fixed cost-model context 1,024 and 2,048 cache slots. Target linears use NF4 weights/activations with INT6 attention/head inputs; draft weights are NF4 with INT6 activations/attention. Norm outputs and cache storage are BF16. Costs include every selected target position, all actually executed frontier expansions, accepted-feature carry, modeled transfers and a 10 µs controller allowance per item. Initial prefill is excluded. Compiler probes extrapolate target-layer schedules and are not full hardware timing. The October long-copy audit uses the saved extra width-16 carry anchor.

These targets, cache semantics, prompts and cost assumptions differ from the earlier standard-SD report. A single cross-method speed ranking would be misleading. The recurring economic pattern can be compared—acceptance must pay for draft and verification work—but a fair SD-versus-EAGLE speed comparison needs the same target, quantization, cache, token references and cost model.

This audit reproduced **48 recorded totals/accounting checks**, independently rebuilt the per-round cost sums, checked identical target streams, and verified all ten October raw hashes. The figures are available as PNG and SVG; the HTML embeds all eight PNGs for offline reading.

- [Accepted-length counts and frequencies](data/accepted_length_frequency.csv), [all round records](data/all_rounds.csv), [prefix survival](data/prefix_survival.csv), [depth-use matrix](data/depth_usage.csv).
- [Per-question results](data/per_question.csv), [category results](data/category_results.csv), [all modern summaries](data/summary.csv), [historical summaries](data/official_historical_summary.csv).
- [Early-stop sensitivity](data/early_stopping.csv), [precision comparison](data/drafter_precision.csv), [topology screen](data/topology_screen.csv), [repetition diagnostic](data/target_repetition.csv), [actual tree fidelity checks](data/fidelity_checks.csv).
- [Analysis source](analyze.py), [report generator](make_report.py), [source hashes and checks](data/manifest.json), [complete numeric summary](data/summary.json), [retrieved October raw traces](raw_spare_rows/spare_rows_20261004/).
- Original repository context: [EAGLE-1 findings](../../docs/eagle1_sphinx_results.md), [EAGLE-3 search findings](../../docs/eagle3_search_results_2026-09-07.md), [October summary](../../research2/specmquant_20260929/experiments/spare_rows/neural.json), [oracle runner](../../tools/eagle3_search.py), [cost accounting](../../tools/summarize_eagle3_search.py), [copy/spine logic](../../tools/spare_rows_search.py).

Rebuild offline from this directory with a Python environment containing NumPy, Matplotlib and Markdown and access to the original repository:

```sh
python analyze.py --repo /Users/rli7/Desktop/specDecoding
python make_report.py
```

The copied October files are bundled here. Other raw traces and compiler cost anchors remain in their original repository paths recorded in the manifest. No model downloads, GPU inference, live trading changes or decoder changes are required to rebuild the analysis.
