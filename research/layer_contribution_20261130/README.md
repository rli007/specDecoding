# Which target computations change a speculative decoding decision?

The target's final choice became readable four layers later on draft failures than on accepted edges. Some attention updates late in the model had a small local effect. Even so, the expensive decisions were difficult to identify early enough to save a weight pass on the 64×64 Sphinx array. Two or four target layers also supplied too little signal to improve the tested branch scorer. The best target-assisted policy chosen on validation projected to **22.03 tokens/s**, compared with **23.55** for ordinary 24-row DFlash + DDTree. The requested +20% threshold was **28.26 tokens/s**.

## Where the final decision comes from

We reproduced all 633 sequential greedy decisions of the mixed-quantized Llama-3.1-8B-Instruct target on five MT-Bench first turns (89, 97, 107, 119 and 127). For each depth we normalized the residual stream and read it through the target's own output head. A decision “settled” at the first depth from which every subsequent layer picked the final token. For each case the winner of the final batched readout matched sequential generation. The output head was trained at full depth, so an early disagreement leaves open what a learned readout could extract. [Per-token trajectories](causal.json) · [Tuned Lens](https://arxiv.org/abs/2303.08112)

| Edge in the ordinary 24-row tree | Token decisions | Median settled depth (of 32) | Layer 24 agrees with final¹ | Layer 31 agrees with final | Median final logit margin |
|---|---:|---:|---:|---:|---:|
| Draft on accepted path | 495 | 27 | 41.6% | 86.1% | 5.13 |
| Verifier's correction at a missing edge | 133 | 31 | 28.6% | 66.9% | 2.25 |

¹ Agreement at that depth, including winners that briefly reverse later. The five initial prefill decisions are excluded from the two rows. A correct intermediate readout can still depend on computations earlier in the network.

![Readout agreement by draft outcome and sensitivity of each target layer](contributions.png)

We then held all previous tokens and their full KV states fixed. At 113 sampled positions (60 accepted edges, 53 corrections) we halved one of 64 attention or FFN outputs at the current token and ran every downstream layer. We also halved all eight updates in each four-layer band jointly. Each intervention shared its input and batch shape with an intact control. All 72 interventions at each position are paired observations. The control matched sequential greedy on 106/113 positions. The summary includes a sensitivity analysis restricted to those 106. Layer numbers here are one-based. Raw arm names such as `ffn_31` are zero-based. [Perturbation code](causal.py) · [Aggregates](summary.json)

- Halving layer 32's FFN changed the final distribution the most on average, with KL of 0.090 nats. Its KL on corrections was 0.138, versus 0.048 on accepted edges. Layer 28 attention had the smallest mean KL, 0.013, yet halving it still flipped six of 113 winners.
- The eight strongest of 64 components accounted for 19.7% of summed single-intervention mean KL. This measures sensitivity to a specific perturbation. The effects interact and their sum has no interpretation as a fraction of the model's intelligence.
- Halving attention and FFN together in layers 25–28 flipped seven of 53 corrections and one of 60 accepted edges. In two of those seven correction cases, every individual half-strength intervention preserved the winner. Local rankings alone would miss that joint effect. The position-balanced sample gives corrections more weight than their frequency in ordinary generation.

## Can a couple of target layers help the drafter?

The first 24 rows form an ordinary draft tree including the root. Each row attends only to its ancestors and the committed prefix. A rank-128 head reads the candidate parent's embedding or target residual at depth 2, 4, 8, 16 or 24. The head learns to predict full-depth target scores over the 32 DFlash candidates for the next position. We fit on 9,143 actual tree rows from 32 separate prompts, including rejected siblings. Eight validation prompts selected the blend with DFlash and the final width. The five test prompts had already appeared in the earlier target-removal study and were excluded from this fit and selection. [Implementation and loss](branch.py) · [Raw counts and split](branch.json)

We retained the original 24 nodes, ranked additional descendants using the conditioned scores wherever we had scored a parent, and used the ordinary draft beyond those parents. For efficiency, one full GPU forward supplied all intermediate residuals and the diagnostic teacher at each visited offset. The shallow policies used only their specified depth and DFlash scores. Each policy advanced on its own schedule against the archived sequential reference. Rates below exclude scoring, row movement and tree construction.

| Method | Final rows | Rounds / 633 tokens | Committed tokens/round | Projected Sphinx tok/s |
|---|---:|---:|---:|---:|
| Ordinary DFlash + DDTree | 24 | 138 | 4.59 | **23.55** |
| Ordinary DFlash + DDTree | 64 | 132 | 4.80 | 20.90 |
| Embedding-conditioned head, no target blocks | 64 | 135 | 4.69 | 20.44 |
| First 2 target blocks | 64 | 135 | 4.69 | 19.72 |
| First 4 target blocks | 64 | 135 | 4.69 | 19.05 |
| First 8 target blocks | 64 | 134 | 4.72 | 17.97 |
| First 2 target blocks, validation-selected assisted policy | 32 | 137 | 4.62 | **22.03** |
| Actual full-depth teacher scores the first 24 parents | 32 | 110 | 5.75 | 17.08 |
| Actual full-depth teacher scores the first 24 parents | 64 | 103 | 6.15 | 16.93 |

At the same 628 on-path parent decisions, the four-layer learned head alone picked the correct next token 213 times. The embedding-only head got 195, ordinary DFlash got 410, and full-depth packed teacher logits got 583. The correct token appeared on the shortlist 610 times. This control distinguishes a weak learned readout from a shortage of candidate tokens. A more capable learned readout remains an open question. LayerSkip also changes model training to make earlier exits predictive. [LayerSkip](https://arxiv.org/abs/2404.16710)

**A concrete target for the next draft head.** Giving the 32-row policy the teacher's chosen scores *before* verification for free would yield 28.60 tokens/s on test (+21.5%) and +23.0% on validation. At the observed test yield, the allowance for all added work is 2.45 ms/round. At 64 rows the same diagnostic gives 26.79 tokens/s (+13.8%) even with free scores. These are attainable yields with privileged scores, and give a design target for this fixed tree construction. A faster implementation still needs to learn those scores from features available before verification. We would feed a small residual scorer the existing DFlash slot hidden state and candidate parent, distill it on the edges where the ordinary tree first loses the target path, and price it on Sphinx before live generation. At 32 rows and 2 ms extra cost the screen is at least 5.74 tokens/round, compared with 5.75 for the teacher. Allowing replacement of the initial 24 nodes would broaden that narrow margin. [Scenario by width and split](summary.json)

## Which target features already help DFlash?

The frozen drafter consumes states from target depths 2, 9, 16, 23 and 30 that the preceding verification already computed. We multiplied one entire feature block at a time by 0.5 or 1.5 before the drafter's input projection. Each intervention received a fresh DFlash proposal. We reused the archived control after checking all top-32 IDs and stored log probabilities at each question's first offset. At width 24 validation selected the ordinary features, which took 138 test rounds. At width 64, halving depth 9 tied the original's 132 test rounds. Halving depth 16 or changing depth 30 in either direction hurt the 24-row test yield. These interventions measure the draft's dependence on the scale of a feature, while answer verification still uses the full target. [Raw results](taps.json)

## Which computations could Sphinx actually avoid?

- **Row compaction.** Just 7.5% of rows in the ordinary 64-row replay lay on the ultimately committed path. Grant a scheduler advance knowledge of that entire path, free row packing and zero selector cost. Narrowing from the first layer then gives 26.67 tokens/s (+13.3% above the tuned 24-row baseline). Waiting for four full-width layers gives 25.79. A narrower multiply still streams each layer's weights. At width 24 the same immediate compaction gives 25.53 tokens/s. These are idealized prices for a fixed proposal tree and its measured yield.
- **Whole-round early exit.** Grant a second scheduler the exact final decisions, pristine prior KV at every layer, and free KV backfill. At each round choose the earliest *single depth* at which the ordinary output head gets every required on-path edge and the correction right. Include terminal truncation. At 24 rows this needs 30.18 of 32 layers on average and gives 24.66 tokens/s (+4.7%). This diagnostic uses sequential readouts and grants free branching decisions. A checkpoint trained for early exit would have a different curve.

## Cost, scope and reproduction

The A100 ran the models and intervention studies. All quoted token rates are single-request **Sphinx projections** for the calibrated Voyager compiler at commit `db08440`, NF4 weights, mixed activations, 64×64 array, 1 GHz, 2 MiB scratchpad, 32 GB/s and a 1,024-token compiled prefix. One 31.482 ms DFlash pass is included in every round. Early target layers execute a 24-row wave, then a separate wave on the newly dependent rows. For a final width N and k early layers the round cost is `ordinary_round(N) + k × [layer(24) + layer(N−24) − layer(N)]`. This grants perfect reuse of first-wave states. Two waves are necessary because the second set of tokens depends on the first. The width-48 and intermediate-width costs use linear interpolation between available compiles. A matched 24-row recompile at residual length 256 reproduced the earlier residual-128 baseline's 163.316 ms target cost. [Cost inputs](cost.json) · [Matched compile](cost24_r256.json) · [Compiler manifest](cost24_r256_manifest.json)

Branch and feature interventions were screened on sequential-reference replay. They keep the target weights intact. The replay cannot measure free-running answer quality or establish bitwise equivalence on packed quantized trees. The earlier live baseline yielded identical greedy strings on one of these five prompts. Every deployable treatment fell below the replay threshold for a new live run. Effects on GPU throughput and generalization to other workloads remain unmeasured. [Prior live controls](../sphinx_quality_20261130/README.md)

Run `python research/layer_contribution_20261130/analyze.py` from the repository root to reproduce the aggregates and figure using the saved results. The Modal entry point is `MODAL_PROFILE=ryan10035869 modal run --env main research/layer_contribution_20261130/modal_layers.py --phase PHASE`, where PHASE is `causal`, `branch` or `taps`. Estimated new compute was $0.74 including a failed startup, bringing the cumulative estimate to $2.27 of $5 before credits, storage and egress. [Compute ledger](spend.json) · [Modal pricing](https://modal.com/pricing)
