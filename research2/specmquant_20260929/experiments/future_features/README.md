**DPara-style and shared-target future-feature experiments — October 5, 2026**

This experiment implements the mechanisms proposed in the
[research note](../../briefing/useful_compute_directions.md): forecasting before
verification, selecting the actual acceptance endpoint afterward, conditioning
on the actual correction token, and generating future features with the target's
own weight stream. It is an exploratory Llama adaptation, not a reproduction of
the published DPara checkpoint or a deployed Sphinx decoder.

**Result: the mechanisms run, but neither adaptation establishes the requested
2× gain.** The main deficit is proposal quality after the unknown correction
token. Covering every acceptance endpoint and adding more forecast rows did
not solve that problem.

Five training campaigns used 7,000 optimizer updates and evaluated 26 trained
configurations, plus three ordinary DFlash horizons. Each row below reports
the configuration selected on tuning prompts, evaluated on the same 16 held-out
prompts. “Useful tokens” includes the known pending root.

| Campaign | Training performed in this campaign | Selected configuration | Held-out useful tokens/round |
|---|---|---|---:|
| Ordinary frozen DFlash control | None | 12 future tokens | **3.567** |
| Initial endpoint grid | 1,000 CE updates | h=7, top-32 conditional head | **2.200** |
| Normalized-head grid | Initial grid + 2,000 CE updates | h=12, head disabled | 2.120 |
| Distilled grid | Initial grid + 1,500 probability-matching updates | h=12, head disabled | 2.150 |
| Shared-target bank, Q/V adapters | 1,000 CE/feature-loss updates | 2 views × 12, 37 total rows | 1.272 |
| Shared-target bank, all projections | 1,500 probability-matching/feature-loss updates | 4 views × 12, 61 total rows | **1.326** |

The native checkpoint was trained with block size ten (nine future tokens);
h=12 is an exploratory extrapolation selected over h=7 and h=9 on tuning.
The native control reproduced exactly in all five campaigns. These are
exploratory iterations on one held-out split, not five independent studies.
The compact [results artifact](results.json) contains every tuning configuration,
per-prompt/category counts, prefix histograms, training curves, source hashes,
and paired-prompt bootstrap intervals. Per-round traces and checkpoints remain
on the results volume. All experiment applications have stopped.

**What the failures tell us.**

- **Endpoint coverage is fixed; bonus-conditioned prediction remains weak.**
  The grid explicitly covers every endpoint. Its best variant still predicts
  the first token after the bonus correctly at only 46.4% of visited nonfinal
  endpoints. Longer useful prefixes cannot survive an early error.
- **The head initially barely used the bonus.** Normalizing embedding and
  hidden-state inputs increased its perturbation response from 0.0039 to 2.16
  in maximum logit difference. Acceptance did not improve; both later grid
  campaigns selected the head-disabled configuration on tuning. Sensitivity to
  the bonus is necessary but does not imply useful conditional reasoning.
- **The shared-target bank is not yet an adequate block predictor.** Expanding
  trainable parameters from 12.37M to 29.94M, with changed loss and more training,
  moved held-out acceptance from 1.27 to 1.33. This is a combined intervention,
  not a clean adapter-capacity ablation. Its first future token is correct only
  25.4% of the time. Acceptance on an eight-prompt training subset is also poor:
  1.39 for Q/V and 1.46 for all projections. This points to inadequate learned
  forecasting/conditioning, beyond a simple held-out generalization problem.
- **Candidate coverage leaves some room for a better selector, but also limits
  it.** At visited held-out endpoints, one plus the contiguous future prefix
  present in the base top-32 lists averages 5.31 for the best grid, 6.03 for the
  distilled grid, and 4.03 for the broader bank. These are local diagnostics
  scored after proposals are fixed, not an oracle decoder rollout or a global
  acceptance bound. Improving selection alone cannot recover absent candidates.

At 2.20 versus 3.567 tokens/round, the best grid needs a **38.3% reduction in
complete round latency just to match ordinary DFlash**. The broader bank needs
62.8%. Achieving 2× that control would require 69.2% and 81.4% reductions,
respectively. These are algebraic requirements, not measured latency changes.
The separate hardware screen below addresses the original EAGLE objective.

**Where to invest next.** First establish a strong conditional block predictor
with the actual bonus available, before hiding it behind verification. Train or
obtain a suitable pretrained conditional head and compare known-bonus, hidden-
bonus, and late-bonus variants at the same horizon. This separates an inadequate
head from information that the precomputed features fail to preserve. The
current 509 training cases are a functional adaptation study, not sufficient
evidence against a substantially pretrained DPara model.

For future-feature work, the most informative next ablation is to use the bank
as **additional context for an ordinary bonus-conditioned DFlash drafter**.
Compare identical drafter calls with and without those features. This keeps a
competent proposer while testing whether spare target rows contain useful
information at all; it retains the drafter cost and is not itself a demonstrated
2× solution. Only a positive result would justify distilling that conditioned
predictor into the cheap late selector. If the bank remains insensitive to the
right continuation, prioritize endpoint-specific feature routing or forecast
training over more rows. If candidate coverage becomes strong, train a shortlist
transition/refinement head and price its storage and serial work. None of these
follow-ups is represented as a completed result here.

**Protocol.** The target is Llama-3.1-8B-Instruct, revision
`0e9e39f249a16976918f6564b8830bc894c89659`. The starting parallel drafter is
[DFlash UltraChat](https://huggingface.co/z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat),
revision `d3af30def9601abdd10810aba220d692f0e803f0`. Both models are frozen except
for the specified adapters and new proposal heads. Runs use BF16, Torch 2.6.0,
Transformers 4.57.3, and A100-80GB GPUs.

All 80 first-turn MT-Bench prompts are partitioned by question ID: 56 training,
8 tuning, and 16 held out. The maximum response length is 160 tokens; EOS ends
responses sooner. There are 710 fixed native-DFlash proposal cases, 509 from
training prompts. Held-out responses contain 2,101 tokens. Each checkpoint's
configuration is selected on tuning acceptance before its held-out evaluation.
The ordinary DFlash control is rerun identically in every campaign.

Proposals are evaluated against cached **sequential BF16 target references**.
Future reference tokens enter only verification, diagnostics, and training
labels. Forecast generation cannot inspect them. The grid receives target
features only for the committed prefix; the bank additionally processes the
current proposed spine, including potentially wrong tokens. All possible
acceptance endpoints are covered in the grid. These are proposal-replay
measurements, not live overlapped throughput or exact-output decoder results.

The known pending root counts once per round, followed by any accepted draft
tokens. The next correction token becomes the following round's pending root.
Final rounds are truncated at EOS/length limit. Comparisons with the older
12-prompt NF4 EAGLE study are therefore hardware feasibility screens, not matched
speedup measurements.

**Implemented mechanisms.**

- A causal, feature-less proposal spine with isolated bidirectional forecast
  groups for every endpoint. Each group's forecast positions skip the unknown
  correction token. The correction enters a rank-64 head only after verification.
- Parallel vocabulary projection before endpoint selection. The late stage
  consumes precomputed logits and runs a small conditional correction. Both a
  full vocabulary head and restriction to the base top-32 candidates are tested.
- A shared-target bank with two or four forecast views. Verification cannot
  attend to forecast rows. The bank can read untrusted proposed suffixes; a
  learned mixer receives the accepted endpoint state and actual correction token.
- Forecast-only rank-eight adapters, initially on Q/V and subsequently on all
  attention/feed-forward projections. Each large base projection still processes
  verification and forecast rows together.
- Cached target-prefix execution and explicit rollback: rejected speculative KV
  and all forecast KV are cropped after every round.
- Training on model-generated second-round spines for one in four updates after
  update 200. The distilled variants use position-weighted `0.1 CE + 0.9 L1`
  probability matching. The bank also receives a small hidden-feature loss from
  the adapted grid teacher. Probability supervision uses a teacher-forced BF16
  target pass; proposal evaluation retains the sequential reference oracle.

The paper starts with an already trained DSpark conditional head and adapts its
backbone. Here the Llama DFlash checkpoint has no such pretrained head: a new
head and low-rank backbone adapters are trained on a much smaller dataset.
This distinction limits conclusions about the published method.
[DPara's architecture and training](https://arxiv.org/html/2609.27396v1)

**Physical row accounting.** `h` denotes future draft tokens; the current spine
has `h+1` rows including its pending root. This pilot uses a chain, not the
original 24-node EAGLE tree.

| Layout | h=7 | h=12 |
|---|---:|---:|
| All-endpoint grid, separate drafter rows | 64 | 169 |
| Separate target verification rows for that grid | 8 | 13 |
| Shared target, two forecast views, total rows | 22 | 37 |
| Shared target, four forecast views, total rows | 36 | 61 |

The shared bank's 37/61-row cases contain 13 verification rows and 24/48
forecast rows. The separate drafter's grid rows do not occupy free target rows:
they stream different weights. GPU calls are serialized for this functional
experiment; no overlap speedup is assumed.

**Hardware screen.** New architecture-shape compiler anchors, using the old
32 GB/s, vector64 fallback, 1.75 MiB configuration, give:

| Total target rows | Target component | Mean tokens required for old 2× goal, even with other costs zero |
|---|---:|---:|
| 37 | 176.488 ms | 7.143 |
| 61 | 197.568 ms | 7.996 |

See [37-row anchor](target_N37.json) and [61-row anchor](target_N61.json).
They price an ordinary target graph at the same shapes. They do not include
adapter kernels, mixing, the conditional head, pipeline startup, or controller
work, and do not validate NF4 forecasting quality. The rank-64 head's output
matrix alone is 16,416,768 BF16 bytes; twelve uncached reads require about
6.16 ms at 32 GB/s. The future logits themselves can exceed scratchpad capacity
and need accounted-for storage/traffic.

**Correctness boundary.** Structural tests check endpoint isolation, exclusion
of rejected suffixes, forecast-only gradients, cached versus uncached execution,
rollback, restricted-vocabulary scoring, and late selection without another LM
projection. All 17 tests across the new and existing experiment modules pass.
GPU perturbation checks also establish that changing forecast values does not
change verification states at the same packed shape. This does not establish
equality to ordinary causal execution: the first bank's diagnostic agreed on
7/8 verification argmaxes, with maximum hidden-state difference 0.53125.
The existing INT6 token-axis scale-isolation defect is outside this BF16 pilot.

**Reusing the code.** The only new permanent Python files are
[the probe](../../../../tools/future_feature_probe.py) and
[its tests](../../../../tools/test_future_feature_probe.py). The existing Modal
runner gets a separate dependency image, preserving earlier EAGLE environments.
The current probe includes normalized head inputs; the initial unnormalized
variant is retained as source alongside its remote results.

```sh
python -m unittest tools.test_future_feature_probe tools.test_spare_rows_search tools.test_eagle3_search

# Prepare a fresh dataset, or reuse future_data_20261005 in subsequent commands.
MODAL_PROFILE=ryan10035869 MODAL_ENVIRONMENT=main modal run \
  scripts/run_eagle3_search_on_modal.py --stage future_prepare_rerun \
  --future-phase prepare --data-stage future_data_rerun \
  --max-tokens 160 --limit-prompts 80 --timeout-seconds 1800

# Repeat the probability-matching grid follow-up from its original starting adapter.
MODAL_PROFILE=ryan10035869 MODAL_ENVIRONMENT=main modal run \
  scripts/run_eagle3_search_on_modal.py --stage future_grid_distill_rerun \
  --future-phase grid --data-stage future_data_20261005 \
  --resume-stage future_grid_20261005 --probe-steps 1500 \
  --future-distill --max-tokens 160 --timeout-seconds 1800

# Repeat the broader shared-target adaptation.
MODAL_PROFILE=ryan10035869 MODAL_ENVIRONMENT=main modal run \
  scripts/run_eagle3_search_on_modal.py --stage future_bank_all_rerun \
  --future-phase bank --data-stage future_data_20261005 \
  --grid-stage future_grid_20261005 --probe-steps 1500 \
  --future-distill --bank-all-projections --max-tokens 160 --timeout-seconds 2400
```

Fresh result stage names are required. Checkpoints, per-round traces, run logs,
and run-specific source files remain on `specdecoding-results` under
`/eagle3_search_20260907/future_{grid,grid_normalized,grid_distilled,bank,bank_all}_20261005`.
The shared references/features are in `future_data_20261005`; large weights and
feature tensors are not copied into the repository. Source hashes and checkpoint
revisions identify each experiment, including variants preceding later fixes.
