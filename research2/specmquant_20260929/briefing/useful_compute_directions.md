**Using Sphinx's spare rows for useful future work — October 4, 2026**

Recommendation: first establish a trained parallel drafter with conditional
path selection; then reuse rejected verifier features. The higher-risk hardware
research direction is to compute future features inside the target's existing
weight stream and defer endpoint/correction-token conditioning to a small head.
The objective is 2× the existing batch-one EAGLE decoder, not 2× autoregression.

This is a research synthesis and proposed experiment plan. No new GPU runs or
implementations of the cited methods were performed for this note. Our completed
experiments are in the [spare-row results](../experiments/spare_rows/README.md).
Published results below use different models/backends and are evidence for
mechanisms, not predictions of Sphinx performance.

**The numerical hurdle.** The matched September 7 control commits 4.292 tokens
per 212.128 ms round: 20.235 tokens/s, or 49.419 ms/token. These are Voyager
estimates at 32 GB/s, vector64, 1.75 MiB scratchpad. Do not combine these costs
with the September 29 64 GB/s, vector128, 2 MiB campaign.

For a new algorithm with mean useful tokens `tau` and complete round cost `R`:

```
speedup over current EAGLE = (tau / 4.29245) * (212.12778 ms / R)
2× requires R / tau <= 24.70939 ms/token
```

| Complete new round | Mean useful tokens needed for 2× |
|---|---:|
| 170 ms | 6.880 |
| 190 ms | 7.689 |
| 200 ms | 8.094 |
| 220 ms | 8.903 |
| 240 ms | 9.713 |
| 250 ms | 10.118 |

Examples of qualifying operating points are 8 tokens/190 ms (2.081×),
9/220 ms (2.022×), and 10/240 ms (2.059×). These are requirements, not forecasts.
Seven tokens/200 ms gives only 1.730×. Our observed depth-nine acceptance,
even with drafting made free, reaches only about 1.29× the control.

**What the spare capacity actually permits.** The MU can process additional
activation rows against the same weight tile while its 66-cycle tile intake
dominates arithmetic. It cannot run an unrelated model for free, or resolve
the next autoregressive decision before the current token finishes all layers.
Attention, extra heads, adapters, control, and scratchpad spills still cost time.
The 24-row optimum belongs to our current proposal distribution; a stronger
long-block proposer could move that optimum toward 60–64 rows.

Expected useful length is governed by prefix survival:

```
E[useful tokens] = 1 + sum_k P(the first k proposals survive verification)
```

For a tree, replace this event by coverage of the correct path to depth k.
No independence assumption is needed. Extra isolated correct tokens past the
first error contribute nothing. Our tiny forecasting pilot had survival
69.4%, 21.2%, 1.18%, and 0% through its first four predicted positions. Its
main deficit was coherent continuation, already present with the correct
endpoint supplied. Six training prompts and 120 updates do not establish the
ceiling of a trained architecture.

**1. Generate expensive features in parallel; make cheap decisions conditionally.**
[DSpark](https://arxiv.org/html/2607.05147v1) combines a parallel block backbone
with a low-rank correction conditioned on the previously chosen token.
[PCTree](https://arxiv.org/html/2608.02123v1) applies conditional scoring to
multiple parents, producing a budgeted tree from one backbone invocation.
Its greedy Qwen3-8B, 16-level, 32-node results report mean useful lengths of
11.50 on GSM8K, 9.65 on HumanEval, and 5.63 on MT-Bench. The long-horizon
checkpoints were trained for that horizon. This is encouraging for code/math;
it provides weaker support for doubling general-chat throughput.

Our proposed use of 60 rows is several long, internally consistent alternatives.
For example, one root plus four 15-token paths occupies at most 61 unique rows;
shared prefixes reduce this count. Branch near uncertain early choices and
condition each continuation on its own parent. This is an illustrative budget,
not a claim that four equal-length paths are optimal. Sweep horizon and branch
placement under the same ancestor-closed node budget.

Deeper EAGLE paid another full neural draft pass at each depth. Here the expensive
features for all positions are computed once, and only a small conditional head
walks the path. A separate parallel drafter still has its own weight traffic.
Its potential advantage comes from buying better block features for that cost,
not from occupying free target rows.

The immediate matched-model starting point is the released
[Llama-3.1-8B DFlash checkpoint](https://huggingface.co/z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat/blob/main/config.json):
five drafter layers, native block size ten. Longer blocks need adaptation.
Plain DFlash is a baseline, not the proposed breakthrough: its Llama results
report useful lengths 4.32/4.91/3.73 on GSM8K/HumanEval/Alpaca versus
4.55/4.65/4.07 for 60-node EAGLE. GPU throughput advantages therefore do not
imply the acceptance we need on Sphinx. See the
[DFlash Llama evaluation](https://arxiv.org/html/2602.06036v2).

**2. Keep conditional selection in scratchpad.**
[DFlash 2](https://inco.ai/blog/dflash2/) keeps 16 candidates per position and
scores adjacent candidate pairs in parallel using context-gated embeddings.
Only a walk through the resulting scores is sequential. This is an existing
method; the proposed adaptation is to use its resident transition tables for
Sphinx tree construction. [DominoTree](https://arxiv.org/html/2607.08642v1)
offers a related alternative: a recurrent path state with correction restricted
to candidate shortlists.

For a proposed 16-position, 16-candidate, rank-256 BF16 implementation:

| Working data | Size |
|---|---:|
| All adjacent transition scores, using 16 full tables as an upper count | 8 KiB |
| Two sets of candidate embeddings | 256 KiB |
| Sixteen 4,096-wide block features | 128 KiB |

The transition dot products total about one million MACs. These are arithmetic
and storage estimates, not compiled latency. Candidate gathering, score
normalization, beam/frontier selection, and coexistence with attention buffers
must be priced. The full embedding tables need not be resident, but gathering
their selected entries can introduce noncontiguous traffic.

For comparison, a vocabulary-wide rank-256 BF16 output matrix for Llama is
65.67 MB. Sixteen uncached reads alone would cost 32.83 ms at 32 GB/s. This
illustrates why a small parameter count is insufficient evidence of cheap
batch-one execution. DSpark's quoted 0.2–1.3% serial-head overhead was measured
at batch 128, not on this accelerator.

First measure an oracle shortlist ceiling: from a real inference prefix,
determine how far the target continuation remains inside the proposed candidate
sets. Future reference tokens may be used only to score this diagnostic, never
to construct deployment proposals. A high ceiling with poor actual acceptance
points to selection/conditioning; a low ceiling points to the backbone or data.

**3. Make rejected rows improve the following round.**
[Carryover Drafting](https://arxiv.org/html/2609.14717v1) trains a drafter to use
rejected target hidden states as temporary, explicitly marked context. It
reports average useful-length gains of 6.5–14.7% and throughput gains of
7.9–14.4% over corresponding baselines. The paper explicitly leaves extension
to multiple rejected tree branches open.

Our proposed extension gives rows two possible sources of value: acceptance
now and improved proposals next round. Start with the existing verification
tree, retain a bounded set of rejected branch features, and condition the next
parallel block on them together with the actual correction token. Only after
that works should we allocate some of the extra 40 rows to complementary
branches selected for their measured future benefit.

Train and evaluate two-round transitions with the same tree policy used at
deployment. An ablation should compare the same current tree with feature reuse
enabled/disabled; a second compares probability-selected versus diversity-selected
extra branches. Improvement must survive the cost of the additional context.
Do not assume statistically diverse branches are informative until this test.

Raw storage is consequential: 40 rows × 3 layers × 4,096 features × BF16 is
0.9375 MiB, before any drafter KV projections. A learned 256-dimensional summary
per row would occupy 20 KiB, but projection cost and information loss require
measurement. Rejected features are proposal context only; their target KV cannot
be committed to the verified sequence. This is distinct from our unsuccessful
prompt-copy search, which had no dense verifier information.

**4. Bigger research bet: compress endpoint-dependent forecasting into 32 rows.**
[DPara](https://arxiv.org/html/2609.27396v1) precomputes future block features
for every possible acceptance boundary, then applies a cheap conditional head
after the actual boundary and bonus token are known. Its layout has d+1 spine
positions and d masks per boundary: (d+1)^2 positions. For d=15 that is 256
positions in a separate drafter. Its multi-GPU overlap cannot be assumed for a
single Sphinx MU.

Our proposed approximation replaces this full boundary-by-future grid with a
shared bank of future features, produced by target weights plus forecast-only
adapters. An initial 64-row layout is:

| Role | Rows |
|---|---:|
| Primary verification candidates | 24 |
| Additional verification alternatives | 8 |
| Two feature views for each of 16 future offsets | 32 |

The 32 verification candidates must be reorganized into deeper paths when
using the new proposer; retaining the old seven-token horizon cannot yield
nine useful tokens per round. Verification rows retain their correct tree
attention. Forecast rows can read speculative states as untrusted proposal
information, but verification rows cannot read forecast rows.

At the end of verification, a small head receives the selected endpoint state,
its depth/position, and the actual bonus token. It uses those inputs to choose
and condition a coherent continuation from the precomputed feature bank:

```
target weight stream -> verification states + future feature bank
verification result -> actual endpoint e, correction/bonus token b
small conditional selector(e, b, bank, selected predecessors) -> next draft
next target pass -> authoritative verification of that draft
```

The proposal mechanism is an engineering hypothesis, not a demonstrated result
or a claim of publication novelty. In particular, endpoint information must
actually change the continuation; a position shift of the same guessed suffix
is inadequate.

Avoid hiding a second large LM-head pass after endpoint selection. One candidate
implementation produces shortlists from both feature views before the endpoint
is known, merges them per future offset, and lets the late head operate only
on that union. The unresolved question is whether those lists contain the right
continuation across different endpoints and correction tokens. A full endpoint
grid can serve as an offline teacher/upper bound while training the compressed
bank, not as a deployable 64-row configuration.

Measure this ceiling at *actual* verification endpoints before committing to
training. Our earlier three-endpoint layout covered only 58.8% of held-out
nonfinal acceptance lengths, even before branch and bonus uncertainty. The new
head must handle all endpoints; uncertain cases need a priced fallback. Include
pipeline fill/drain and recovery. Approximate forecast states never become
accepted target KV without verification.

This is the most direct way to spend the spare target rows on the next block
while eliminating a separate large draft-weight stream. It is also the least
proven direction: compressibility, candidate coverage, adapter quality, numerical
isolation, and mixed-mask cost can each defeat it.

**5. Two complementary alternatives worth bounded tests.**
[xPress](https://arxiv.org/html/2608.02438v1) refines a warm parallel draft using
a trained, low-rank causal module. Its Jacobi iterations update that small module,
not the full target. The paper reports roughly six iterations to match a
15-step sequential refiner. Our cold-start full-target Jacobi experiment does
not test this mechanism. Compare it with the conditional selector if first-order
token transitions fail on longer dependencies; count repeated vocabulary
traffic or restrict refinement to cached candidates.

[ECHO](https://arxiv.org/html/2609.17241v1) uses early target layers for inner
proposal/verification cycles and reuses their states when later layers perform
authoritative verification. A Sphinx experiment could process 60–64 candidates
in early layers and accumulate a longer selected sequence for upper layers.
Its cost benefit must come from fewer upper-layer weight streams: merely
reducing upper-layer rows from 60 to 24 barely helps our intake-bound projections.
Repeated early-layer passes are not free. Keep this below the parallel-drafter
experiment in priority until a layer-by-layer cost model shows a viable budget.

**Training must target the first failure and deployment inputs.**
[D-PACE](https://arxiv.org/html/2605.18810v1) derives adaptive position weights
from a useful-prefix surrogate; [Draft-OPD](https://arxiv.org/abs/2605.29343)
uses target-assisted rollouts and trains at exposed draft-error positions.
These motivate training on the prefixes and mistakes our own decoder visits,
including rejected branches and real correction tokens. Use held-out prefix
survival as the deciding metric. A confidence-product loss is a surrogate,
not an exact formula for deterministic greedy acceptance.

Use the intended quantized target as the final teacher. Our existing quantized
tree verifier has a token-axis scale-isolation defect; fix the numerical
contract and rebaseline both control and candidates before claiming exact-output
speedup. The successful BF16 dependency-isolation check alone did not establish
equality to sequential execution. Architecture screening can continue with a
declared reference oracle while that work proceeds.

**A bounded search, ordered by information gained per experiment.**

| Stage | Small initial comparison | Decision it resolves |
|---|---|---|
| Trained baseline | Native Llama DFlash versus saved EAGLE on identical prompts/references | Is a competent parallel backbone competitive here? |
| Candidate coverage | Top-8/16/32 lists at the checkpoint's native horizon | Can selection improvements reach the required prefix length? |
| Conditional generation | Independent choices, learned pair selector, recurrent selector; then 24/40/60-node trees for the best head | Is the deficit coherence or missing candidate content? |
| Longer horizon | Adapt the promising backbone/head to 12 and 16 positions; compile only finalists | Can useful length cross the 8–10-token requirement? |
| Rejected-state reuse | 0/8/24/40 retained states, first with one fixed compression width | Do extra verifier rows buy next-round acceptance? |
| Shared future features | Full-grid teacher ceiling versus 16/32/40 basis rows at actual endpoints | Is removal of the separate drafter stream feasible? |

Do this sequentially, not as a Cartesian product of every option. Preserve the
original twelve prompts as a matched regression set; use a separate, substantially
larger held-out sample spanning code, math, and chat, and report them separately.
Longer outputs are necessary to assess steady-state reuse rather than only
pipeline startup. The public Llama checkpoint is a BF16 baseline; quantized
adaptation and long-horizon training are separate changes, not free settings.

Every finalist needs complete round pricing: backbone, target, vocabulary
projection, candidate gathers, controller, rejected-feature compression/context,
fallbacks, and cache movement. Compile 64 rows explicitly before treating the
60-row anchor as its cost. Report total tokens divided by total time, with
prompt-level uncertainty, rather than averaging per-prompt speedups.

Priority order: **resident conditional trees → rejected-state reuse → shared
future-feature compression**. The first tests the strongest near-term mechanism;
the second makes existing rejected work productive; the third offers the largest
architectural swing. No reviewed result establishes 2× over our current Llama/NF4
control, and gains from these components must be measured together rather than
multiplied from separate papers.
