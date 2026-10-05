# Spare-row experiments — October 4, 2026

Implemented and ran 48 prefix-lookup configurations, ten EAGLE configurations,
a small shared-backbone forecasting pilot, and three persistent Jacobi controls.
**None produced a 2× improvement. The existing 24-node EAGLE remains the winner
on the matched quantized-reference comparison.**

This is a first exploration, not a rejection of trained parallel forecasting.
The code is deliberately small: two experimental modules and one test module,
with extensions to the existing EAGLE runner. No production decoder was replaced.

## Matched EAGLE results

The original 12 prompts, 1,820 output tokens, sequential quantized references,
and September 7 cost basis were reused: 32 GB/s, vector64, 1.75 MiB scratchpad.
Selection uses the original six tuning prompts; the other six remain held out.
The control reproduced **every saved round trace exactly**.

| Proposal | Mean committed tokens/round | Modeled tokens/s | Change from control |
|---|---:|---:|---:|
| Original 24-node, depth 5, width 6 | 4.292 | 20.235 | — |
| Original + up to 32-token copied spans, 60-row budget | 4.313 | 19.934 | −1.5% |
| Original + tuned short lookup branches, 60-row budget | 4.313 | 19.939 | −1.5% |
| 24-node, depth 9, width 4 | 4.386 | 18.291 | −9.6% |
| Same, reserving a deepest path before filling branches | 4.323 | 18.031 | −10.9% |
| 24-node, depth 13, width 4 | 4.386 | 16.316 | −19.4% |
| Same, reserving a deepest path | 4.194 | 15.602 | −22.9% |

All ten configurations and split results are in [neural.json](neural.json).
The control also wins separately on held-out throughput: 20.938 tokens/s,
versus 19.003 for the ordinary depth-nine tree. All speeds are **compiler
projections**, not GPU throughput. This is proposal-oracle replay; it does not
repair or validate the known quantized target-verification defect. Additional
CPU lookup and reserved-path selection overhead is omitted, favoring the new methods.

Depth nine really does cross the previous seven-token ceiling: 67 of 415
rounds exceed seven tokens. But its mean improves only 2.2%, while extra serial
draft passes increase round cost. Depth thirteen with ordinary probability
selection produces the same round counts as depth nine. Reserving the full
depth-fourteen path sacrifices more useful short branches.

The long-copy variant saves only two rounds, 424 → 422. Its occasional 13-token
acceptance required an additional carry cost anchor; [carry16/summary.json](carry16/summary.json)
records a new 8.274 ms compiler estimate with the original hardware settings.
Carry width thirteen is interpolated between widths twelve and sixteen.

Even granting **zero drafting cost** to the depth-nine result yields only
26.06 tokens/s, approximately 1.29× the original control. These acceptance
levels cannot reach 2× through draft-cost elimination alone.

## Other uses of the rows

**Prefix lookup alone:** the best of 48 settings averages 1.248 tokens/round
overall and 1.268 held out. It uses only the prompt, committed output, and the
known pending token; future reference tokens never select proposals or rows.
This workload provides little repeated material. This result does not rule
out retrieval on source-editing or document-copying workloads.
See [offline.json](offline.json).

**Shared-backbone forecasting:** a frozen BF16 Llama-3.1-8B-Instruct backbone,
12 learned mask rows, and rank-eight adapters on Q/V projections. Only forecast
rows receive adapter updates; each base projection still processes all rows
together. There are 3,457,024 trainable parameters. A 120-step pilot trains on
six prompts; fresh BF16 references have a 96-token limit. Its numbers are
separate from the quantized EAGLE comparison above.

The pilot reaches **1.918 committed tokens/round on the six held-out prompts**,
even with the correct forecast endpoint supplied. Prefix survival is 69.4%
for one predicted token, 21.2% for two, 1.18% for three, and zero for four.
Using 4, 8, or 12 proposals ties on tuning data; four wins the tie by size.
The pilot still computes all 12 mask rows; this choice only limits consumed proposals.
This is a functioning training/acceptance probe, not a complete pipelined
decoder. It omits endpoint misses, recovery, and mixed-mask hardware cost.
See [forecast.json](forecast.json) and [BF16 references](bf16_references.json).

The packed **24 verification + 36 forecast** layout passes a dependency check:
perturbing forecast values leaves verification logits bit-for-bit unchanged.
However, packed versus ordinary causal BF16 execution differs at one of the
24 tested prompt-position argmaxes, with maximum logit difference 1.03125.
Dependency isolation therefore does not establish numerical equivalence to
the sequential backend. The first pilot stopped at that conflated check;
the corrected diagnostic records both properties separately. No exactness
claim is made for a deployed shared-backbone verifier.

**Persistent Jacobi:** implemented target-refined guesses, exact-prefix KV
retention, and rejection rollback. With 8, 16, and 32 proposal positions,
the actual emitted sequences average only 1.031, 1.036, and 1.026 tokens/round.
Only 9/12, 8/12, and 6/12 outputs match sequential BF16 respectively. These
runs therefore fail the exact-output criterion as well as the efficiency
screen. This is a simple single-chain control with repeated-token initialization,
not the full Lookahead algorithm with an n-gram pool. See [jacobi.json](jacobi.json).

## What to pursue

Stop expanding these EAGLE trees and generic prompt-copy branches on this
benchmark. The additional useful tokens do not pay for the extra work.
The shared-backbone prototype exposes a more consequential gap: **coherent
multi-token prediction**, even before dealing with uncertain endpoints.
The next serious experiment should improve that prediction with substantially
more teacher data and a conditional sampler or a trained parallel drafter,
then measure endpoint recovery. Six prompts and 120 updates are too small to
judge the architecture's eventual capability.

The old acceptance lengths also constrain sparse endpoint allocation: three
lengths selected on tuning cover only 58.8% of held-out nonfinal rounds, before
distinguishing branches and correction tokens. Do not assume those forecast
rows are always usable. A 220 ms complete round still requires about 8.90
mean committed tokens to double the old decoder's throughput.

## Reproduce

Run from the repository root. GPU commands use the project's existing Modal
profile explicitly and leave the active profile unchanged. Use fresh stage
names for new pilots. Raw successful runs remain on `specdecoding-results`
under `/eagle3_search_20260907/{spare_rows_20261004,shared_backbone_20261004_checked,jacobi_20261004}`.

```sh
# CPU replay and configuration generation
python -m tools.spare_rows_search \
  --output research2/specmquant_20260929/experiments/spare_rows

# Actual EAGLE proposals against the cached sequential target oracle
MODAL_PROFILE=ryan10035869 MODAL_ENVIRONMENT=main modal run \
  scripts/run_eagle3_search_on_modal.py --stage spare_rows_rerun \
  --question-ids 81,91,101,111,121,131,82,92,102,112,122,132 \
  --max-tokens 256 --oracle --precision sphinx_mixed --reference-stage quant_final \
  --configs-file research2/specmquant_20260929/experiments/spare_rows/configs.json \
  --timeout-seconds 1200

# Frozen-backbone learning pilot, including separate held-out evaluation
MODAL_PROFILE=ryan10035869 MODAL_ENVIRONMENT=main modal run \
  scripts/run_eagle3_search_on_modal.py --stage shared_backbone_rerun \
  --reference-stage quant_final --probe-steps 120 --max-tokens 96 --timeout-seconds 600

# Training-free control, reusing that pilot's BF16 references
MODAL_PROFILE=ryan10035869 MODAL_ENVIRONMENT=main modal run \
  scripts/run_eagle3_search_on_modal.py --stage jacobi_rerun \
  --reference-stage shared_backbone_rerun --jacobi-only --timeout-seconds 600

python -m unittest tools.test_spare_rows_search tools.test_eagle3_search
```

For local pricing of downloaded EAGLE traces, use `tools.spare_rows_search`
with `--neural-stage DIRECTORY --carry-anchor
research2/specmquant_20260929/experiments/spare_rows/carry16/summary.json --output DIRECTORY`.
For a compact Jacobi summary use `--jacobi-trace FILE --output DIRECTORY`.
Create the destination directory before downloading a Modal directory.

Validation: eleven tests cover prefix-only proposal construction, row budgets,
ancestor closure, forecast masking/gradient isolation, and greedy Jacobi output
with KV rollback on a small FP32 model. All GPU apps have stopped. Temporary
downloads and redundant compiler visualization files were removed; useful
metrics, the extra cost anchor, references, and reusable code are retained.
