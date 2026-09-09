EAGLE-3 optimization — September 7, 2026

**Result:** the tuning-selected configuration is **24 verification positions, depth 5, width 6**, with a nearly tied 28-position alternative. On the longer evaluation, it projects **20.24 tok/s**, versus **19.53 tok/s** for the existing 60/5/10 configuration (**+3.6%**). Held-out improvement is **+2.3%**. This is a modest candidate improvement, not a demonstrated lossless hardware speedup.

**Crucial finding:** full quantized tree verification failed exact sequential-greedy agreement in **6/6 runs**. A separate numerical counterexample proves that a fully masked speculative value can change a committed value when INT6 scales are shared across token positions. The output changed from **0.96875 to 0**. This establishes a cache-scale isolation problem independently of ordinary BF16 rounding differences; the contribution of each issue to individual rollout divergences has not been isolated. See [diagnostic](../voyager_out/eagle3_search_20260907/mask_isolation_diagnostic.json).

**Scope:** user-approved Llama-3.1-8B-Instruct with its trained EAGLE-3 adapter; 32 GB/s DRAM, 1.75 MiB scratchpad, 64×64 array, inherited vector width 64, 1 GHz, fixed cost-model context 1024 and 2048 cache slots. Target linears use NF4 weights/activations, with INT6 attention/head inputs; the drafter uses NF4 weights and INT6 activations/attention. Norm outputs are BF16. **The runtime and costs here use a BF16 KV cache, not native KIVI.** Do not directly rank these rates against the base-model standard-SD/KIVI results. The [official adapter](https://huggingface.co/yuhuili/EAGLE3-LLaMA3.1-Instruct-8B) is trained for this Instruct checkpoint.

**Longer evaluation, maximum 256 output tokens:**

| Configuration: positions / rounds / width | All 12 (tok/s) | Tuning (tok/s) | Held-out (tok/s) |
|---|---:|---:|---:|
| 60 / 5 / 10 | 19.53 | 18.98 | 20.46 |
| 24 / 5 / 6 | 20.24 | 19.81 | 20.94 |
| 28 / 5 / 6 | 20.32 | 19.98 | 20.90 |

All rows replay the same **1,820 target tokens**. The original 128-token tuning stage chose 24/5/6; the 28-position candidate leads the longer combined sample slightly, but does not replace the frozen selection. Six held-out questions are small: a descriptive paired-question bootstrap gives a 95% gain interval of **-3.1% to +9.7%**. The data do not establish a reliable general improvement.

![Search and held-out comparison](../voyager_out/eagle3_search_20260907/search_results.png)

**What was screened and learned:**

- **Verification size, expansion depth and width:** 19 initial quantized configurations, then 22 local/shallow neighbors and six recent-acceptance controllers. Sizes 24–28 form the strongest ordinary-tree region. Extremely shallow trees lose too much accepted depth; narrow deep chains pay too many sequential draft forwards.
- **Recent-acceptance switching:** the best switch was close to the fixed-tree leader. It did not justify a more complicated default on the tuning sample.
- **Drafter precision:** three BF16-drafter checks reused the same quantized target features. At 16/3/4, BF16 drafting accepted about 3.76 tokens/step versus 3.72 for the quantized drafter, but projected throughput fell from about 19.55 to 14.26 tok/s. Its small agreement gain did not pay for the extra weight traffic. A separate 19-configuration BF16 target/draft screen provides context, not the primary ranking.
- **Exact early stopping:** 11 candidates used a conservative frontier-probability bound. A descendant cannot exceed its parent’s cumulative probability, so expansion may stop below the selection cutoff. A strict gap at the cutoff avoids unstable top-k ties. This preserved all accepted blocks; **98 direct comparisons of tokens, paths, masks and positions were exact**. Across 1,536 replay steps it skipped 233 expansion rounds. It helped deeper trees, but the added control allowance outweighed the small saving at the selected depth 5. The saved default keeps it off.

**Efficient procedure:** six first-turn tuning questions (81, 91, 101, 111, 121, 131) span writing, roleplay, reasoning, math, coding and extraction. Six separate questions (82, 92, 102, 112, 122, 132) were reserved for the final 256-token evaluation. Sequential target tokens and the three target-layer feature streams were collected once and reused. Every candidate still ran the actual EAGLE neural draft expansions: its recurrent features depend on the accepted block, so the standard-SD rank-table shortcut does not apply directly. The recollected tuning references matched their earlier prefixes exactly. The [selection and cost hashes](../voyager_out/eagle3_search_20260907/frozen_selection.json) were frozen before held-out evaluation.

**Costs included:** target verification at every selected position; one accepted-feature carry; every actual draft frontier, including discarded candidates; target-feature export, KV gathering, embedding and logit scans; and a 10 µs controller allowance per candidate/verification item, plus N+1 items per bound check. Sensitivity at 0, 10, 50 and 100 µs is saved. Direct probes cover the leading target widths 20, 24 and 28, alongside widths 1, 8, 16, 32 and 60; draft carry widths 1, 2, 4, 8, 12 and frontier widths 1, 2, 4, 6, 8, 10 are compiled. Other widths are interpolated.

Carry uses a causal mask and FC(3H→H); frontier forwards use runtime sibling masks and independent logical positions. The draft head’s log-softmax also compiled: at frontier width 6 it adds about 0.025 ms, and the carry-head probe adds about 0.004 ms. These increments are included, with frontier normalization scaled by row count. Target costs extrapolate a decoder-layer schedule to 32 layers; draft costs compile the whole one-layer adapter. The architecture-matched probes use seeded random weights. Initial target/draft prefill and full request latency are excluded. Controller arithmetic, indexed DMA and complete silicon execution are not measured.

**What should happen before deployment:** isolate speculative/residual cache values from committed-cache scale groups, implement verified-path commit and any KIVI fold boundaries, then compare actual tree execution with the same sequential quantized target. The current floating-cache prototype has no native KIVI capacity pruning. A fresh acceptance measurement is required after that change. Compiler success for neural shapes does not establish these cache semantics. Until then, use the saved 24/5/6 configuration as a tuning candidate, not a validated lossless decoder.

**Validation and provenance:** five local search/accounting/bound tests passed. Twelve tensor comparisons matched the pinned Voyager fake quantizer exactly; each checked CUDA run passed six compiled-versus-eager comparisons. The early-stop patch derives from the [pinned official EAGLE-3 loop](https://github.com/SafeAILab/EAGLE/blob/cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b/eagle/model/cnets.py). Voyager is pinned to `67a0e907f02c8af29ec4061187e786fb89b97d23`. Two early precision attempts failed on PyTorch’s specialization-cache limit; no acceptance results from those attempts enter the ranking.

**Compute:** 11 recorded A100 invocations, approximately **$1.50** in timed GPU/CPU/memory resources, including the failed precision attempts. Startup, image build and storage are excluded. This is an estimate using [Modal’s resource rates](https://modal.com/pricing), not an invoice. All compiler probes and cost ranking ran locally. See [spend.json](../voyager_out/eagle3_search_20260907/spend.json).

**Artifacts:** [configuration](../voyager_out/eagle3_search_20260907/selected_config.json), [comparison](../voyager_out/eagle3_search_20260907/comparison.json), [validation](../voyager_out/eagle3_search_20260907/validation.json), [runner](../tools/eagle3_search.py), [exact stopping rule](../tools/eagle3_early_stop.py), [Modal entry point](../scripts/run_eagle3_search_on_modal.py).

Run `python tools/report_eagle3_search.py` to rebuild this report from saved traces. To reproduce the frozen evaluation with the already cached public models:

```sh
modal run scripts/run_eagle3_search_on_modal.py --stage quant_final --oracle \
  --precision sphinx_mixed --max-tokens 256 \
  --question-ids 81,82,91,92,101,102,111,112,121,122,131,132 \
  --configs-file voyager_out/eagle3_search_20260907/final_configs.json
```
