"""Build the EAGLE audit from analyze.py outputs; no model execution."""
import base64,csv,html,json,re
from pathlib import Path
import markdown

OUT=Path(__file__).resolve().parent
ROOT=Path('/Users/rli7/Desktop/specDecoding')
D=json.loads((OUT/'data/summary.json').read_text())
S=D['datasets'];B=S['final/N60_D5_K10'];C=S['final/N24_D5_K6']
def table(headers,rows):
    return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in rows)
def fig(name,alt):return f'![{alt}](figures/{name}.png)'
def readcsv(name):return list(csv.DictReader((OUT/'data'/name).open()))
final=[]
for name,label in [('N60_D5_K10','60 / 5 / 10'),('N24_D5_K6','24 / 5 / 6 — frozen selection'),('N28_D5_K6','28 / 5 / 6 — alternative')]:
    s=S['final/'+name]
    final.append([label,s['steps'],f"{s['mean_accepted']:.3f}",f"{s['mean_output']:.3f}",f"{100*s['zero_accept_rate']:.1f}%",f"{s['tokens_per_second']:.2f}",f"{s['heldout']['tokens_per_second']:.2f}"])
frequency=[]
for length in range(7):
    row=[length]
    for name in ['N60_D5_K10','N24_D5_K6','N28_D5_K6']:
        s=S['final/'+name];n=s['histogram'].get(str(length),0);row.append(f"{n} ({100*n/s['steps']:.1f}%)")
    frequency.append(row)
ledger=[]
for key,label in [('candidate_pool','Candidate scores considered'),('pool_not_selected','Candidates omitted from selected neural tree'),('verified_draft_nodes','Draft nodes verified'),('draft_accepted','Draft tokens accepted'),('unused_verified_drafts','Verified draft nodes not emitted'),('frontier_rows','Neural frontier rows'),('frontier_calls','Sequential frontier calls')]:
    ledger.append([label,f'{B[key]:,}',f'{C[key]:,}'])
costs=[]
for field,label in [('target_ms','Target verification'),('draft_frontier_ms','Draft expansion'),('draft_carry_ms','Accepted-feature carry'),('controller_ms','Controller allowance'),('extra_transfer_ms','Extra data movement'),('total_ms','Total decode model')]:
    costs.append([label,f'{B[field]/1000:.3f}',f'{C[field]/1000:.3f}',f'{(C[field]-B[field])/1000:+.3f}'])
depth=[]
e1=D['official']['eagle1'];hist={int(k):v for k,v in e1['histogram'].items()}
for dep,nodes in enumerate([4,8,8,3,2],1):
    hits=sum(v for k,v in hist.items() if k>=dep)
    depth.append([dep,nodes,f'{100*hits/e1["steps"]:.1f}%',f'{100*hits/(e1["steps"]*nodes):.1f}%'])
october=[]
for n,label in [('N24_D5_K6_control','Control D5/K6'),('N24_D5_K6_lookup60','Control + short copies'),('N24_D5_K6_longcopy60','Control + long copies'),('N24_D9_K4','D9/K4'),('N24_D9_K4_spine','D9/K4 + reserved spine'),('N24_D9_K4_spine_lookup60','D9/K4 + spine + copies'),('N24_D13_K4','D13/K4'),('N24_D13_K4_spine','D13/K4 + reserved spine'),('N24_D13_K2','D13/K2'),('N24_D13_K2_spine','D13/K2 + reserved spine')]:
    s=S['october/'+n]
    tail=sum(v for k,v in s['histogram'].items() if int(k)>6)
    october.append([label,s['steps'],f"{s['mean_accepted']:.3f}",tail,s['max_accepted'],f"{s['tokens_per_second']:.2f}",f"{100*(s['tokens_per_second']/C['tokens_per_second']-1):+.1f}%"])
precision=[];pr=readcsv('drafter_precision.csv')
for n in dict.fromkeys(r['config'] for r in pr):
    a=next(r for r in pr if r['config']==n and r['drafter']=='Quantized drafter');b=next(r for r in pr if r['config']==n and r['drafter']=='BF16 drafter')
    precision.append([n,f"{float(a['mean_accepted']):.3f} → {float(b['mean_accepted']):.3f}",f"{float(a['tokens_per_second']):.2f} → {float(b['tokens_per_second']):.2f}",f"{100*(float(b['tokens_per_second'])/float(a['tokens_per_second'])-1):+.1f}%"])
fidelity=[[r['policy'],r['question_id'],r['matching_prefix'],r['generated_tokens']] for r in readcsv('fidelity_checks.csv')]
M=json.loads((OUT/'data/manifest.json').read_text())

report=f'''# EAGLE acceptance, unused work, and tree depth

Analysis of saved EAGLE-1 and EAGLE-3 experiments · October 13, 2026

**The best supported EAGLE-3 tuning choice remains the compact 24-position tree.** It accepts fewer drafts per round than the original 60-position tree, but reduces verification and candidate-management cost enough to project **20.24 versus 19.53 tokens/s (+3.6%)**. The 28-position alternative is almost tied. Deeper trees, reserved long paths, copied branches, and BF16 drafting do not improve the selected configuration in these saved experiments.

These are acceptance measurements from saved traces combined with a compiler-based decode cost model. **The modern quantized results use a sequential-target oracle; actual quantized tree verification failed exact agreement in all six saved checks.** Thus the speed figures describe tuning candidates, not a demonstrated lossless implementation. No new inference was run for this analysis.

**How to read the counts.** Accepted length here means **draft tokens emitted**, excluding the one target-supplied root emitted in each round: `accepted = appended_width − 1`. The useful output is `accepted + 1`. A zero-accept round still emits that root. `N / D / K` means target verification positions including the root / recurrent draft expansion rounds / frontier width. Initial draft prediction precedes the D expansions, so D5 can supply **six draft tokens**, or seven total output tokens. A proposal omitted before verification and a verified branch that is not emitted are different sources of unused work; neither should automatically be called a target rejection.

**What data can be compared.** Historical official EAGLE-1 uses Vicuna-7B-v1.3 and EAGLE-3 uses Llama-3.1-8B-Instruct: 20 writing/roleplay questions, two turns each, a 512-token cap, FP16 execution. Those models generate different output streams. The controlled modern EAGLE-3 comparison replays the **same 1,820 token IDs** across 12 first-turn prompts in six categories, with a 256-token cap. Six prompts were used for tuning and six held out. Natural end-of-sequence makes lengths unequal. The October runs reproduce the original control's complete accepted-block sequence, and all ten retrieved raw files match their previously saved SHA-256 hashes.

**Accepted-length frequency**

{fig('01_accepted_length_frequency','Accepted draft-length frequency and each length’s contribution to useful accepted tokens')}

{table(['EAGLE-3 N / D / K','Rounds','Drafts accepted / round','Total output / round','Zero-accept rounds','Projected tok/s','Held-out tok/s'],final)}

All three rows emit the same 1,820 tokens. The 60-position tree contributes 1,442 accepted draft tokens plus 378 roots; the 24-position tree contributes 1,396 accepted drafts plus 424 roots. The extra 46 accepted drafts in the larger tree therefore save 46 target invocations, but do not reduce overall modeled time.

{table(['Drafts accepted','60 / 5 / 10 count (%)','24 / 5 / 6 count (%)','28 / 5 / 6 count (%)'],frequency)}

The deepest six-token accepts matter: they supply **52.4% of all accepted drafts** for the 60-position tree and **44.7%** for the 24-position tree. Removing the final round of every answer, to reduce EOS/length-censoring effects, leaves zero-accept rates of **6.3% versus 10.4%**. The larger tree improves agreement across the distribution; its loss is economic, not lower acceptance.

In the historical official traces, EAGLE-1 accepts **2.61 drafts/round**, with 10.7% zero accepts; EAGLE-3 accepts **4.13**, with 5.8% zero accepts. EAGLE-1 reaches its maximum five drafts in 19.6% of rounds, supplying 37.5% of its accepted tokens. EAGLE-3 reaches six in 42.4% of rounds, supplying 61.6%. These describe each recorded model/workload; they do not isolate an EAGLE-1-to-3 algorithm improvement. The main histograms include final blocks; uncensored-prefix summaries are exported separately.

**Where tokens and work are gained or lost**

{fig('02_candidate_work_and_cost','Candidate scoring, verified nodes, accepted tokens, and modeled cost per output token')}

{table(['Work over the common 1,820-token output','60 / 5 / 10','24 / 5 / 6'],ledger)}

Only **6.47%** of the larger tree's verified draft nodes become output, versus **14.32%** for the compact tree. This is node utilization, not an independent per-token correctness probability: alternatives can be useful insurance while only one path is emitted. Candidate-score counts also are not neural-forward counts. Each expansion scores K children for each of K frontier rows, yielding `K + D×K²` pool entries, while it runs only `D×K` frontier rows. Counting scored candidates as separate model calls would severely exaggerate compute.

{table(['Modeled seconds for 1,820 output tokens','60 / 5 / 10','24 / 5 / 6','24 minus 60'],costs)}

The compact tree removes **12,504 target verification positions**, saving 3.60 seconds in target work despite 46 more invocations. Candidate-management allowance saves another 1.26 seconds. Draft expansion becomes **1.39 seconds more expensive**, even with fewer rows, because it needs 230 more serial frontier calls. The compiled width-6 and width-10 frontiers cost roughly 7.16 and 7.30 ms per call: narrower batches do not proportionally reduce weight traffic or latency. Total saving is 3.24 seconds, producing the 3.6% throughput gain. Target verification still accounts for **78.4%** of selected-tree modeled time; expansion is 16.9%, and accepted-feature carry is 3.6%.

The token accounting also avoids a misleading interpretation: unused proposals are speculative work, not missing output. All modern candidates ultimately emit the same reference stream. The meaningful net gain is fewer expensive rounds for that stream, after paying for every draft and verifier operation.

**Which parts of the trees earn their cost**

{fig('03_depth_usage','Prefix survival, EAGLE-1 depth allocation, and observed accepted length versus the deepest selected node')}

For EAGLE-3, nonfinal prefix survival at draft depths 1–6 is **93.7%, 83.1%, 69.7%, 56.8%, 46.4%, 33.6%** for 60 positions, and **89.6%, 78.9%, 59.2%, 45.4%, 33.5%, 25.2%** for 24 positions. Much of the compact tree's acceptance loss occurs at depths 3–5, while its reduction in verified alternatives more than compensates under the current cost assumptions.

The compact tree contains a depth-six node in 304/424 rounds, yet only 104 rounds accept six drafts. In nonfinal rounds, acceptance reaches the tree's global maximum depth **27.7%** of the time, versus **34.4%** for the 60-position tree. This is limited evidence for benefit from adding depth. Stopping below the global maximum does not establish a rejection: the accepted path could terminate at a shallower leaf while another branch extends deeper.

The official EAGLE-1 preset has 25 draft nodes plus its root. Its depth allocation and observed aggregate use are:

{table(['Draft depth','Nodes offered','Rounds reaching depth','Accepted / offered nodes at depth'],depth)}

Depths 2 and 3 consume **16/25 = 64%** of the draft-node budget and provide **47.6%** of accepted tokens. Depth 3 has the lowest aggregate node utilization, 6.5%. That makes the middle branching structure a sensible place to investigate, but these totals do not justify pruning a particular branch: a rarely selected parent may support valuable deeper continuations.

**Exact branch identities are unavailable.** The saved traces record accepted lengths, pool sizes and maximum selected depth, but not selected node IDs, parent/rank paths or rejected siblings. The heatmaps therefore show depth use, not fabricated branch-rank attribution. We cannot tell whether rank-2 at depth 1, a particular spine, or an individual alternative supplied each accepted token.

**The October deeper-tree, spine, and copied-branch experiments**

{fig('05_deeper_trees_and_copying','Acceptance tails and compute costs for deeper EAGLE-3 trees, reserved spines and copied branches')}

All variants retain 24 neural verification positions. Copy variants can add positions up to a budget of 60. A reserved spine forces a longest beam path into the selected tree before filling the remaining positions by cumulative score.

{table(['Variant','Rounds','Drafts / round','Rounds accepting >6','Max drafts accepted','Projected tok/s','Vs control'],october)}

**More depth does produce longer accepts, but mostly redistributes where agreement occurs.** D9/K4 has 67 rounds accepting more than six drafts; their beyond-six portions contribute 118 drafts. Its mean acceptance rises only 3.29→3.39, and it saves nine rounds across the full stream. Target time falls by 1.50 seconds, while draft expansion adds **11.30 seconds**. Throughput falls **9.6%**. The 118 tail tokens are not 118 net saved rounds, because the policies visit different prefixes and give up other successful accepts.

Going from D9/K4 to D13/K4 leaves the total at **415 rounds** and the same mean acceptance, although a few individual block lengths change. It adds **11.76 seconds** of draft expansion. Despite a possible depth of 14, the globally selected maximum averages only **6.89**: most extra depth is generated and then discarded by score selection. This is the clearest evidence of wasted expansion in the saved runs.

Forcing the D13/K4 spine preserves a 14-deep path every round, but **no round accepts all 14 drafts; the maximum observed is 11**. It actually needs 434 rounds, ten more than the control. Mean acceptance falls to 3.19 and projected speed falls 22.9%. At D9, forcing the spine likewise changes 415→421 rounds. These controlled comparisons suggest that reserving long paths displaces more useful alternatives within the 24-node budget. The absent node identities prevent naming exactly which alternatives were displaced.

Long-copy branches add **2,119 verified rows** and eight accepted tokens at the prefixes where the copies are tested. Overall they reduce 424→422 rounds: subsequent boundaries and draft histories change, so local extra matches do not translate one-for-one into net savings. Target work increases 1.41 seconds and speed falls 1.5%. Only three rounds exceed six accepted drafts, although one reaches 12. Short copies have almost identical economics. These variants already lose while their extra CPU lookup/spine-selection overhead is omitted from the original model.

The common target stream has repeated 4-grams at **4.26%** of its eligible positions. This is a rough repetition diagnostic, not a direct measure of lookup coverage: copies may match the prompt, and not every repeated phrase is proposed at a visited prefix. It does show why assuming widespread long-repeat benefits would be unwarranted here.

{fig('08_topology_and_depth_tradeoff','Static tree topology screen and the survival tradeoff of longer reserved paths')}

The original tuning screen agrees with the later tests: moderate 24–28-position trees occupy the strongest region, while narrow deep chains lose too much time to serial drafting. Six recent-acceptance switching policies were also screened. The best, `recent3_N16_N24`, projects **20.13 tok/s** versus **20.28** for fixed 24/5/6 on that same shorter tuning workload, with 3.21 versus 3.30 drafts accepted per round. The switching results range down to 18.52 tok/s; they do not establish a better default. These tuning rates use 602 tokens and should not be mixed with the 1,820-token final table.

**Early stopping: exact savings, usually too small at the selected depth**

{fig('06_exact_early_stopping','Skipped frontier calls and throughput sensitivity to the early-stop controller cost')}

The probability bound skips expansion when descendants cannot enter the selected top tree. All 11 paired variants retain the same accepted blocks; the saved validation also records **98 exact comparisons of tokens, paths, masks and positions**. Across 1,536 replay steps, 233 frontier calls are skipped. This is a tree-construction equivalence check, separate from the target-verifier correctness problem below.

At selected 24/5/6, just **8 of 700** configured expansion calls are skipped, saving 57.3 ms of draft work. The 560 bound checks add enough controller allowance to outweigh that: **20.28→20.23 tok/s (−0.27%)** at 10 µs per controller item. The estimated break-even allowance is about **4.18 µs/item**; even zero controller cost yields only a 0.20% gain. D7/K4 gains 1.22% at 10 µs, but remains below the fixed-tree leader. Early stopping is useful for avoiding some waste in deeper searches, not evidence that deeper trees now win.

**Higher draft precision does not repair the economics**

{fig('07_drafter_precision','Matched quantized-versus-BF16 drafter acceptance and projected throughput')}

The controlled precision check holds the quantized target features and all 602 output token IDs fixed, changing only draft precision and its cost.

{table(['Configuration','Accepted drafts: quantized → BF16','Projected tok/s: quantized → BF16','Throughput change'],precision)}

BF16 drafting slightly improves agreement in two configurations and slightly worsens it in the selected one. In each case its added cost dominates. A separate BF16 target-and-draft screen exists, but changes the target stream as well; it cannot establish the causal value of draft precision. Likewise, historical projections that combine FP16 acceptance with quantized costs are not measurements of a quantized decoder's acceptance.

**Prompt variation and confidence in the small gain**

{fig('04_prompt_and_category_effects','Per-question throughput gains and acceptance by prompt category')}

The selected tree's strongest agreement is coding (**4.45 accepted drafts/round**) and math (**4.06**); roleplay (**2.15**) and reasoning (**2.57**) are weaker. There is just one tuning and one held-out question in each category. The compact tree wins on nine of twelve individual prompts, but loses on held-out roleplay, reasoning and extraction. The extraction loss is about 22.8% on an answer only **nine tokens** long; it should not be weighted like a 256-token coding answer when estimating total-throughput gain.

Aggregate throughput is total tokens divided by total modeled time. The selected configuration gains **2.3% on the six held-out prompts**; the saved descriptive paired-question bootstrap interval is **−3.1% to +9.7%**. This is consistent with a modest improvement but does not establish general superiority. The 28-position variant's 20.32 tok/s combined rate is just 0.4% above the selected one and has a slightly lower held-out rate. It does not overturn the frozen tuning choice.

**Correctness boundary: acceptance replay is not actual tree verification**

The oracle determines how far a proposed path matches precomputed sequential target tokens and supplies the target feature stream. The EAGLE draft expansions are real recorded neural executions, but an oracle `greedy_equal=True` is guaranteed by the reference stream. It does not test whether evaluating a quantized target over a speculative tree produces the same outputs as sequential decoding.

All six saved actual quantized tree checks diverged from their corresponding sequential target:

{table(['Tree policy','Question','Matching prefix length (tokens)','Generated tokens'],fidelity)}

A separate diagnostic changes a committed attention output from **0.96875 to 0.0** by adding a fully masked speculative value of 1000. The value changes INT6 scales shared across token positions before attention masking. This proves that masking alone does not isolate committed values under that quantization scheme. It does not prove that this mechanism accounts for every observed divergence; that attribution was not isolated. The current prototype stores BF16 KV, but uses quantized attention intermediates; it does **not** implement native KIVI cache semantics.

The historical official FP16 runs also have imperfect exact-answer checks: EAGLE-1 matches 33/40 turns against its own baseline; EAGLE-3 matches 27/40. Those string comparisons do not establish bitwise losslessness. The older local EAGLE-1 implementation is excluded from this acceptance report because it matched the official implementation on only 4/40 turns in its separate 1,024-token comparison.

**What the evidence supports doing next**

Keep 24/5/6 as the compact EAGLE-3 tuning candidate, with 28/5/6 as a close alternative. The saved data favor better useful agreement within that budget over longer reserved paths or more costly draft precision. Fix speculative/committed quantization-scale isolation and verify actual accepted-path commit semantics before making lossless speed claims; then recollect acceptance on the corrected target execution.

To identify the best branches directly, a future trace needs the selected node IDs, parent IDs, logical depth, sibling rank and cumulative score; the accepted node path; the target next token and first mismatch; the stop reason (leaf, mismatch, EOS or length limit); and per-stage timing. For copied paths it should also retain the source span and local base-tree acceptance. Those fields would distinguish useful alternatives from unused branches and avoid mistaking early leaves for target rejections. This analysis does not modify the decoder or launch that follow-up experiment.

**Cost assumptions and reproducibility**

Modern projections preserve the saved assumptions: 32 GB/s DRAM, 1.75 MiB scratchpad, 64×64 array, vector width 64, 1 GHz, fixed cost-model context 1,024 and 2,048 cache slots. Target linears use NF4 weights/activations with INT6 attention/head inputs; draft weights are NF4 with INT6 activations/attention. Norm outputs and cache storage are BF16. Costs include every selected target position, all actually executed frontier expansions, accepted-feature carry, modeled transfers and a 10 µs controller allowance per item. Initial prefill is excluded. Compiler probes extrapolate target-layer schedules and are not full hardware timing. The October long-copy audit uses the saved extra width-16 carry anchor.

These targets, cache semantics, prompts and cost assumptions differ from the earlier standard-SD report. A single cross-method speed ranking would be misleading. The recurring economic pattern can be compared—acceptance must pay for draft and verification work—but a fair SD-versus-EAGLE speed comparison needs the same target, quantization, cache, token references and cost model.

This audit reproduced **{len(M['checks'])} recorded totals/accounting checks**, independently rebuilt the per-round cost sums, checked identical target streams, and verified all ten October raw hashes. The figures are available as PNG and SVG; the HTML embeds all eight PNGs for offline reading.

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
'''
(OUT/'report.md').write_text(report)
body=markdown.markdown(report,extensions=['tables','fenced_code','sane_lists'])
def embedded(m):
    p=OUT/m.group(1)
    return 'src="data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()+'"'
body=re.sub(r'src="(figures/[^\"]+\.png)"',embedded,body)
page='''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>EAGLE acceptance and tree utilization</title><style>
:root{color-scheme:light;--ink:#183044;--muted:#526675;--accent:#236897;--line:#dbe5eb}*{box-sizing:border-box}body{margin:0;background:#eef3f6;color:var(--ink);font:17px/1.64 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}main{max-width:1180px;margin:32px auto;background:white;padding:48px 56px;border:1px solid var(--line);border-radius:16px;box-shadow:0 12px 36px #1a354410}h1{font-size:40px;line-height:1.15;margin:0 0 10px;letter-spacing:-1px}p{margin:18px 0}h1+p{color:var(--muted);font-size:15px;margin-bottom:28px}p:has(>strong:only-child){font-size:24px;line-height:1.3;margin-top:44px;padding-top:20px;border-top:1px solid var(--line)}a{color:var(--accent);text-underline-offset:3px}img{display:block;width:100%;height:auto;margin:26px 0}table{border-collapse:collapse;width:100%;font-size:14px;line-height:1.45;margin:24px 0;display:block;overflow:auto}thead{background:#e9f1f6}th,td{padding:11px 12px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left;white-space:normal;min-width:100px}tbody tr:nth-child(even){background:#f7fafc}th{font-weight:650}code{font:14px/1.5 ui-monospace,monospace;background:#edf2f5;border-radius:4px;padding:2px 4px}pre{overflow:auto;background:#edf2f5;padding:18px;border-radius:9px}pre code{padding:0}li{margin:9px 0}strong{font-weight:680}@media(max-width:720px){main{margin:0;padding:26px 18px;border:0;border-radius:0}h1{font-size:32px}body{font-size:16px}}@media print{body{background:white}main{border:0;box-shadow:none;margin:0;padding:0;max-width:none}img,table{break-inside:avoid}a{color:inherit}p{orphans:3;widows:3}}
</style></head><body><main>'''+body+'</main></body></html>'
assert page.count('src="data:image/png;base64,')==8
(OUT/'report.html').write_text(page)
print(f'Built {len(report.split()):,}-word report; {len(page):,}-byte self-contained HTML.')
