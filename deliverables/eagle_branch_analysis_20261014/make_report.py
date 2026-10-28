"""Build the EAGLE-3 branch report from analyze.py outputs; no model execution."""
import base64,csv,json,re
from pathlib import Path
import markdown

OUT=Path(__file__).resolve().parent
D=json.loads((OUT/'data/summary.json').read_text());M=json.loads((OUT/'data/manifest.json').read_text())
C=D['configs'];SAVED=D['saved_oct13'];X=D['cross_check_n28_reselected_at_24'];E=D['example_q111_round7']
NAMES=['N60_D5_K10','N24_D5_K6','N28_D5_K6'];SHORT={'N60_D5_K10':'60 / 5 / 10','N24_D5_K6':'24 / 5 / 6','N28_D5_K6':'28 / 5 / 6'}
NODES={'N60_D5_K10':60,'N24_D5_K6':24,'N28_D5_K6':28}
A={n:C[n]['all'] for n in NAMES};S=A['N24_D5_K6']
CATS=['writing','roleplay','reasoning','math','coding','extraction']
def table(headers,rows):
    return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in rows)
def fig(name,alt):return f'![{alt}](figures/{name}.png)'
def pct(x,d=1):return f'{100*x:.{d}f}%'
def sg(x,d=1):return f'{x:+.{d}f}'.replace('-','−')
def per(a,key):return a[key]/a['rounds']
WHAT=list(csv.DictReader((OUT/'data/budget_whatif.csv').open()))
def what(cfg,n,cat='all'):return next(r for r in WHAT if r['config']==cfg and r['category']==cat and int(r['n_prime'])==n)
def wa(cfg,n,cat='all'):return C[cfg]['category'][cat]['whatif'][str(n)] if cat!='all' else A[cfg]['whatif'][str(n)]

# Headline numbers.
rec_tokens={n:A[n]['accepted']+A[n]['rounds'] for n in NAMES}
exact=sum(A[n]['exact_rounds'] for n in NAMES);rounds=sum(A[n]['rounds'] for n in NAMES)
w20,w24=wa('N24_D5_K6',20),wa('N24_D5_K6',24);ci20=json.loads(what('N24_D5_K6',20)['delta_tps_pct_ci95'])
d20=float(what('N24_D5_K6',20)['delta_tps_pct_vs_N']);d16=float(what('N24_D5_K6',16)['delta_tps_pct_vs_N'])
d2824=float(what('N28_D5_K6',24)['delta_tps_pct_vs_N']);ci2824=json.loads(what('N28_D5_K6',24)['delta_tps_pct_ci95'])
best60=max(A['N60_D5_K10']['whatif'],key=lambda n:A['N60_D5_K10']['whatif'][n]['tokens_per_second'])
d60=float(what('N60_D5_K10',int(best60))['delta_tps_pct_vs_N']);ci60=json.loads(what('N60_D5_K10',int(best60))['delta_tps_pct_ci95'])
round_ms24=w24['ms']/S['rounds'];cost4=(w24['ms']-w20['ms'])/S['rounds']
breakeven=(w24['ms']/w20['ms']-1)*w20['tokens']/S['rounds']
unused=S['unused_nodes']
fragile_rate={n:A[n]['fragile_inexact']/A[n]['fragile_rounds'] for n in NAMES}
robust_rate={n:A[n]['robust_inexact']/(A[n]['rounds']-A[n]['fragile_rounds']) for n in NAMES}
inexact={n:A[n]['rounds']-A[n]['exact_rounds'] for n in NAMES}
dr24=C['N24_D5_K6']['depth']
def rng(n,key):
    v=[100*r[key]/r['parent_expanded'] for r in C[n]['depth']];return f'{min(v):.0f}–{max(v):.0f}%'
gap=[round(100*(r['reference_in_topk']-r['accepted'])/r['parent_expanded']) for r in dr24 if r['depth']>=3]
deep6={n:f"{100*C[n]['depth'][5]['top1_correct']/C[n]['depth'][5]['parent_expanded']:.0f}" for n in NAMES}
cat_gain={c:C['N24_D5_K6']['category'][c]['whatif']['24']['mean_accepted']-C['N24_D5_K6']['category'][c]['whatif']['20']['mean_accepted'] for c in CATS}
top_gain=max(cat_gain,key=cat_gain.get)
need=sorted(int(r['needed_nodes'])-24 for r in csv.DictReader((OUT/'data/rounds.csv').open()) if r['config']=='N24_D5_K6' and r['stop']=='budget_cut')
need_median=need[len(need)//2];need_le4=sum(v<=4 for v in need)

# Section tables.
rank_rows=[]
for label,f in [('Accepted drafts / round (CPU replay)',lambda a,n:f"{a['mean_accepted']:.3f}"),
                ('Accepted tokens that are their parent’s top-1 child',lambda a,n:pct(a['top1_token_share'])),
                ('Accepted tokens at or below a non-top-1 node',lambda a,n:pct(a['off_spine_share'])),
                ('Accepting rounds whose first draft was not top-1',lambda a,n:f"{a['rounds_first_token_not_top1']} / {a['rounds_with_leaf']} ({pct(a['rounds_first_token_not_top1']/a['rounds_with_leaf'],0)})"),
                ('Drafter top-1 = reference, depths 1–6',lambda a,n:'–'.join(f"{100*r['top1_correct']/r['parent_expanded']:.0f}" for r in [min(C[n]['depth'],key=lambda r:r['top1_correct']/r['parent_expanded']),max(C[n]['depth'],key=lambda r:r['top1_correct']/r['parent_expanded'])])+'%'),
                ('Reference anywhere in drafter top-K, depths 1–6',lambda a,n:'–'.join(f"{100*r['reference_in_topk']/r['parent_expanded']:.0f}" for r in [min(C[n]['depth'],key=lambda r:r['reference_in_topk']/r['parent_expanded']),max(C[n]['depth'],key=lambda r:r['reference_in_topk']/r['parent_expanded'])])+'%')]:
    rank_rows.append([label]+[f(A[n],n) for n in NAMES])
depth_rows=[]
for r in dr24:
    e=r['parent_expanded'];acc=r['accepted']
    depth_rows.append([r['depth'],e,pct(r['top1_correct']/e,0),pct(r['reference_in_topk']/e,0),f"{acc} ({pct(acc/e,0)})",
                       ' / '.join(str(r[f'accepted_rank{k}']) for k in (1,2,3))+f" / {sum(r[f'accepted_rank{k}'] for k in (4,5,6))}"])
waste_rows=[]
for label,key,kind in [('Verified draft nodes','verified_nodes','n'),('Accepted (emitted)','nodes_accepted','n'),
                       ('Sibling of an accepted node, wrong token','nodes_sibling_of_accepted','u'),('At the stopping position, all wrong','nodes_at_stop_position','u'),
                       ('Under an already-rejected parent','nodes_under_rejected_parent','u'),('Past the end of the reference','nodes_beyond_reference','u'),
                       ('Frontier rows computed','frontier_rows','n'),('Row never entered the tree','rows_outside_tree','r'),
                       ('Row in tree, no child verified','rows_in_tree_zero_yield','r'),('Row’s children verified, none accepted','rows_children_verified_none_accepted','r'),
                       ('Row produced an accepted child','rows_produced_accepted_child','r'),
                       ('Frontier calls that produced an accepted token','calls_productive','c'),('Frontier calls that fed nothing into the tree','calls_zero_feed','c')]:
    cells=[]
    for n in NAMES:
        a=A[n];v=per(a,key)
        share={'u':a[key]/a['unused_nodes'],'r':a[key]/a['frontier_rows'],'c':a[key]/a['frontier_calls']}.get(kind)
        cells.append(f'{v:.2f}'+(f' ({pct(share,0)})' if share is not None else ''))
    waste_rows.append([label]+cells)
stop_rows=[[label]+[f"{A[n]['stop_'+k]} ({pct(A[n]['stop_'+k]/A[n]['rounds'],0)})" for n in NAMES] for k,label in
           [('full_depth','Matched to maximum depth (6 drafts)'),('budget_cut','Next token was drafted but cut by N'),('drafter_miss','Next token not in the leaf’s top-K'),
            ('beam_cut','Leaf never expanded (outside beam)'),('reference_end','Reference ended (EOS or cap)')]]
margin_rows=[]
for label,f in [('Rounds with an exact score tie at the cutoff',lambda a:f"{a['cutoff_ties']} ({pct(a['cutoff_ties']/a['rounds'],0)})"),
                ('Median cutoff log-prob (1 ULP there)',lambda a:f"{a['cutoff_logp_median']:.2f} ({'1/32' if a['cutoff_logp_median']<=-4 else '1/64'} nat)".replace('-','−')),
                ('Median accepted-leaf margin',lambda a:f"{a['leaf_margin_median_ulp']:.0f} ULPs ({a['leaf_margin_median_nats']:.2f} nats)"),
                ('Accepted leaf tied with best excluded (0 ULPs)',lambda a:f"{a['leaf_margin_le0']} / {a['rounds_with_leaf']}"),
                ('Accepted leaf within ≤1 ULP; within ≤2 ULPs',lambda a:f"{a['leaf_margin_le1']}; {a['leaf_margin_le2']} ({pct(a['leaf_margin_le2']/a['rounds_with_leaf'])})"),
                ('Budget-cut stops with next token ≤2 ULPs below cutoff',lambda a:f"{a['budget_cut_le2']} / {a['stop_budget_cut']}"),
                ('Rounds with any decision ≤2 ULPs (fragile)',lambda a:f"{a['fragile_rounds']} ({pct(a['fragile_rounds']/a['rounds'])})"),
                ('Replay ≠ recorded length: fragile vs other rounds',lambda a:f"{pct(a['fragile_inexact']/a['fragile_rounds'],0)} vs {pct(a['robust_inexact']/(a['rounds']-a['fragile_rounds']),0)}"),
                ('Selected nodes whose parent lost a tie (grafted)',lambda a:f"{a['orphans']} ({a['grafted_accepts']} accepted)")]:
    margin_rows.append([label]+[f(A[n]) for n in NAMES])
budget_rows=[]
for nn in range(12,61,4):
    row=[nn]
    for n in NAMES:
        if nn>NODES[n]:row+=['','']; continue
        w=what(n,nn);ci=json.loads(w['delta_tps_pct_ci95']) if w.get('delta_tps_pct_ci95') else None
        row.append(f"{float(w['mean_accepted']):.3f}")
        row.append('**own N**' if nn==NODES[n] else f"{sg(float(w['delta_tps_pct_vs_N']))}% [{sg(ci[0])}, {sg(ci[1])}]")
    budget_rows.append(row)
cat_rows=[]
for cat in CATS:
    s=C['N24_D5_K6']['category'][cat];w=C['N60_D5_K10']['category'][cat]['whatif']
    best=max(w,key=lambda n:w[n]['tokens_per_second'])
    cat_rows.append([cat,s['rounds'],f"{s['mean_accepted']:.2f}",pct(s['top1_token_share'],0),pct(s['off_spine_share'],0),
                     ' / '.join(pct(s['stop_'+k]/s['rounds'],0) for k in ['full_depth','budget_cut','drafter_miss']),
                     f"{sg(s['whatif']['24']['mean_accepted']-s['whatif']['20']['mean_accepted'],2)}",f"{sg(100*(s['whatif']['20']['tokens_per_second']/s['whatif']['24']['tokens_per_second']-1))}%",best])

report=f'''# EAGLE-3 branch attribution, waste, and budget

Offline CPU replay of the three quantized EAGLE-3 trees · October 14, 2026

**Most accepted drafts are the drafter’s top-1 choice, but the branches matter.** In the selected 24 / 5 / 6 tree, **{pct(S['top1_token_share'],0)}** of accepted tokens are the top-1 child of their parent. Still, **{pct(S['off_spine_share'],0)}** sit at or below a non-top-1 node: a single top-1 chain at the same prefixes would not have emitted them. Given that the path reached a depth, the drafter’s top-1 matches the reference **{rng('N24_D5_K6','top1_correct')}** of the time at every depth, and the reference is somewhere in its top six **{rng('N24_D5_K6','reference_in_topk')}** of the time.

**Most unused verification is under parents that were already wrong.** At 24 / 5 / 6, {per(S,'unused_nodes'):.1f} of 23 verified draft nodes per round are not emitted. **{pct(S['nodes_under_rejected_parent']/unused,0)}** of those hang under a rejected parent; {pct(S['nodes_sibling_of_accepted']/unused,0)} are siblings of an accepted node. The commonest stop is a budget cut (**{pct(S['stop_budget_cut']/S['rounds'],0)}** of rounds): the drafter proposed the next token, but it scored below the 23-node cutoff.

**BF16 rounding rarely decides the accepted path, but often decides the tree edge.** {pct(S['cutoff_ties']/S['rounds'],0)} of rounds have an exact score tie at the selection cutoff. The accepted leaf is within two BF16 ULPs of being dropped in only **{S['leaf_margin_le2']} of {S['rounds_with_leaf']}** rounds. Rounds that do contain a near-tie decision miss the recorded A100 length **{pct(fragile_rate['N24_D5_K6'],0)}** of the time, versus {pct(robust_rate['N24_D5_K6'],0)} otherwise.

**The budget what-ifs support keeping 24–28 positions.** Re-selecting each round’s own pool, 24 → 20 positions loses {S['mean_accepted']-w20['mean_accepted']:.2f} drafts/round and **{sg(d20)}%** modeled throughput (question bootstrap {sg(ci20[0])} to {sg(ci20[1])}%). On the 28-position pools, 28 → 24 costs {sg(d2824)}%. The wider K=10 pool peaks at N′={best60}. At a matched 24 positions, it accepts about as much as K=6 while costing more to draft and select.

**How to read this.** Each round’s pool holds the `K + D·K²` candidates the drafter scored; `N − 1` of them are verified. *Rank* is a node’s position among the K children of its parent, by drafter log-prob (rank 1 = top-1). *Accepted* counts draft tokens only; each round also emits one target root. Depth 1–6 is the draft token position. All numbers are aggregates; per-node values come from an approximate replay.

**Caveats that bound every number here**

- **Oracle acceptance.** “Accepted” means the longest tree path matching a saved *sequential* quantized-target token stream. It is not actual tree verification. All six saved quantized tree-verification checks diverged from sequential decoding (Oct 13 report).
- **CPU replay fidelity.** The drafter was rerun on CPU over the saved target features at the recorded round boundaries. **{exact} / {rounds} rounds ({pct(exact/rounds)})** reproduce the recorded A100 accepted length. Total emitted tokens are {rec_tokens['N24_D5_K6']:,} / {rec_tokens['N28_D5_K6']:,} / {rec_tokens['N60_D5_K10']:,} versus the recorded 1,820 for 24 / 28 / 60 positions. Mismatches fall in both directions.
- **Quantized drafter only.** NF4 weights with INT6 activations, as in the run; BF16-drafter trees were not replayed.
- **Small workload.** Twelve first-turn MT-Bench questions, two per category, 256-token cap.

**1. Which branches produce the accepted tokens**

{fig('01_rank_attribution','Drafter top-1 accuracy by depth, rank of accepted nodes, and share of accepted tokens on side branches')}

{table(['Rank attribution','60 / 5 / 10','24 / 5 / 6','28 / 5 / 6'],rank_rows)}

The drafter’s conditional accuracy barely decays with depth: once a prefix has matched, the next top-1 is right about **70%** of the time at depth 1 and still {deep6['N60_D5_K10']}–{max(deep6.values())}% at depth 6. Acceptance falls with depth mainly because the per-depth hits multiply. Deeper positions are reached more often in easy passages such as code, which may flatter the deep rates somewhat.

Non-top-1 choices near the root carry the most tokens, because everything beneath them is off the spine. At depth 1 of the selected tree, {dr24[0]['accepted_rank2']+dr24[0]['accepted_rank3']+dr24[0]['accepted_rank4']+dr24[0]['accepted_rank5']+dr24[0]['accepted_rank6']} of {dr24[0]['accepted']} accepted first drafts came from ranks 2–6. Question 111, round {E['round']} is the clearest case. The drafter put {pct(E['top1_prob'],0)} on its first choice, but the reference followed the {pct(E['first_node_prob'],0)} second choice. That branch then accepted all {E['accepted']} drafts (ranks {', '.join(map(str,E['ranks']))}), where a top-1 chain would have accepted none.

{table(['24 / 5 / 6 depth','Reached, parent expanded','Top-1 = reference','In top-6','Accepted','Accepted ranks 1 / 2 / 3 / 4–6'],depth_rows)}

“In top-6” minus “accepted” is the share lost to the verification budget rather than to the drafter. It is small at depths 1–2 but {min(gap)}–{max(gap)} points at depths 3–6. That gap is the space that budget or tree-shape changes can work in.

**2. Where the verified and drafted work goes**

{fig('02_waste_and_stop_reasons','Fate of verified nodes, fate of frontier rows, and stop reasons for each tree')}

{table(['Per round (share)','60 / 5 / 10','24 / 5 / 6','28 / 5 / 6'],waste_rows)}

Shares in parentheses are of unused verified nodes, of frontier rows, or of frontier calls. Nodes under a rejected parent are insurance that pays only when their parent matches. They are the main cost of a wider tree: {per(A['N60_D5_K10'],'nodes_under_rejected_parent'):.1f} per round at 60 positions versus {per(S,'nodes_under_rejected_parent'):.1f} at 24. Siblings of accepted nodes are the price of hedging at positions the path actually reached.

On the drafter side, {pct(S['rows_outside_tree']/S['frontier_rows'],0)} of frontier rows at 24 / 5 / 6 never enter the verified tree. Rows are batched, so this costs little: a width-6 frontier call costs about the same as width 1. The expensive unit is the sequential call. **{S['calls_zero_feed']} of {S['frontier_calls']:,} calls ({pct(S['calls_zero_feed']/S['frontier_calls'])}) fed nothing into the tree.** That is the ceiling for any exact early-stop rule on this workload. The Oct 13 probability bound skipped 8 of 700 calls on its tuning workload. Only {pct(S['calls_productive']/S['frontier_calls'],0)} of calls produced an accepted token.

{table(['Why the accepted path stopped','60 / 5 / 10','24 / 5 / 6','28 / 5 / 6'],stop_rows)}

Budget cuts are fixable by a larger or better-shaped tree; drafter misses are not. Even the 60-position tree stops on a budget cut in {pct(A['N60_D5_K10']['stop_budget_cut']/A['N60_D5_K10']['rounds'],0)} of rounds: its K=10 beam drafts the next token more often, but many of those candidates still fall below the 59-node cutoff. Leaves left outside the beam are rare at K=6.

**3. How close the boundaries were**

{fig('03_bf16_margins','Accepted-leaf margin in BF16 ULPs, extra nodes needed for one more token, and replay mismatch by fragility')}

{table(['BF16 score margins','60 / 5 / 10','24 / 5 / 6','28 / 5 / 6'],margin_rows)}

Tree scores are cumulative BF16 log-probs. Near the cutoff, around −4 to −6 nats, one ULP is 1/32 nat. Exact ties are common. A child whose log-prob is below half an ULP of its parent’s score adds nothing in BF16, so it ties its parent. The accepted leaf, however, usually clears the cutoff comfortably: the median margin is about 1.8 nats. A one- or two-ULP perturbation would drop the deepest accepted token in under 3% of accepting rounds.

“Fragile” rounds have any accepted-length decision within two ULPs: leaf retention, next-token admission, or beam membership along the path. They are few but mismatch the A100 run far more often. That accounts for {A['N24_D5_K6']['fragile_inexact']} of the {inexact['N24_D5_K6']} mismatched rounds at 24 / 5 / 6. The other {inexact['N24_D5_K6']-A['N24_D5_K6']['fragile_inexact']} are not near-tie cases; the replay tool attributes such misses to CPU-versus-A100 numerics amplified by INT6 activation codes.

The official selection code has a tie edge case. When a child ties its parent at the cutoff, top-k can keep the child and drop the parent. `searchsorted` then attaches the child to the next selected index. This happened to {A['N24_D5_K6']['orphans']} / {A['N28_D5_K6']['orphans']} / {A['N60_D5_K10']['orphans']} selected nodes across all rounds, and supplied one accepted token (28 / 5 / 6, question 111). A verifier port should break score ties parent-first and select with deterministic tie order, so that CPU, GPU and accelerator build the same tree.

**4. Budget what-ifs**

{fig('04_budget_whatif','Mean accepted drafts and modeled throughput when each round re-selects a smaller tree from the same pool')}

For each recorded round, the top N′ − 1 nodes are re-selected from the same pool, in score order, and the accepted length is recomputed at the same prefix. This is exact per round but **ignores boundary shifts**: a shorter accept would move every later round. Throughput reuses the Oct 13 decode model with N′ target positions, and the 95% interval is a paired bootstrap over the 12 questions.

{table(['N′','60 / 5 / 10 drafts','Δ tok/s vs 60','24 / 5 / 6 drafts','Δ tok/s vs 24','28 / 5 / 6 drafts','Δ tok/s vs 28'],budget_rows)}

At 24 / 5 / 6, four more positions cost {cost4:.2f} ms per round, {pct(cost4/round_ms24)} of a {round_ms24:.0f} ms round. They pay only if they add about **{breakeven:.2f}** accepted drafts per round. Between 12 and 24 positions every step clears that bar. From 24 to 28 the gain is {wa('N28_D5_K6',28)['mean_accepted']-wa('N28_D5_K6',24)['mean_accepted']:.3f}, just above it. The K=10 pool peaks at N′={best60} ({sg(d60)}% vs 60, interval {sg(ci60[0])} to {sg(ci60[1])}%). Re-selection above each configuration’s own N is also possible from these pools, since the pool does not depend on N; it was not run here.

The method checks out where it can be checked. On the {X['shared_prefixes']} prefixes visited by both the 24- and 28-position replays, the pools are identical. Re-selecting the 28-position tree down to 24 gives the same accepted length as the real 24-position tree in **{X['same_accepted_length']} / {X['shared_prefixes']}** rounds. Over all rounds, though, the 28-position pools re-selected at 24 average {X['n28_all_rounds_reselected_24_mean']:.3f} drafts versus {X['n24_all_rounds_mean']:.3f} on the 24-position replay’s own rounds. The {X['n28_all_rounds_reselected_24_mean']/X['n24_all_rounds_mean']*100-100:.1f}% gap comes from which prefixes each run visited. That is the scale of the boundary-shift error, so compare N′ within a curve, not between curves.

**5. Prompt categories**

{fig('05_category_budget_whatif','Mean accepted drafts versus verification budget for each prompt category')}

{table(['24 / 5 / 6 category','Rounds','Drafts / round','Top-1 share','Off-spine share','Stops: full depth / budget / drafter miss','Drafts gained 20 → 24','Δ tok/s at N′=20','K=10 pool best N′'],cat_rows)}

The categories fail for different reasons. Roleplay is drafter-limited: most of its stops are drafter misses, so budget cannot help much. Coding and math often run out of depth. Writing and reasoning stop on budget cuts most often, yet {top_gain} gains the most from 20 to 24 positions: the median budget-cut round at 24 / 5 / 6 would need {need_median} more nodes to admit its next token, and only {need_le4} of {len(need)} need four or fewer. With two questions per category, and extraction only 8 rounds long, these are leads rather than conclusions.

**What this supports doing next**

- Keep 24 / 5 / 6, or 28 / 5 / 6. Smaller trees lose acceptance faster than they save verification, and K=10 brings no extra acceptance at a matched budget.
- Keep the tree rather than a chain: over a third of accepted tokens depend on a non-top-1 branch.
- Look at tree *shape*, not size. Most unused nodes hang under parents that were already wrong. The per-round re-selection in `analyze.py` is exact on these pools, so alternative selection rules can be screened offline before any GPU run, for example per-depth quotas or rank caps under weak depth-1 siblings.
- Fix tie handling before porting selection to hardware: parent-first, deterministic order, or higher-precision cumulative scores.
- Early stopping can save at most about {pct(S['calls_zero_feed']/S['frontier_calls'],0)} of frontier calls at 24 / 5 / 6.

**Reproducibility**

The audit asserts that every replay round aligns with its recorded prefix and reference tokens. Recomputed accepted paths, using the official parent mapping, equal the replay’s in every round. Re-selection at N′ = N reproduces every round, and pricing the recorded rounds reproduces the saved Oct 13 throughputs ({SAVED['N24_D5_K6']['tokens_per_second']:.2f} / {SAVED['N28_D5_K6']['tokens_per_second']:.2f} / {SAVED['N60_D5_K10']['tokens_per_second']:.2f} tok/s). {len(M['checks'])} check groups are listed in the manifest. No model inference was run.

- [All round records](data/rounds.csv), [per-depth rank funnel](data/depth_rank.csv), [category summaries](data/category_summary.csv), [budget what-ifs](data/budget_whatif.csv).
- [Analysis source](analyze.py), [report generator](make_report.py), [source hashes and checks](data/manifest.json), [complete numeric summary](data/summary.json).
- Inputs: [tree replay tool](../../tools/eagle3_tree_replay.py), replay outputs in `run_logs/eagle3_tree_replay_20261014/` (gitignored, local only), [Oct 13 acceptance report](../eagle_acceptance_20261013/report.md).

```sh
python analyze.py --repo /Users/rli7/Desktop/specDecoding
python make_report.py
```
'''
(OUT/'report.md').write_text(report)
body=markdown.markdown(report,extensions=['tables','fenced_code','sane_lists'])
def embedded(m):
    return 'src="data:image/png;base64,'+base64.b64encode((OUT/m.group(1)).read_bytes()).decode()+'"'
body=re.sub(r'src="(figures/[^\"]+\.png)"',embedded,body)
page='''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>EAGLE-3 branch analysis</title><style>
:root{color-scheme:light;--ink:#183044;--muted:#526675;--accent:#236897;--line:#dbe5eb}*{box-sizing:border-box}body{margin:0;background:#eef3f6;color:var(--ink);font:17px/1.64 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}main{max-width:1180px;margin:32px auto;background:white;padding:48px 56px;border:1px solid var(--line);border-radius:16px;box-shadow:0 12px 36px #1a354410}h1{font-size:40px;line-height:1.15;margin:0 0 10px;letter-spacing:-1px}p{margin:18px 0}h1+p{color:var(--muted);font-size:15px;margin-bottom:28px}p:has(>strong:only-child){font-size:24px;line-height:1.3;margin-top:44px;padding-top:20px;border-top:1px solid var(--line)}a{color:var(--accent);text-underline-offset:3px}img{display:block;width:100%;height:auto;margin:26px 0}table{border-collapse:collapse;width:100%;font-size:14px;line-height:1.45;margin:24px 0;display:block;overflow:auto}thead{background:#e9f1f6}th,td{padding:11px 12px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left;white-space:normal;min-width:100px}tbody tr:nth-child(even){background:#f7fafc}th{font-weight:650}code{font:14px/1.5 ui-monospace,monospace;background:#edf2f5;border-radius:4px;padding:2px 4px}pre{overflow:auto;background:#edf2f5;padding:18px;border-radius:9px}pre code{padding:0}li{margin:9px 0}strong{font-weight:680}@media(max-width:720px){main{margin:0;padding:26px 18px;border:0;border-radius:0}h1{font-size:32px}body{font-size:16px}}@media print{body{background:white}main{border:0;box-shadow:none;margin:0;padding:0;max-width:none}img,table{break-inside:avoid}a{color:inherit}p{orphans:3;widows:3}}
</style></head><body><main>'''+body+'</main></body></html>'
assert page.count('src="data:image/png;base64,')==5
(OUT/'report.html').write_text(page)
print(f'Built {len(report.split()):,}-word report; {len(page):,}-byte self-contained HTML.')
