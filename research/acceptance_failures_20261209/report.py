#!/usr/bin/env python3
"""Builds report.html from classify.json, predict.json, extra.json and checker.json.  python research/acceptance_failures_20261209/report.py"""
import html, json
from pathlib import Path
H = Path(__file__).resolve().parent
C, P, E, K = (json.loads((H/f'{n}.json').read_text()) for n in ('classify', 'predict', 'extra', 'checker'))
B, Q = C['bf16'], C['nf4']
L = {'rank 1': 'Right word was its 1st choice, but untried', 'rank 2-3': 'Right word was its 2nd or 3rd choice', 'rank 4-10': 'Right word was 4th to 10th', 'rank 11-32': 'Right word was 11th to 32nd', 'not listed': 'Right word not in its top 32'}
bands = P['flip_pct_by_margin']
safe = [v for k, v in bands.items() if k in ('2 to 4', 'over 4')]
report = {'words_with_margin_over_2_pct': round(sum(v['words_pct'] for v in safe), 1), 'flip_pct_with_margin_over_2': round(sum(v['words']*v['flip_pct'] for v in safe)/sum(v['words'] for v in safe), 2),
          'original_failures_outside_top3_pct': round(100*sum(B['failures_per_100_words'][c] for c in ('rank 4-10', 'rank 11-32', 'not listed'))/B['all_failures_per_100_words'], 1),
          'extra_failures_from_two_hardest_pct': round(100*sum(C['four_bit_minus_original_failures_per_100_words'][c]['diff'] for c in ('rank 11-32', 'not listed'))/C['four_bit_minus_original_failures_per_100_words']['all']['diff'], 0)}
(H/'report.json').write_text(json.dumps(report, indent=1) + '\n')
esc = html.escape


def hbars(rows, unit='', series=('Original', '4-bit'), top=None):
    two = len(rows[0][1]) == 2
    top = top or max(max(v) for _, v, *_ in rows)
    bh, gap, lh = (15, 2, 18) if two else (20, 2, 18)
    rh = lh + len(rows[0][1])*(bh + gap) + 12
    out, y = [], 4
    for lab, vals, *cls in rows:
        out.append(f'<text x="0" y="{y + 12}" class="lab">{esc(lab)}</text>')
        for i, v in enumerate(vals):
            w, yy = max(2, 560*v/top), y + lh + i*(bh + gap)
            r = min(4, w/2)
            c = cls[0] if cls else f's{i + 1}'
            tip = f'{lab}, {series[i]}: {v:g}{unit}' if two else f'{lab}: {v:g}{unit}'
            out.append(f'<path class="{c} m" data-tip="{esc(tip)}" d="M0 {yy}H{w - r:.1f}q{r} 0 {r} {r}V{yy + bh - r}q0 {r} -{r} {r}H0Z"/><text x="{w + 7:.1f}" y="{yy + bh - 3.5}" class="val">{v:.1f}{unit}</text>')
        y += rh
    return f'<svg viewBox="0 0 640 {y}" role="img">{"".join(out)}</svg>'


def cols(cats, series, names, ymax, step, unit='%', sub=None, label=False, xlab='', first=1):
    n, k, W, x0, hgt = len(cats), len(series), 600, 34, 190
    slot, out = W/n, []
    bw = min(24, (slot - 8)/k - 2)
    for t in range(0, ymax + 1, step):
        yy = 12 + hgt*(1 - t/ymax)
        out.append(f'<line x1="{x0}" x2="{x0 + W}" y1="{yy:.1f}" y2="{yy:.1f}" class="grid"/><text x="{x0 - 6}" y="{yy + 4:.1f}" class="ax" text-anchor="end">{t}{unit}</text>')
    for i, c in enumerate(cats):
        cx = x0 + slot*(i + .5)
        for s, vals in enumerate(series):
            v, x = vals[i], cx + (s - k/2)*(bw + 2) + 1
            hh = max(1, hgt*v/ymax)
            r, yy = min(4, hh/2, bw/2), 12 + hgt - hh
            out.append(f'<path class="s{s + first} m" data-tip="{esc(f"{c}, {names[s]}: {v:g}{unit}" if k > 1 else f"{c}: {v:g}{unit}")}" d="M{x:.1f} {12 + hgt}V{yy + r:.1f}q0 -{r} {r} -{r}H{x + bw - r:.1f}q{r} 0 {r} {r}V{12 + hgt}Z"/>')
            if label:
                out.append(f'<text x="{cx:.1f}" y="{yy - 5:.1f}" class="val" text-anchor="middle">{f"{v:.0f}" if v >= 1 else f"{v:g}"}{unit}</text>')
        out.append(f'<text x="{cx:.1f}" y="{hgt + 30}" class="ax" text-anchor="middle">{esc(c)}</text>')
        if sub:
            out.append(f'<text x="{cx:.1f}" y="{hgt + 47}" class="ax2" text-anchor="middle">{esc(sub[i])}</text>')
    y = hgt + (66 if sub else 49)
    out.append(f'<text x="{x0 + W/2}" y="{y}" class="ax2" text-anchor="middle">{esc(xlab)}</text>')
    return f'<svg viewBox="0 0 640 {y + 8}" role="img">{"".join(out)}</svg>'


def table(head, rows):
    return '<div class="scroll"><table><thead><tr>' + ''.join(f'<th>{h}</th>' for h in head) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join(f'<td>{c}</td>' for c in r) + '</tr>' for r in rows) + '</tbody></table></div>'


LEG = '<div class="leg"><span><i class="b1"></i>Original model (BF16)</span><span><i class="b2"></i>4-bit model</span></div>'
D = C['four_bit_minus_original_failures_per_100_words']
kinds = sorted(B['fail_rate_by_kind_pct'], key=lambda k: -B['fail_rate_by_kind_pct'][k])
hist = [[p['accepted_histogram_pct'][str(i)] for i in range(13)] for p in (B, Q)]
FP, NX, CO = P['flip_prediction'], E['words_kept_next_round'], P['drafter_confidence']
A = K['arms']
fig = lambda title, body, note='': f'<figure><figcaption>{title}</figcaption>{body}{f"<p class=note>{note}</p>" if note else ""}</figure>'
doc = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Why guesses fail, with and without 4-bit</title><style>
:root{{color-scheme:light dark;--bg:#fff;--ink:#191919;--ink2:#666;--line:#e4e4e4;--s1:#257de0;--s2:#f47230;--s3:#00b894;--gray:#b9b9b9;--soft:#f5f6f7}}
@media(prefers-color-scheme:dark){{:root{{--bg:#191919;--ink:#efefef;--ink2:#9c9c9c;--line:#383838;--s1:#338ced;--s2:#e76624;--s3:#00a888;--gray:#6b6b6b;--soft:#232323}}}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.6 system-ui,-apple-system,sans-serif}}main{{max-width:720px;margin:0 auto;padding:40px 20px 80px}}
h1{{font-size:30px;line-height:1.2;margin:0 0 6px;text-wrap:balance}}h2{{font-size:21px;margin:48px 0 8px}}p{{margin:10px 0}}.sub{{color:var(--ink2);margin:0 0 24px}}
.key{{background:var(--soft);border-radius:10px;padding:14px 20px;margin:20px 0}}.key ul{{margin:0;padding-left:20px}}.key li{{margin:6px 0}}
figure{{margin:22px 0;padding:16px 0 4px;border-top:1px solid var(--line)}}figcaption{{font-weight:600;margin-bottom:8px}}svg{{width:100%;height:auto;display:block}}
.s1,.b1{{fill:var(--s1);background:var(--s1)}}.s2,.b2{{fill:var(--s2);background:var(--s2)}}.s3{{fill:var(--s3)}}.g{{fill:var(--gray)}}.m:hover{{opacity:.8}}
.lab{{font:13.5px system-ui;fill:var(--ink)}}.val{{font:600 12.5px system-ui;fill:var(--ink)}}.ax,.ax2{{font:12px system-ui;fill:var(--ink2)}}.grid{{stroke:var(--line);stroke-width:1}}
.leg{{display:flex;gap:18px;font-size:13.5px;color:var(--ink2);margin:0 0 10px;flex-wrap:wrap}}.leg i{{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px}}
.note{{font-size:13.5px;color:var(--ink2);margin:6px 0 10px}}table{{border-collapse:collapse;width:100%;font-size:14.5px}}th,td{{text-align:left;padding:8px 10px 8px 0;border-bottom:1px solid var(--line);vertical-align:top}}th{{font-size:13px;color:var(--ink2);font-weight:600}}.scroll{{overflow-x:auto}}
details{{margin:8px 0 0;font-size:14px}}summary{{cursor:pointer;color:var(--ink2)}}#t{{position:fixed;pointer-events:none;background:var(--ink);color:var(--bg);font-size:13px;padding:5px 9px;border-radius:6px;opacity:0;max-width:280px}}
</style></head><body><main>
<h1>Why guesses fail, with and without 4-bit</h1>
<p class="sub">Llama-3.1-8B with the DFlash drafter, 24 guesses per round. From saved runs on 80 prompts; December 9, 2026.</p>
<div class="key"><ul>
<li><b>4-bit doesn't create new kinds of failure.</b> The same five happen in nearly the same proportions: {B["all_failures_per_100_words"]:.1f} per 100 words on the original model, {Q["all_failures_per_100_words"]:.1f} on the 4-bit one.</li>
<li><b>You can predict where 4-bit changes a word.</b> It changes about 1 in 10. Flagging the fifth of words where it is least sure catches {FP["4-bit margin only"]["caught_pct_flagging_20"]:.0f}% of those changes.</li>
<li><b>Predicting it is not enough to gain speed.</b> It only pays if 4-bit also makes fewer changes. With 6-bit inputs, getting the original model's exact words becomes an estimated {A["T1_tree"]["gain_pct"]:.0f}% faster.</li></ul></div>

<h2>1. Why does a guess fail?</h2>
<p>Each round, the drafter guesses a tree of next words and the model keeps them until the first wrong one. For every stop, I looked up where the right word was in the drafter's own ranking.</p>
{fig("Failures per 100 words, by where the right word was in the drafter's ranking", LEG + hbars([(L[c], (B["failures_per_100_words"][c], Q["failures_per_100_words"][c])) for c in L]))}
{table(["Failure", "What happened", "What would fix it"], [
 ["1st choice, untried", "It knew the word but had no rows left to try it there", "More rows"],
 ["2nd to 3rd choice", "It guessed a close alternative", "More rows, or better picking"],
 ["4th to 10th choice", "The word was on its list, well down", "Better picking (path scoring)"],
 ["11th to 32nd choice", "It barely considered the word", "A better drafter"],
 ["Not in its top 32", "It missed the word entirely", "A better drafter"]])}
<p>On the original model, {report["original_failures_outside_top3_pct"]:.0f}% of failures are in the bottom three groups, where the right word wasn't near the top. That is why simply adding rows helps so little.</p>

<h2>2. How long do guesses last?</h2>
{fig("Words kept per round, share of rounds", LEG + cols([str(i + 1) for i in range(13)], hist, ("Original", "4-bit"), 25, 5, xlab="words kept in the round (the last one always comes from the model itself)"), f"Average: {B['tokens_per_round']:.2f} words on the original model, {Q['tokens_per_round']:.2f} on the 4-bit one.")}
<p>The first guess fails only {B["fail_rate_by_slot_pct"]["1"]:.0f}% of the time on the original model ({Q["fail_rate_by_slot_pct"]["1"]:.0f}% on 4-bit), but by the fourth it is {B["fail_rate_by_slot_pct"]["4"]:.0f}% ({Q["fail_rate_by_slot_pct"]["4"]:.0f}%). Guesses go stale quickly.</p>

<h2>3. Which words are hard?</h2>
{fig("Chance of failing, by kind of word", LEG + hbars([("Other word (mostly content words)" if k == "other word" else k[0].upper() + k[1:], (B["fail_rate_by_kind_pct"][k], Q["fail_rate_by_kind_pct"][k])) for k in kinds], "%"))}
<p>Content words and sentence openings are hardest, probably because the writing could go several ways there. Punctuation is easiest. The order is the same for both models.</p>

<h2>4. What does 4-bit change?</h2>
<p>It adds about {D["all"]["diff"]:.1f} failure per 100 words (95% range {D["all"]["lo95"]:.1f} to {D["all"]["hi95"]:.1f}). About {report["extra_failures_from_two_hardest_pct"]:.0f}% of that net increase is in the two hardest groups, the words the drafter barely considered or missed.</p>
<p>The likely reason: the drafter learned from the original model, and 4-bit changes the model's word {P["flip_pct"]:.0f}% of the time. I call that a <b>flip</b>. A flip isn't always a mistake, since the new word can be just as good, and I didn't measure answer quality here. {P["failures_at_flips_pct"]:.0f}% of 4-bit failures land on a flipped word. Flips rarely come in a row: right after a flip, the next word flips {P["flip_right_after_a_flip_pct"]:.0f}% of the time.</p>

<h2>5. Can we predict failures?</h2>
<h3>Predicting flips: yes</h3>
<p>The best signal is free. It's the 4-bit model's <b>margin</b>: how far its top word is ahead of its second.</p>
{fig("Chance that 4-bit changed the word, by its margin", cols(list(bands), [[v["flip_pct"] for v in bands.values()]], ("4-bit",), 60, 20, sub=[f"{v['words_pct']:.0f}% of words" for v in bands.values()], label=True, first=2, xlab="margin between its 1st and 2nd choice (logits)"), "48 prompts, 6,844 words.")}
<p>When the margin is above 2, which is {report["words_with_margin_over_2_pct"]:.0f}% of words, only {report["flip_pct_with_margin_over_2"]}% flip. So about two-thirds of words are almost always safe.</p>
{table(["Signal", "Flips caught by flagging 10% of words", "20%", "30%"], [[n, *(f"{FP[k][f'caught_pct_flagging_{x}']:.0f}%" for x in (10, 20, 30))] for n, k in (("4-bit model's margin", "4-bit margin only"), ("Drafter's confidence (known earlier)", "drafter only (before the 4-bit model runs)"), ("Both together", "margin and drafter"))])}
<h3>Predicting failed guesses: yes</h3>
<p>When the drafter is over 90% confident its top guess is right {CO["bf16"]["by_confidence"]["90 to 100"]["right_pct"]:.0f}% of the time, and when it is under 10% confident, {CO["bf16"]["by_confidence"]["0 to 10"]["right_pct"]:.0f}%. On the 4-bit model those are {CO["nf4"]["by_confidence"]["90 to 100"]["right_pct"]:.0f}% and {CO["nf4"]["by_confidence"]["0 to 10"]["right_pct"]:.0f}%, so its confidence can still be trusted.</p>
<h3>What recovers?</h3>
<p>After an "untried 1st choice" failure, the next round keeps {NX["nf4"]["rank 1"]} words on the 4-bit model. After a word it missed entirely, it keeps {NX["nf4"]["not listed"]}. Hard stretches tend to stay hard.</p>

<h2>6. Does predicting it help?</h2>
<p><b>Sizing each tree by the drafter's confidence: no.</b> It changed speed by {P["tree_by_confidence"]["tree sized by confidence"]["gain_pct"]}%.</p>
<p><b>Letting the original model check only when risk is high: it depends on 4-bit quality.</b> The 4-bit model writes ahead, then the original checks once the risk builds up and fixes the first flip. The output would be exactly the original model's.</p>
{fig("Words per second (modelled), 32 GB/s", hbars([("Original model with DFlash, today's best for exact output", (K["rival_tokens_per_s"],), "g"), ("4-bit writes, original checks", (A["T0_tree"]["tokens_per_s"],), "s3"), ("The same, with 6-bit inputs (fewer flips)", (A["T1_tree"]["tokens_per_s"],), "s3"), ("4-bit alone, different words", (K["four_bit_alone_tokens_per_s"]["T0"],), "g")]), f"Change against the top bar: {A['T0_tree']['gain_pct']:+.1f}% ({A['T0_tree']['lo95']:+.1f} to {A['T0_tree']['hi95']:+.1f}) and {A['T1_tree']['gain_pct']:+.1f}% ({A['T1_tree']['lo95']:+.1f} to {A['T1_tree']['hi95']:+.1f}). A replay, not a working decoder.")}
<p>6-bit inputs cut flips from {E["checker_by_target"]["T0_48_prompts"]["flip_pct"]}% to {E["checker_by_target"]["T1_48_prompts"]["flip_pct"]}% of words, and add only 0.4 ms to a 163 ms pass.</p>

<h2>7. The research direction</h2>
<p><b>Treat the flip rate as a speed number, not just an accuracy number.</b> Quantization is usually tuned for accuracy. Here, every flip avoided also lets the original model check less often. So the question becomes: <i>which 4-bit recipe gives the fewest flips per millisecond?</i></p>
<p>Two cautions before building on it:</p>
<ul><li><b>It's fragile.</b> If the 4-bit model flips 2 points more often on the corrected text, the {A["T1_tree"]["gain_pct"]:.0f}% gain falls to {K["T1_tree_if_2_points_more_flips_gain_pct"]:.0f}%. That is the first thing to measure, and it's cheap: roughly $1 of GPU time by my estimate.</li>
<li><b>Parts of it are published.</b> ML-SpecQD already uses a 4-bit copy as a middle step, and TriSpec already decides when to check from the margin. The new part would be choosing the quantization by its flips.</li></ul>
<p>It also needs memory for both models, and at 64 GB/s a simpler version of the checker lost to the original model's own decoder.</p>

<h2>How this was measured</h2>
<p class="note">Saved DFlash word lists for both models, replayed against each model's own answer: 80 MT-Bench first turns, up to 160 tokens each, about 11,500 words per model. "Word" means token. Sections 4 to 6 use the 48 prompts where flips were recorded on the 4-bit model's own text. The two models wrote different answers to the same prompts, so differences include that. Speeds are modelled for Sphinx (NF4 and BF16, 32 GB/s, Voyager db08440). The checker was designed after seeing the data; its settings were picked on held-out prompts. Its gains assume the rival decoder gets the same 4-bit drafter at no cost in guesses.</p>
<details><summary>All numbers</summary>{table(["Failures per 100 words", "Original", "4-bit", "Difference (95% range)"], [[L[c], B["failures_per_100_words"][c], Q["failures_per_100_words"][c], f"{D[c]['diff']:+.2f} ({D[c]['lo95']:+.2f} to {D[c]['hi95']:+.2f})"] for c in L] + [["<b>All</b>", B["all_failures_per_100_words"], Q["all_failures_per_100_words"], f"{D['all']['diff']:+.2f} ({D['all']['lo95']:+.2f} to {D['all']['hi95']:+.2f})"]])}
{table(["Words kept", "Original, % of rounds", "4-bit, % of rounds"], [[i + 1, hist[0][i], hist[1][i]] for i in range(13)])}</details>
</main><div id="t"></div><script>const t=document.getElementById('t');document.querySelectorAll('.m').forEach(m=>{{m.addEventListener('mousemove',e=>{{t.textContent=m.dataset.tip;t.style.opacity=1;t.style.left=Math.min(e.clientX+12,innerWidth-290)+'px';t.style.top=e.clientY+14+'px'}});m.addEventListener('mouseleave',()=>t.style.opacity=0)}})</script></body></html>'''
(H/'report.html').write_text(doc)
print(json.dumps(report))
