"""Join each observed commit trace to the balanced Sphinx cost and its matched baseline."""
import json
from pathlib import Path
import hashlib
import itertools

HERE=Path(__file__).resolve().parent
def read(path):
    return json.loads(path.read_text())

protocol=read(HERE/"protocol.json")
TEST=protocol["test"]
base=read(HERE.parent/"fig2_sphinx_calibrated_20261103/runs/target_nf4_n24_bw32/summary.json")
BASE=base["extrapolated_full_model_ms"]+31.482
PATCH=read(HERE/"compile_summary.json")["latency_ms"]-base["latency_ms"]
SKIP=BASE-protocol["depth_removed"]*base["decoder_layer_ms"]
ATTENTION=BASE+protocol["removed_ffns"]*(read(HERE/"attention_only_compile.json")["latency_ms"]-base["latency_ms"])


def cost(rec, limit, patches, changed, attention=False):
    total,nrounds=0.,0
    for event in rec["trace"]:
        start,jump,*flag=event
        if start>=limit:
            break
        full=flag[0] if flag else not changed
        total+=ATTENTION if attention else BASE if full else SKIP+patches*PATCH
        nrounds+=1
    return total,nrounds


def all_data():
    depth=read(HERE/"depth_results.json")
    live=read(HERE/"live_results.json")
    attention_path=HERE/"attention_results.json"
    attention=read(attention_path) if attention_path.exists() else {}
    return dict(**{k:v for k,v in depth.items() if k!="selection" and not k.startswith("live_")},**live,
                **{k:v for k,v in attention.items() if k!="attention_selection"})


def key_for(q,answer):
    return hashlib.sha256((str(q)+answer).encode()).hexdigest()[:10]


def row(data,name):
    attention=name.startswith("attention_")
    live=name.startswith("live_") or attention
    baseline="live_original" if live else "original"
    patches=0 if "skip" in name or name==baseline else 8 if "spaced" in name else 1
    counts={"q":{},"full_answers":0,"cap_hits":0,"matched_tokens":0,"rounds":0,"ms":0.,"baseline_ms":0.,
            "all_tokens":0,"all_ms":0.,"same_text_as_baseline":0}
    for q in TEST:
        ref=data[f"{baseline}_{q}"]
        rec=data[f"{name}_{q}"]
        start=0
        for event in rec["trace"]:
            assert event[0]==start and event[1]>0
            start+=event[1]
        assert start==len(rec["tokens"])
        # Give both methods precisely the same token count on this question.
        horizon=min(protocol["matched_prefix_cap"],len(ref["tokens"]),len(rec["tokens"]))
        ms,rounds=cost(rec,horizon,patches,name!=baseline,attention)
        bms,_=cost(ref,horizon,0,False)
        ams,_=cost(rec,len(rec["tokens"]),patches,name!=baseline,attention)
        equal=rec["tokens"]==ref["tokens"]
        counts["full_answers"]+=rec["ended"]
        counts["cap_hits"]+=not rec["ended"]
        counts["matched_tokens"]+=horizon
        counts["all_tokens"]+=len(rec["tokens"])
        counts["rounds"]+=rounds
        counts["ms"]+=ms
        counts["all_ms"]+=ams
        counts["baseline_ms"]+=bms
        counts["same_text_as_baseline"]+=equal
        refseq=data[f'original_{q}']["tokens"]
        prefix=sum(1 for _ in itertools.takewhile(lambda pair:pair[0]==pair[1],zip(refseq,rec["tokens"])))
        tokens=rec["tokens"][:horizon]
        grams=list(zip(tokens,tokens[1:],tokens[2:],tokens[3:]))
        repeated=(len(grams)-len(set(grams)))/max(1,len(grams))
        counts["q"][q]={"tokens":len(rec["tokens"]), "rounds":len(rec["trace"]),"stop":rec["ended"],
                        "matched_prefix_repeated_4gram_fraction":repeated,
                        "matched_ms":ms,"matched_baseline_ms":bms,
                        "common_horizon":horizon,"matched_speedup":bms/ms,
                        "full_target_sequential_common_prefix":prefix,"id":key_for(q,rec["text"])}
    counts["matched_speedup"]=counts["baseline_ms"]/counts["ms"]
    counts["matched_tokens_s"]=counts["matched_tokens"]*1000/counts["ms"]
    counts["baseline_matched_tokens_s"]=counts["matched_tokens"]*1000/counts["baseline_ms"]
    counts["mean_repeated_4gram_fraction"]=sum(r["matched_prefix_repeated_4gram_fraction"] for r in counts["q"].values())/len(TEST)
    counts["ms_round_margin_for_20pct"]=(counts["baseline_ms"]/1.2-counts["ms"])/counts["rounds"]
    # All 5^5 ordered resamples, resampling whole prompts instead of correlated tokens.
    rows=list(counts["q"].values())
    ratios=sorted(sum(r["matched_baseline_ms"] for r in draws)/sum(r["matched_ms"] for r in draws)
                  for draws in itertools.product(rows,repeat=len(rows)))
    counts["prompt_bootstrap_95"]=[ratios[round(.025*(len(ratios)-1))],ratios[round(.975*(len(ratios)-1))]]
    if not live or attention:
        qs=[data[f"{name}_{q}"] for q in TEST]
        counts["kl"]=sum(rec["teacher_tokens"]*rec["kl"] for rec in qs)/sum(rec["teacher_tokens"] for rec in qs)
        counts["agreement"]=sum(rec["teacher_tokens"]*rec["agreement"] for rec in qs)/sum(rec["teacher_tokens"] for rec in qs)
    return counts


if __name__=="__main__":
    data=all_data()
    names=sorted({k.rsplit("_",1)[0] for k in data})
    result={name:row(data,name) for name in names}
    summary={"base_ms":BASE,"skip_ms":SKIP,"patch_ms":PATCH,"attention_ms":ATTENTION,"modes":result}
    (HERE/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    for name,r in result.items():
        print(name,round(r["matched_speedup"],3),round(r["matched_tokens_s"],2),r["matched_tokens"],r["full_answers"],
              round(r["all_ms"]/1000,2),round(r.get("kl",0),3),round(r.get("agreement",0),3))
