"""Perfect-information request routing among observed live policies on a shared horizon."""
import json
from analyze import HERE, TEST, all_data, cost, read

if __name__=="__main__":
    records=all_data()
    grades=read(HERE/"quality_results.json")
    names=[n for n in grades if n.startswith(("live_","attention_"))]
    out={"questions":{}}
    old,new=0.,0.
    for q in TEST:
        qid=str(q)
        base="live_original"
        by_mode={m:records[f"{m}_{q}"] for m in names}
        horizon=min([160]+[len(r["tokens"]) for r in by_mode.values()])
        # Keep the original when even it misses the question rubric; a broken
        # substitute cannot earn speed by inheriting an existing rubric failure.
        valid=[m for m in names if grades[base][qid]["pass"] and grades[m][qid]["pass"]]
        eligible=set(valid+[base])
        ms={m:cost(by_mode[m],horizon,8 if "spaced" in m else 1,m!=base,m.startswith("attention_"))[0] for m in eligible}
        chosen=min(sorted(eligible,key=lambda m:m!=base),key=ms.get)
        old+=ms[base]
        new+=ms[chosen]
        out["questions"][qid]={"horizon":horizon,"mode":chosen,"eligible":sorted(eligible),
                                "reference_ms":ms[base],"routed_ms":ms[chosen]}
    out["reference_ms"]=old
    out["routed_ms"]=new
    out["oracle_speedup"]=old/new
    (HERE/"routing_bound.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out)
