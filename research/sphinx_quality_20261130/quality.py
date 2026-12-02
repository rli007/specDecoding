"""Join answer-text judgments to methods, and independently execute the Python cases."""
from pathlib import Path
import json
from analyze import all_data,key_for,TEST,HERE
from grade_code import grade

def group_answers(data):
    result={q:{} for q in TEST}
    for name,answer in data.items():
        q=int(name.rsplit("_",1)[1])
        k=key_for(q,answer["text"])
        result[q][k]=answer["text"]
    return result

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--blind",type=int,choices=TEST)
    args=parser.parse_args()
    data=all_data()
    groups=group_answers(data)
    if args.blind:
        for k,answer in sorted(groups[args.blind].items()):
            print(k,answer)
            if args.blind==127:
                print("Cases:",grade(answer))
    else:
        grades=json.loads((HERE/"rubric.json").read_text())
        by_mode={}
        for name,ans in data.items():
            mode,num=name.rsplit("_",1)
            q=int(num)
            mark=grades[str(q)][key_for(q,ans["text"])]
            row={"pass":mark[0],"reason":mark[1]}
            if q==127:
                row["code_check"]=grade(ans["text"])
            by_mode.setdefault(mode,{})[num]=row
        (HERE/"quality_results.json").write_text(json.dumps(by_mode,indent=2)+"\n")
        for m,qs in sorted(by_mode.items()):
            print(m,[q for q in TEST if qs[str(q)]["pass"]])
