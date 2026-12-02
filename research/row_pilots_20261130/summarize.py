"""Join the measured pilot outcomes with the repo's balanced Sphinx cost basis."""
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
COST = HERE.parent / "fig2_sphinx_calibrated_20261103"
DRAFT_MS = 31.482


def read(path):
    return json.loads(path.read_text())


def main():
    original = read(COST / "runs/target_nf4_n24_bw32/summary.json")
    cost = {}
    for n in (2, 8, 16, 24, 32, 60, 64):
        folder = (COST / f"runs/target_nf4_n{n}_bw32" if n in (2,8,24,60)
                  else COST / f"runs_bw32/target_nf4_n{n}_r256")
        row = read(folder / "summary.json")
        cost[n] = (row["decoder_layer_ms"],row["extrapolated_full_model_ms"])

    def interpolate(n, col):
        if n in cost:
            return cost[n][col]
        lo = max(k for k in cost if k < n)
        hi = min(k for k in cost if k > n)
        return cost[lo][col] + (n-lo)/(hi-lo)*(cost[hi][col]-cost[lo][col])

    def staged_ms(n):
        # Full union once, plus the cost of reading the first 8 layers in two passes.
        return (DRAFT_MS + interpolate(n,1) + 8*(cost[24][0] +
                interpolate(n-24,0) - interpolate(n,0)))

    oracle = read(HERE / "fork_oracle.json")
    live = read(HERE / "fork_gpu.json")
    cheap = read(HERE / "cheap_fork.json")
    ffn = read(HERE / "ffn_gpu.json")
    folded = read(HERE / "folded_gpu.json")
    baseline_ms = DRAFT_MS + cost[24][1]
    tokens = sum(r["tokens"] for r in live.values())
    base_rounds = oracle["summary"]["base24"]["rounds"]
    base_rate = 1000*tokens/(base_rounds*baseline_ms)
    rows = [r[-1] for q in live.values() for r in q["round_trace"]]
    for q,row in live.items():
        trace = row["round_trace"]
        assert trace[0][0] == 0 and trace[-1][0]+trace[-1][2] == row["tokens"]
        assert all(r[0]+r[2]==s[0] for r,s in zip(trace,trace[1:]))
        assert all(24<=r[-1]<=64 and r[1]<=r[2] for r in trace)
    summary = {"baseline":{"rounds":base_rounds, "tokens":tokens, "round_ms":baseline_ms,
                           "tokens_s":base_rate, "target_20pct_tokens_s":1.2*base_rate},
               "fork":{"rounds":len(rows),"tokens_round":tokens/len(rows),
                       "mean_rows":sum(rows)/len(rows),"observed_row_range":[min(rows),max(rows)],
                       "zero_added_cost_vs_base":base_rounds/len(rows),
                       "dynamic_staged_round_ms_excluding_proposal":sum(map(staged_ms,rows))/len(rows),
                       "dynamic_staged_tokens_s_excluding_proposal":1000*tokens/sum(map(staged_ms,rows)),
                       "fixed64_staged_ms_excluding_proposal":staged_ms(64),
                       "fixed64_tokens_needed":1.2*base_rate*staged_ms(64)/1000,
                       "cheap_rounds":{k:sum(r[k] for r in cheap["questions"].values())
                                       for k in next(iter(cheap["questions"].values()))}},
               "ffn":{}, "bf16_gpu_median_mlp_ms":{}}

    for mode in ("original","half","paired"):
        summary["bf16_gpu_median_mlp_ms"][mode] = median(row[mode] for row in ffn["gpu_mlp_ms"].values())
        metrics = ffn["per_question"]
        summary["ffn"][mode+"_32"]={
            k:sum(r["teacher_tokens"]*r["metrics"][mode][k] for r in metrics.values())/tokens
            for k in ("agreement_with_full","agreement_with_sequential","teacher_kl","reference_nll")}
    for mode in ("half","paired"):
        one = read(HERE / f"{mode}24_summary.json")
        delta = one["latency_ms"]-original["latency_ms"]
        def price(layers):
            return baseline_ms+layers*delta
        summary["ffn"][mode+"_32"].update(round_ms=price(32),equal_yield_speedup=baseline_ms/price(32))
        data = [row[mode] for row in folded["questions"].values()]
        assert len(data)==5 and sum(r["teacher_tokens"] for r in data)==tokens
        rounds = sum(r["replay_rounds"] for r in data)
        output = sum(r["output_tokens"] for r in data)
        rate = 1000*output/(rounds*price(26))
        summary["ffn"][mode+"_26"]={
            **{k:sum(r["teacher_tokens"]*r[k] for r in data)/tokens for k in ("agreement","teacher_kl","reference_nll")},
            "round_ms":price(26),"equal_yield_speedup":baseline_ms/price(26),"rounds":rounds,
            "output_tokens":output,"tokens_round":output/rounds,"tokens_s":rate,"throughput_vs_base":rate/base_rate,
            "seconds_for_capped_outputs":rounds*price(26)/1000,
            "finished_within_cap":sum(r["ended"] for r in data)}
    (HERE/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
