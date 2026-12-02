"""Aggregate paired layer interventions, branching replay, and ideal row compaction."""

from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TEST = json.loads((HERE.parent / "sphinx_quality_20261130/protocol.json").read_text())[
    "test"
]


def read(name):
    return json.loads((HERE / name).read_text())


def trajectories(data):
    rows = [data[f"trace_{q}"] for q in TEST]
    edge = np.concatenate([r["edge"] for r in rows])
    seq = np.concatenate([r["sequential"] for r in rows])
    archive = np.concatenate([r["archived"] for r in rows])
    pred = np.concatenate([r["lens"] for r in rows], axis=1)
    margin = np.concatenate([r["fixed_margin"] for r in rows], axis=1)
    matches = pred == pred[-1]
    stable = np.logical_and.accumulate(matches[::-1], axis=0)[::-1]
    by_edge = {}
    for label in ["all", "accepted", "boundary"]:
        mask = np.ones(len(edge), dtype=bool) if label == "all" else edge == label
        by_edge[label] = {
            "positions": int(mask.sum()),
            "agrees_with_final_readout": matches[:, mask].mean(1).tolist(),
            "stays_at_final_winner": stable[:, mask].mean(1).tolist(),
            "agrees_with_sequential_winner": (pred[:, mask] == seq[mask])
            .mean(1)
            .tolist(),
            "median_stable_depth": float(np.median(stable[:, mask].argmax(0) + 1)),
            "median_terminal_margin": float(np.median(margin[-1, mask])),
        }
    names = data["treatments"]
    arms = []
    for r in rows:
        for case in r["counterfactuals"]:
            arms.append((case, case["control"] == r["sequential"][case["index"]]))
    metrics = {}
    for label in [*by_edge, "control_matches_sequential"]:
        cases = [
            c
            for c, match in arms
            if label == "all"
            or label == c["kind"]
            or (label == "control_matches_sequential" and match)
        ]
        kl = np.asarray([c["kl"] for c in cases])
        flips = np.asarray([c["flips"] for c in cases], dtype=bool)
        margin_loss = np.asarray([c["margin_loss"] for c in cases])
        bands = []
        for i in range(0, 32, 4):
            parts = [
                names.index(f"{part}_{j}")
                for j in range(i, i + 4)
                for part in ("attn", "ffn")
            ]
            ix = names.index(f"band_{i}")
            bands.append(
                {
                    "first_layer": i + 1,
                    "joint_flips": int(flips[:, ix].sum()),
                    "joint_only_flips": int(
                        (flips[:, ix] & ~flips[:, parts].any(1)).sum()
                    ),
                }
            )
        metrics[label] = {
            "cases": len(cases),
            "mean_kl": dict(zip(names, kl.mean(0))),
            "flip_count": dict(zip(names, flips.sum(0).tolist())),
            "mean_abs_margin_loss": dict(zip(names, np.abs(margin_loss).mean(0))),
            "four_layer_tests": bands,
        }
    return {
        "edges": by_edge,
        "sequential_archive_matches": int((seq == archive).sum()),
        "packed_readout_sequential_matches": int((pred[-1] == seq).sum()),
        "intervention_control_sequential_matches": sum(int(match) for _, match in arms),
        "interventions": metrics,
    }


def compaction():
    import torch

    torch.set_num_threads(1)
    sys.path.insert(0, str(ROOT))
    from tools.dflash_tree_replay import best_first_tree, accepted_drafts

    archive = torch.load(
        ROOT / "run_logs/dflash_topk_sphinx_20261113/topk.pt",
        weights_only=True,
        map_location="cpu",
    )["records"]
    cost = read("cost.json")
    layers = {int(k): v for k, v in cost["layer"].items()}
    totals = {int(k): v for k, v in cost["round"].items() if int(k) in layers}
    one = json.loads(
        (
            HERE.parent
            / "fig2_sphinx_calibrated_20261103/runs/target_nf4_n1_bw32/summary.json"
        ).read_text()
    )
    layers[1] = one["decoder_layer_ms"]
    # The draft pass is fixed across all widths.
    reference = json.loads(
        (
            HERE.parent
            / "fig2_sphinx_calibrated_20261103/runs/target_nf4_n24_bw32/summary.json"
        ).read_text()
    )
    draft = totals[24] - reference["extrapolated_full_model_ms"]
    totals[1] = draft + one["extrapolated_full_model_ms"]
    widths = sorted(layers)

    def interpolate(n, table):
        return float(np.interp(n, widths, [table[x] for x in widths]))

    compact = {}
    traces = read("causal.json")
    for n in (24, 64):
        jumps = []
        exit_depths = []
        for q in TEST:
            rec = archive[q]
            scores = rec["h12"]["logprobs"].float().tolist()
            ids = rec["h12"]["ids"].tolist()
            tokens = rec["tokens"]
            j = 0
            while j < len(tokens):
                tree = best_first_tree(scores[j], n - 1)
                jump = 1 + accepted_drafts(ids[j], tree, tokens[j + 1 :])
                jumps.append(jump)
                # The root is already known. Issue the correct next token at
                # each advancing parent, including the final correction when
                # present. Grant the oracle exact prefix KV, zero backfill and
                # zero routing cost. Off-path predictions may be arbitrary.
                trace = traces[f"trace_{q}"]
                edges = range(j + 1, min(j + jump + 1, len(tokens)))
                depth = next(
                    k
                    for k, readout in enumerate(trace["lens"], 1)
                    if all(readout[t] == tokens[t] for t in edges)
                )
                exit_depths.append(depth)
                j += jump
            assert j == len(tokens)
        rates = {}
        for k in (0, 2, 4, 8, 16, 24, 32):
            # Perfectly identify the surviving path for free. Allow padding to
            # any width, including 2 if cheaper than the width-1 MVU kernel.
            latencies = {
                j: min(
                    interpolate(w, totals) + k * (layers[n] - interpolate(w, layers))
                    for w in range(j, n + 1)
                )
                for j in set(jumps)
            }
            rates[k] = 1000 * sum(jumps) / sum(latencies[j] for j in jumps)
        compact[n] = {
            "rounds": len(jumps),
            "tokens": sum(jumps),
            "committed_width_histogram": dict(Counter(jumps)),
            "committed_row_fraction": sum(jumps) / (n * len(jumps)),
            "plain_tok_s": 1000 * sum(jumps) / (len(jumps) * totals[n]),
            "oracle_shared_exit_depths": dict(Counter(exit_depths)),
            "oracle_shared_exit_mean_depth": float(np.mean(exit_depths)),
            "oracle_shared_exit_tok_s": 1000
            * sum(jumps)
            / sum(totals[n] - (32 - d) * layers[n] for d in exit_depths),
            "perfect_compaction_tok_s_by_full_width_layers": rates,
        }
    return compact


def policies(data):
    design = data["design"]
    assert list(design["test"]) == TEST
    round_cost = read("cost.json")["round"]

    def rates(split):
        rows = [data[f"policy_{q}"] for q in split]
        tokens = sum(r["tokens"] for r in rows)

        def summarize(rounds, ms):
            return {
                "rounds": rounds,
                "tokens": tokens,
                "tokens_per_round": tokens / rounds,
                "ms_per_round": ms,
                "tok_s": 1000 * tokens / (rounds * ms),
            }

        plain = {
            w: summarize(sum(r["plain"][w] for r in rows), round_cost[w])
            for w in rows[0]["plain"]
        }
        by_key = {}
        for key in rows[0]["rounds"]:
            k, m, n = key.split("_")
            ms = design["physical_round_ms"][f"{k}_{n}"]
            by_key[key] = summarize(sum(r["rounds"][key] for r in rows), ms)
        diag = {
            k: np.sum([r["on_path_next"][k] for r in rows], axis=0).tolist()
            for k in rows[0]["on_path_next"]
        }
        return {"plain": plain, "policies": by_key, "on_path_next": diag}

    val = rates(design["validation"])
    test = rates(TEST)
    eligible = [key for key in val["policies"] if not key.startswith("32_")]

    def choose(keys):
        return max(keys, key=lambda key: val["policies"][key]["tok_s"])

    choices = {
        "overall": choose(eligible),
        "target_assisted": choose([k for k in eligible if not k.startswith("0_")]),
    }
    for n in design["widths"]:
        choices[f"teacher_width{n}"] = choose(
            [
                key
                for key in val["policies"]
                if key.startswith("32_") and key.endswith(f"_{n}")
            ]
        )
    for k in design["cuts"] + [32]:
        choices[f"k{k}_width64"] = choose(
            [
                key
                for key in val["policies"]
                if key.split("_")[0] == str(k) and key.endswith("_64")
            ]
        )
    teacher_at_draft_time = {}
    for split_name, split in (("validation", val), ("test", test)):
        scenario = {}
        for n in design["widths"]:
            key = choices[f"teacher_width{n}"]
            observed = split["policies"][key]
            plain_ms = split["plain"][str(n)]["ms_per_round"]
            target = 1.2 * split["plain"]["24"]["tok_s"]
            scenario[n] = {
                "chosen_policy": key,
                "tok_s_if_teacher_free_before_verification": 1000
                * observed["tokens_per_round"]
                / plain_ms,
                "extra_ms_available_at_target_rate": 1000
                * observed["tokens_per_round"]
                / target
                - plain_ms,
            }
        teacher_at_draft_time[split_name] = scenario
    return {
        "teacher_at_draft_time": teacher_at_draft_time,
        "fit_rows": design["fit_rows"],
        "validation": val,
        "test": test,
        "validation_choices": choices,
    }


def tap_effects(data):
    design = data["design"]
    cost_table = read("cost.json")["round"]

    def rates(split):
        rows = [data[f"tap_{q}"] for q in split]
        tokens = sum(row["tokens"] for row in rows)
        out = {}
        for variant, widths in rows[0]["rounds"].items():
            out[variant] = {}
            for w in widths:
                count = sum(row["rounds"][variant][w] for row in rows)
                out[variant][w] = {
                    "rounds": count,
                    "tokens_per_round": tokens / count,
                    "tok_s": 1000 * tokens / (count * cost_table[w]),
                }
        return out

    val = rates(design["validation"])
    test = rates(design["test"])
    choices = {}
    for w in ("24", "64"):
        choices[w] = max(val, key=lambda k: val[k][w]["tok_s"])
    return {
        "depths": design["depths"],
        "validation": val,
        "test": test,
        "validation_choices": choices,
    }


def plot(summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax, bx) = plt.subplots(2, 1, figsize=(8, 6.3), layout="constrained")
    depth = np.arange(1, 33)
    for label, mark, color in [
        ("accepted", "Draft edge accepted", "#176577"),
        ("boundary", "Verifier supplied correction", "#a1431b"),
    ]:
        y = summary["edges"][label]["agrees_with_final_readout"]
        ax.plot(depth, np.array(y) * 100, marker=".", label=mark, color=color)
    ax.legend(frameon=False, loc="upper left")
    ax.set(
        ylabel="Final-token agreement (%)",
        ylim=(-3, 105),
        title="When does the final token become readable?",
    )
    colors = {"attn": "#176577", "ffn": "#b38021"}
    for part, label in [("attn", "Attention"), ("ffn", "Feed-forward")]:
        y = [
            summary["interventions"]["all"]["mean_kl"][f"{part}_{i}"] for i in range(32)
        ]
        bx.plot(depth, y, marker=".", label=label, color=colors[part])
    bx.set(
        ylabel="Mean KL (nats, log scale)",
        yscale="log",
        xlabel="Target layer (1–32)",
        title="Final-output sensitivity to halving one residual update",
    )
    bx.legend(frameon=False)
    for a in (ax, bx):
        a.grid(axis="y", alpha=0.25)
        a.set(xticks=[1, 4, 8, 12, 16, 20, 24, 28, 32], xlim=(0.7, 32.3))
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(HERE / "contributions.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    summary = {"causal": trajectories(read("causal.json")), "compaction": compaction()}
    if (HERE / "branch.json").exists():
        summary["branch"] = policies(read("branch.json"))
    if (HERE / "taps.json").exists():
        summary["taps"] = tap_effects(read("taps.json"))
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot(summary["causal"])
