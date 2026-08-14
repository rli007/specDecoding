#!/usr/bin/env python
"""Combine target-verify and Medusa-head Voyager reports without scope errors.

The target sweep compiles one decoder layer plus the target LM head because the
current full-model export is blocked. The Medusa-head sweep compiles all five
heads. Adding those raw totals directly would compare one layer of baseline
work with a full head stack. This script instead separates the decoder-layer
and LM-head intervals in each Perfetto trace, extrapolates only the layer
interval to ``--num_layers``, and labels the result as an extrapolation.

The trace split is deliberately auditable: the layer interval ends after the
final stores following the last ``model_layers_0*`` event; the next DRAM load
begins the LM-head interval. This matches the visible boundary in Perfetto.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


DEFAULT_ACCEPTANCE = "4:1.74,8:1.91,16:2.07,32:2.28,64:2.40"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target_csv", default="voyager_out/milestone1_64gbs_current/decode_sweep.csv")
    parser.add_argument(
        "--head_csv",
        action="append",
        default=None,
        help="Head CSV; repeat for split sweeps. Defaults to the three current head CSVs.",
    )
    parser.add_argument("--trace_dir", default="voyager_out/milestone1_64gbs_current")
    parser.add_argument("--acceptance", default=DEFAULT_ACCEPTANCE, help="Comma-separated N:tokens_per_step pairs.")
    parser.add_argument("--num_layers", type=int, default=32)
    parser.add_argument("--output", default="voyager_out/medusa_combined_current.csv")
    return parser.parse_args()


def read_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def trace_intervals(path: Path) -> tuple[int, int, int]:
    events = [event for event in json.loads(path.read_text())["traceEvents"] if event.get("ph") == "X"]
    total = max(int(event["ts"]) + int(event["dur"]) for event in events)
    layer_named_end = max(
        int(event["ts"]) + int(event["dur"])
        for event in events
        if str(event.get("name", "")).startswith("model_layers_0")
    )
    first_lm_compute = min(
        int(event["ts"])
        for event in events
        if str(event.get("name", "")).startswith("lm_head ")
    )

    # Include the layer's final output stores, then stop at the first LM-head
    # load. Equal timestamps are legal because resources execute in parallel.
    boundary = layer_named_end
    dram_events = sorted(
        (
            event
            for event in events
            if event.get("tid") == 2 and layer_named_end <= int(event["ts"]) < first_lm_compute
        ),
        key=lambda event: (int(event["ts"]), int(event["dur"])),
    )
    for event in dram_events:
        start = int(event["ts"])
        end = start + int(event["dur"])
        if event.get("cat") == "store" and start <= boundary:
            boundary = max(boundary, end)
            continue
        if event.get("cat") == "load" and start >= boundary:
            break

    if not (0 < boundary < total):
        raise ValueError(f"could not split decoder layer from LM head in {path}")
    return boundary, total - boundary, total


def main() -> None:
    args = parse_args()
    target_rows = {int(row["size"]): row for row in read_rows(args.target_csv)}
    head_paths = args.head_csv or [
        "voyager_out/milestone3_64gbs_current/heads_P1.csv",
        "voyager_out/milestone3_64gbs_current/heads_mid.csv",
        "voyager_out/milestone3_64gbs_current/heads_P64.csv",
    ]
    head_rows: dict[int, dict[str, str]] = {}
    for path in head_paths:
        head_rows.update({int(row["size"]): row for row in read_rows(path)})
    acceptance = {
        int(pair.split(":", 1)[0]): float(pair.split(":", 1)[1])
        for pair in args.acceptance.split(",")
        if pair.strip()
    }

    trace_dir = Path(args.trace_dir)
    baseline_layer, baseline_lm, _ = trace_intervals(trace_dir / "decode_N1.perfetto.json")
    baseline_full = args.num_layers * baseline_layer + baseline_lm
    p1_head = int(head_rows[1]["cycles"])

    combined: list[dict[str, int | float | str]] = []
    for n in sorted(acceptance):
        if n not in target_rows or n not in head_rows:
            raise KeyError(f"N={n} is missing from the target or head sweep")
        layer_cycles, lm_cycles, compiled_fragment = trace_intervals(trace_dir / f"decode_N{n}.perfetto.json")
        target_full = args.num_layers * layer_cycles + lm_cycles
        current_head = int(head_rows[n]["cycles"])
        current_total = target_full + current_head
        selected_total = target_full + p1_head
        tokens_per_step = acceptance[n]
        combined.append(
            {
                "tree_nodes": n,
                "tokens_per_step": tokens_per_step,
                "compiled_target_fragment_cycles": compiled_fragment,
                "decoder_layer_interval_cycles": layer_cycles,
                "lm_head_interval_cycles": lm_cycles,
                "target_full_extrapolated_cycles": target_full,
                "heads_current_p_equals_n_cycles": current_head,
                "heads_selected_p1_cycles": p1_head,
                "step_current_extrapolated_cycles": current_total,
                "speedup_current_extrapolated": tokens_per_step * baseline_full / current_total,
                "step_selected_p1_extrapolated_cycles": selected_total,
                "speedup_selected_p1_extrapolated": tokens_per_step * baseline_full / selected_total,
                "scope": f"{args.num_layers}x traced layer interval + traced lm_head + compiled heads",
            }
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(combined[0].keys()))
        writer.writeheader()
        writer.writerows(combined)
    print(f"baseline full-model extrapolation: {baseline_full:,} cycles ({baseline_full / 1e6:.3f} ms)")
    for row in combined:
        print(
            f"N={row['tree_nodes']:>2}: current={row['speedup_current_extrapolated']:.3f}x, "
            f"selected-P1={row['speedup_selected_p1_extrapolated']:.3f}x"
        )
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
