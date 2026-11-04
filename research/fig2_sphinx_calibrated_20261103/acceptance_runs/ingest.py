"""Turn downloaded EAGLE-3 search stages into an acceptance table.

    python -B research/fig2_sphinx_calibrated_20261103/acceptance_runs/ingest.py \
        --stages run_logs/eagle3_search_20261103/ckpt16_* \
        --out research/fig2_sphinx_calibrated_20261103/acceptance_checkpoints.csv

Each stage directory holds ``N<k>_D<d>_K<w>.json`` files written by
``tools/eagle3_search.py`` (one per tree config, all questions inside) plus
``run_metadata.json``.  One CSV row per (stage, config), in the
``acceptance.csv`` schema analyze.py reads; a second CSV breaks every row
down by MT-Bench category.  ``tokens_per_round`` is output tokens per round
(root included); ``drafts_per_round`` excludes the root.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

# eagle3_search --precision -> acceptance_precision label analyze.py matches
# against its cost-side precision names (``<p>_oracle`` for quantized targets).
LABELS = {"bf16": "bf16", "sphinx_mixed": "nf4_oracle", "mxint8_pot": "int8_oracle",
          "mxfp8_pot": "fp8_oracle", "mxfp4_pot": "fp4_oracle", "nvfp4": "nvfp4_oracle"}
FIELDS = ["method", "N", "depth", "width", "acceptance_precision", "drafts_per_round",
          "tokens_per_round", "rounds", "source", "note"]


def summarize(records):
    rounds = sum(len(r["steps"]) for r in records)
    tokens = sum(len(r["tokens"]) for r in records)
    zero = sum(1 for r in records for s in r["steps"] if s["appended"] == 1)
    return rounds, tokens, zero


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stages", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    own = p.parse_args()
    rows, by_cat = [], []
    for stage in sorted(own.stages):
        meta = json.loads((stage / "run_metadata.json").read_text()) if (stage / "run_metadata.json").exists() else {}
        for f in sorted(stage.glob("N*_D*_K*.json")):
            d = json.loads(f.read_text())
            if d.get("status") != "complete":
                continue
            cfg, recs = d["config"], d["records"]
            label = LABELS[d["precision"]]
            rounds, tokens, zero = summarize(recs)
            qids = sorted(r["question_id"] for r in recs)
            note = (f"A100 oracle replay ({d['precision']}; target + drafter quantized alike unless bf16); "
                    f"{len(qids)} MT-Bench first-turn q ({qids[0]}..{qids[-1]}), {d['max_tokens']}-token cap, "
                    f"{tokens} tokens, zero-accept rounds {100 * zero / rounds:.1f}%; "
                    f"greedy_equal {sum(r['greedy_equal'] for r in recs)}/{len(recs)}; "
                    f"gpu {meta.get('gpu', '?')}, {meta.get('elapsed_seconds', 0):.0f} s")
            rows.append({"method": "eagle3", "N": cfg["nodes"], "depth": cfg["depth"], "width": cfg["width"],
                         "acceptance_precision": label, "drafts_per_round": round(tokens / rounds - 1, 4),
                         "tokens_per_round": round(tokens / rounds, 4), "rounds": rounds,
                         "source": str(f), "note": note})
            cats = defaultdict(list)
            for r in recs:
                cats[r["category"]].append(r)
            for cat, rs in sorted(cats.items()):
                cr, ct, cz = summarize(rs)
                by_cat.append({"acceptance_precision": label, "N": cfg["nodes"], "depth": cfg["depth"],
                               "width": cfg["width"], "category": cat, "questions": len(rs), "rounds": cr,
                               "tokens": ct, "tokens_per_round": round(ct / cr, 4),
                               "zero_accept_pct": round(100 * cz / cr, 2)})
    own.out.parent.mkdir(parents=True, exist_ok=True)
    with own.out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    cat_path = own.out.with_name(own.out.stem + "_by_category.csv")
    with cat_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(by_cat[0].keys()) if by_cat else ["empty"])
        w.writeheader()
        w.writerows(by_cat)
    print(f"{len(rows)} rows -> {own.out}; {len(by_cat)} category rows -> {cat_path}")
    for r in rows:
        print(f"  {r['acceptance_precision']:>13} N={r['N']:>3} tokens/round {r['tokens_per_round']:.3f} rounds {r['rounds']}")


if __name__ == "__main__":
    main()
