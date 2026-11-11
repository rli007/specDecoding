"""Write the tree-shape lists and question sets for the typical-acceptance sweep.

    python -B research/fig2_sphinx_calibrated_20261103/acceptance_runs/make_typical_sweep.py

Shapes are (nodes N incl. root, depth D, top-K); a shape is feasible only if
N-1 fits the drafter's candidate pool, K + D*K*K (``validate_config`` in
tools/eagle3_search.py aborts a whole stage on one infeasible shape).  N stays
on compiled target sizes (8 for chains, 16, 32, 64, 96, 128) so pricing needs
no interpolation across the knee.  Three typical stages of similar GPU cost
plus one greedy control stage.  Questions: MT-Bench first turns, six per
category for the screen (48), the other four per category held out (32).
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from tools.eagle3_search import validate_config  # noqa: E402  (stdlib-only at import time)


def shape(n, d, k, spine=False):
    c = {"name": f"N{n}_D{d}_K{k}" + ("_spine" if spine else ""), "nodes": n, "depth": d, "width": k}
    if spine:
        c["spine"] = True
    return c


stage1 = [shape(64, d, k) for k in (10, 6) for d in (5, 7, 9, 11)] + [shape(96, 7, 10), shape(96, 9, 10), shape(128, 9, 10)]
stage2 = ([shape(64, d, 4) for d in (5, 7, 9, 11)] + [shape(64, 9, 3), shape(64, 11, 3)]
          + [shape(64, 9, 10, True), shape(64, 11, 4, True), shape(32, 9, 6, True)]
          + [shape(32, d, 10) for d in (5, 7, 9)] + [shape(8, 6, 1), shape(10, 8, 1), shape(12, 10, 1)])
stage3 = ([shape(32, d, k) for k in (6, 4, 3) for d in (7, 9, 11)] + [shape(32, 9, 2), shape(32, 11, 2)]
          + [shape(16, d, k) for k in (4, 3, 2) for d in (7, 9, 11)] + [shape(16, 5, 4)])
greedy = [shape(64, 5, 10), shape(64, 7, 10), shape(64, 9, 10), shape(32, 5, 10), shape(32, 7, 6), shape(16, 5, 4)]
stages = {"typsweep_1": stage1, "typsweep_2": stage2, "typsweep_3": stage3, "typsweep_greedy": greedy}
names = set()
for stage, shapes in stages.items():
    for c in shapes:
        validate_config(c)
        assert stage == "typsweep_greedy" or c["name"] not in names, c["name"]
        names.add(c["name"])
    (HERE / f"configs_{stage}.json").write_text(json.dumps(shapes, indent=1) + "\n")
    print(stage, len(shapes), "shapes")
(HERE / "configs_typsweep_all.json").write_text(json.dumps(stage1 + stage2 + stage3, indent=1) + "\n")
screen = [c * 10 + i for c in range(8, 16) for i in range(1, 7)]
heldout = [c * 10 + i for c in range(8, 16) for i in range(7, 11)]
(HERE / "questions_typsweep.json").write_text(json.dumps({"screen": screen, "heldout": heldout}) + "\n")
print("screen", len(screen), "held-out", len(heldout), "typical shapes", len(stage1 + stage2 + stage3))
