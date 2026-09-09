"""Reconcile resource estimates; preserve the distinction from invoiced spend."""

import json
from pathlib import Path
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.standard_sd_search import write_json


def main():
    campaign = ROOT / "run_logs/standard_sd_search_20260907"
    log_dir = campaign / "launcher_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    for source in Path("/tmp").glob("sd_modal*.log"):
        shutil.copy2(source, log_dir / source.name)
    entries = []
    for source in campaign.rglob("run_metadata.json"):
        entries.append((str(source), json.loads(source.read_text())))
    decoder = json.JSONDecoder()
    for source in log_dir.glob("*.log"):
        raw = source.read_text()
        for match in re.finditer(r"(?m)^\{\s*$", raw):
            try:
                value, _ = decoder.raw_decode(raw[match.start():])
            except json.JSONDecodeError:
                continue
            if "elapsed_seconds" in value and "resources" in value:
                entries.append((str(source), value))
    unique = {}
    while entries:
        source, value = entries.pop()
        entries.extend((source, previous) for previous in value.get("previous_runs", []))
        if "resources" not in value or "elapsed_seconds" not in value:
            continue
        identity = (tuple(value.get("command", [])), value["elapsed_seconds"])
        resources = value["resources"]
        gpu = resources["gpu"]
        correction = None
        if gpu == "L4" and resources["cpu"] == 4 and "mxnf4_int6" in value.get("command", []):
            # The launch used SD_SEARCH_GPU=A100-80GB. Inside the remote module
            # that environment variable was absent, so old metadata defaulted
            # to L4. Later jobs query nvidia-smi instead.
            gpu = "A100-80GB (allocation inferred from recorded launcher command)"
            correction = "Corrected remote metadata default; initial INT6 sweep was launched with SD_SEARCH_GPU=A100-80GB"
        rate = 0.000694 if "A100" in gpu else 0.000222
        estimate = value["elapsed_seconds"] * (
            rate + resources["cpu"] * 0.0000131 + resources["memory_gib"] * 0.00000222)
        unique[identity] = {"source": source, "path": value.get("path"), "gpu": gpu,
            "elapsed_seconds": value["elapsed_seconds"], "estimated_resource_usd": estimate,
            "metadata_correction": correction}
    rows = sorted(unique.values(), key=lambda r: r["path"] or "")
    result = {"recorded_invocations": len(rows),
        "recorded_resource_estimate_usd": sum(row["estimated_resource_usd"] for row in rows),
        "rate_source": "https://modal.com/pricing", "rates_checked": "2026-09-07",
        "not_an_invoice": True,
        "excluded": ["Image build and startup before timed subprocess", "Incomplete/stopped INT4 sweep",
                     "Stopped sequential 8B validation", "Failed smoke attempts without retained resource records"],
        "notes": "Counts requested CPU and all allocated memory continuously; actual memory billing may be lower. "
                 "Local compiler probes and policy replay incur no Modal cost. Raw logs remain in gitignored run_logs.",
        "invocations": rows}
    write_json(ROOT / "voyager_out/standard_sd_search_20260907/spend.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "invocations"}, indent=2))


if __name__ == "__main__":
    main()
