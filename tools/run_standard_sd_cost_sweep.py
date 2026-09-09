"""Run resumable, sequential local compiler probes for the standard-SD search."""

import argparse
from pathlib import Path
import subprocess
import sys

MODELS = {
    "amd135": "amd/AMD-Llama-135m", "llama1b": "meta-llama/Llama-3.2-1B",
    "llama2": "meta-llama/Llama-2-7b-hf", "llama31": "meta-llama/Meta-Llama-3.1-8B",
    "jack68": "JackFram/llama-68m", "jack160": "JackFram/llama-160m",
    "qwama": "turboderp/Qwama-0.5B-Instruct",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--qconfig", default="mxnf4_attn_head_int6")
    parser.add_argument("--widths", default=None)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--output-root", type=Path, default=Path("voyager_out/standard_sd_search_20260907/costs"))
    args = parser.parse_args()
    failures = []
    for key in args.models.split(","):
        widths = [int(s) for s in args.widths.split(",")] if args.widths else (
            (1, 2, 5, 9, 13, 17, 25, 33) if key in ("llama2", "llama31") else (1, 2))
        for width in widths:
            output = args.output_root / key / f"N{width}"
            if (output / "summary.json").exists():
                print("REUSE", key, width, flush=True)
                continue
            output.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, "tools/profile_standard_sd_cost.py", "--model", MODELS[key],
                   "--tokens", str(width), "--qconfig", args.qconfig, "--layers", str(args.layers),
                   "--context", str(args.context), "--output", str(output)]
            if key == "llama2":
                # The full 7B checkpoint is cached on Modal, not locally.
                # Dense NF4 schedule shapes do not require its exact weights.
                cmd.append("--random-weights")
            print("START", key, width, flush=True)
            with (output / "compile.log").open("w") as log:
                result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
            print("DONE", key, width, "exit", result.returncode, flush=True)
            if result.returncode:
                failures.append((key, width))
                print((output / "compile.log").read_text()[-3000:], flush=True)
    print("FAILURES", failures, flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
