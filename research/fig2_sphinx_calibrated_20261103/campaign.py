"""Run the Figure 2 / Figure 1 compile matrix on one compiler checkout.

Each job is one subprocess (``profile_target.py`` or
``profile_eagle3_drafter.py``) with its own ``runs/<name>/`` directory and
log.  A job whose ``summary.json`` says ``complete`` is skipped, so the
campaign is resumable; a failing job is recorded in ``campaign.json`` and the
run continues (optional precisions are expected to fail in the tiler).

Stages (``--stage``):
  smoke      target nf4 N in {1, 2}            ~2 compiles, proves the API port
  core       fig2 for bf16 + nf4               the paper lines
  optional   fig2 for int8, w4a16, nvfp4       SpecMQuant analogs; may fail
  bandwidth  bf16 + nf4 at 32/128/256 GB/s     DRAM-vs-ingest discriminator
  drafter    EAGLE-3 frontier/carry + 1B draft needed for panel (c) / Figure 1
  layers2    nf4 N in {1, 24} with 2 layers    extrapolation cross-check
  checkpoints all 5 precisions at N in {32,64,96,128,160}  acceptance checkpoints (16 and 60 exist)
  checkpoints_r256  all 5 precisions at N in {1,16,32,64,96,128,160} with a 256-slot KIVI
             residual chunk (``--residual_length 256``): the upstream decode graph
             refuses a step that crosses a residual chunk, so N=160 needs it;
             runs are named ``*_r256`` and analyze.py selects them with
             ``--residual-length 256``
  drafter_optional  EAGLE-3 frontier(10) + carry(4) for int8 / w4a16 / nvfp4, so those
             lines stop borrowing the nf4 drafter cost
  isoarea    quantized lines on a precision-scaled array (iso-area: 2x MACs per
             halving of the wider multiplier operand, columns grown, MVU lanes
             scaled, feed bytes/cycle unchanged): int8 64x128, nf4 64x128 and
             64x256 (INT6 sits between), nvfp4 64x256; N in RESIDUAL_N; names
             ``*_r256_c<cols>``.  bf16 / w4a16 keep the 64x64 runs.
  isoarea_feed  same, plus the weight feed scaled by the same factor (bank port
             bytes/cycle and array fill rows/cycle, env
             VOYAGER_SA_FILL_ROWS_PER_CYCLE in the patched compiler); ``*f``.
  dflash     DFlash drafter pass (complete drafter + shared lm_head + log-softmax):
             block (root + draft slots) in DFLASH_BLOCKS with carry 5 for bf16 + nf4,
             int8 at block 13, and carry 1 / 13 at block 13; names
             ``dflash_block_<p>_b<block>_c<carry>``.  Run once per basis
             (``--runs-dir runs_bw32 --bandwidth 32`` for 32 GB/s).
  all        core optional bandwidth drafter layers2

Order inside a stage is N-major so the interesting N=1 -> N=2 step lands
first.  Every job logs to ``runs/<name>/log.txt``.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"

FIG2_N = [1, 2, 4, 8, 16, 24, 30, 40, 50, 60]
CORE = ["bf16", "nf4"]
OPTIONAL = ["int8", "w4a16", "nvfp4"]
BANDWIDTHS = [32.0, 128.0, 256.0]
BW_N = [1, 2, 8, 24, 60]
FRONTIER_WIDTHS = [4, 6, 10]   # top-K of the acceptance-table trees (N16/D3/K4, N24/D5/K6, N60/D5/K10)
CARRY_WIDTHS = [4]             # accepted tokens + 1, as in September 29
CHECKPOINT_N = [32, 64, 96, 128, 160]   # acceptance checkpoints 2026-11-03 (16 is in FIG2_N)
RESIDUAL_N = [1, 16, 32, 64, 96, 128, 160]   # one residual-256 family incl. the N=1 denominator
# (precision, compute factor): 64 columns x factor, MVU lanes 128 x factor.
ISOAREA = [("int8", 2), ("nf4", 2), ("nf4", 4), ("nvfp4", 4)]
DFLASH_BLOCKS = [13, 5, 8, 10, 17]   # 13 = the E43 / tree-replay block; 8, 10 = E43 chains h=7, 9
DFLASH_CARRY = 5                     # ~ appended tokens of the previous round
DFLASH_CARRY_SWEEP = [1, 13]         # bounds: one token appended / a full 12-slot chain accepted


def target_job(name, precision, n, *, bandwidth=64.0, layers=1, kind="target", residual=None,
               factor=1, feed=False):
    args = ["--kind", kind, "--tokens", str(n), "--precision", precision,
            "--bandwidth", str(bandwidth), "--layers", str(layers)]
    if residual is not None:
        args.append(f"--extra-compiler-flag=--residual_length={residual}")
    env = {}
    if factor != 1:
        args += ["--array", f"64,{64 * factor}", "--mvu-width", str(128 * factor)]
        if feed:
            args += ["--bank-width", str(128 * factor)]
            env["VOYAGER_SA_FILL_ROWS_PER_CYCLE"] = str(factor)
    return {"name": name, "script": "profile_target.py", "args": args, "env": env}


def drafter_job(name, precision, mode, width, *, bandwidth=64.0):
    return {"name": name, "script": "profile_eagle3_drafter.py",
            "args": ["--mode", mode, "--width", str(width), "--precision", precision,
                     "--bandwidth", str(bandwidth)]}


def dflash_job(precision, block, carry, *, bandwidth=64.0):
    return {"name": f"dflash_block_{precision}_b{block}_c{carry}", "script": "profile_dflash_drafter.py",
            "args": ["--block", str(block), "--carry", str(carry), "--precision", precision,
                     "--bandwidth", str(bandwidth)]}


def jobs_for(stage):
    jobs = []
    if stage == "smoke":
        for n in (1, 2):
            jobs.append(target_job(f"target_nf4_n{n}", "nf4", n))
        return jobs
    if stage in ("core", "all"):
        for n in FIG2_N:
            for p in CORE:
                jobs.append(target_job(f"target_{p}_n{n}", p, n))
    if stage in ("optional", "all"):
        for n in FIG2_N:
            for p in OPTIONAL:
                jobs.append(target_job(f"target_{p}_n{n}", p, n))
    if stage in ("bandwidth", "all"):
        for bw in BANDWIDTHS:
            for n in BW_N:
                for p in CORE:
                    jobs.append(target_job(f"target_{p}_n{n}_bw{int(bw)}", p, n, bandwidth=bw))
    if stage in ("drafter", "all"):
        for p in CORE:
            for w in FRONTIER_WIDTHS:
                jobs.append(drafter_job(f"eagle_frontier_{p}_w{w}", p, "frontier", w))
            for w in CARRY_WIDTHS:
                jobs.append(drafter_job(f"eagle_carry_{p}_w{w}", p, "carry", w))
            jobs.append(target_job(f"draft1b_{p}_n1", p, 1, kind="draft"))
    if stage == "checkpoints":
        for n in CHECKPOINT_N:
            for p in CORE + OPTIONAL:
                jobs.append(target_job(f"target_{p}_n{n}", p, n))
    if stage == "checkpoints_r256":
        for n in RESIDUAL_N:
            for p in CORE + OPTIONAL:
                jobs.append(target_job(f"target_{p}_n{n}_r256", p, n, residual=256))
    if stage == "drafter_optional":
        for p in OPTIONAL:
            jobs.append(drafter_job(f"eagle_frontier_{p}_w10", p, "frontier", 10))
            jobs.append(drafter_job(f"eagle_carry_{p}_w4", p, "carry", 4))
    if stage in ("isoarea", "isoarea_feed"):
        feed = stage == "isoarea_feed"
        for n in RESIDUAL_N:
            for p, k in ISOAREA:
                jobs.append(target_job(f"target_{p}_n{n}_r256_c{64 * k}{'f' if feed else ''}", p, n,
                                       residual=256, factor=k, feed=feed))
    if stage == "dflash":
        for b in DFLASH_BLOCKS:
            for p in CORE:
                jobs.append(dflash_job(p, b, DFLASH_CARRY))
        jobs.append(dflash_job("int8", 13, DFLASH_CARRY))
        for c in DFLASH_CARRY_SWEEP:
            for p in CORE:
                jobs.append(dflash_job(p, 13, c))
    if stage in ("layers2", "all"):
        for n in (1, 24):
            jobs.append(target_job(f"target_nf4_n{n}_layers2", "nf4", n, layers=2))
    return jobs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--compiler-root", type=Path, required=True)
    p.add_argument("--stage", choices=("smoke", "core", "optional", "bandwidth", "drafter", "layers2", "checkpoints", "checkpoints_r256", "drafter_optional", "isoarea", "isoarea_feed", "dflash", "all"),
                   default="core")
    p.add_argument("--only", default=None,
                   help="fnmatch pattern(s) on job names, comma-separated, e.g. 'target_nf4_*'")
    p.add_argument("--exclude", default=None,
                   help="fnmatch pattern(s) on job names to leave out, comma-separated, "
                        "e.g. '*w4a16*,*_n128_*,*_n160_*'")
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--runs-dir", type=Path, default=RUNS,
                   help="where the per-job folders go (default runs/); a second basis such as 32 GB/s "
                        "gets its own folder, e.g. runs_bw32, so job names stay the same")
    p.add_argument("--bandwidth", type=float, default=None,
                   help="DRAM GB/s for EVERY job of the stage, overriding the job's own value")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--force", action="store_true", help="rerun jobs that already completed")
    p.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                   help="everything after --extra is forwarded to every profiler (hardware overrides)")
    own = p.parse_args()
    # Jobs run with cwd=HERE, so a relative --compiler-root typed from the repo
    # root would resolve under this folder; make it absolute once, here.
    own.compiler_root = own.compiler_root.resolve()

    jobs = jobs_for(own.stage)
    if own.only:
        jobs = [j for j in jobs if any(fnmatch.fnmatch(j["name"], pat) for pat in own.only.split(","))]
    if own.exclude:
        jobs = [j for j in jobs if not any(fnmatch.fnmatch(j["name"], pat) for pat in own.exclude.split(","))]
    runs_dir = own.runs_dir if own.runs_dir.is_absolute() else HERE / own.runs_dir
    runs_dir.mkdir(exist_ok=True)
    ledger_path = HERE / ("campaign.json" if runs_dir == RUNS else f"campaign_{runs_dir.name}.json")
    override = ["--bandwidth", str(own.bandwidth)] if own.bandwidth is not None else []
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else []
    by_name = {e["name"]: e for e in ledger}
    print(f"{len(jobs)} jobs, stage={own.stage}, compiler={own.compiler_root}")
    for job in jobs:
        out = runs_dir / job["name"]
        summary = out / "summary.json"
        if summary.exists() and not own.force:
            try:
                if json.loads(summary.read_text()).get("status") == "complete":
                    print(f"skip  {job['name']} (complete)")
                    continue
            except json.JSONDecodeError:
                pass
        cmd = [own.python, "-B", str(HERE / job["script"]), "--compiler-root", str(own.compiler_root),
               "--threads", str(own.threads), "--output", str(out), *job["args"], *override, *own.extra]
        env = job.get("env", {})
        print(f"run   {job['name']}: {' '.join(f'{k}={v}' for k, v in env.items())} {' '.join(cmd)}", flush=True)
        if own.dry_run:
            continue
        out.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        with (out / "log.txt").open("w") as log:
            code = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(HERE),
                                   env={**os.environ, **env})
        entry = {"name": job["name"], "command": cmd, "env": env, "exit_code": code,
                 "wall_seconds": time.monotonic() - started,
                 "status": "complete" if code == 0 else "failed"}
        if code == 0 and summary.exists():
            s = json.loads(summary.read_text())
            entry["summary"] = {k: s.get(k) for k in ("kind", "precision", "tokens", "latency_ms",
                                                       "extrapolated_full_model_ms", "gemm_dispatch_counts")}
            print(f"done  {job['name']}: {s.get('extrapolated_full_model_ms', s.get('latency_ms')):.3f} ms "
                  f"({entry['wall_seconds']:.0f} s)", flush=True)
        else:
            tail = (out / "log.txt").read_text().splitlines()[-3:]
            entry["error_tail"] = tail
            print(f"FAIL  {job['name']} exit {code}: {tail[-1] if tail else ''}", flush=True)
        by_name[job["name"]] = entry
        ledger_path.write_text(json.dumps(list(by_name.values()), indent=2))


if __name__ == "__main__":
    main()
