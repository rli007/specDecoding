#!/bin/zsh
# EAGLE-3 one-at-a-time sensitivity replays (offline CPU oracle replay: no GPU, no target model).
# Serial, single-threaded and niced on purpose: parallel replays crashed this laptop on 2026-11-10.
#
# Usage: run_replays.sh "<bases>" "<N:D:K> <N:D:K> ..."
#   basis B = bf16_oracle_screen (BF16 features + BF16 drafter, 6 q, 692 tokens)      ~3 min per run
#   basis A = quant_final        (NF4/INT6 features + INT6 drafter, 12 q, 1,820 tokens) ~7 min per run
# Finished runs are skipped, so the script is safe to re-run after an interruption.
cd "$(dirname "$0")/../.." || exit 1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
T=run_logs/eagle3_search_20260907/eagle3_search_20260907
O=run_logs/eagle3_sensitivity_20261128
mkdir -p $O
for basis in ${=1}; do
  [[ $basis == B ]] && trace=$T/bf16_oracle_screen/N60_D5_K10.json || trace=$T/quant_final/N60_D5_K10.json
  for cfg in ${=2}; do
    n=${cfg%%:*}; rest=${cfg#*:}; d=${rest%%:*}; k=${rest#*:}
    out=$O/${basis}_N${n}_D${d}_K${k}
    [[ -f $out/summary.json ]] && { echo "SKIP $out"; continue; }
    start=$(date +%s)
    nice -n 10 python -B tools/eagle3_tree_replay.py replay --trace $trace --output $out \
      --free-run --nodes $n --depth $d --width $k ${=EXTRA} > $out.log 2>&1 \
      || { echo "FAILED $out (see $out.log)"; continue; }
    echo "DONE $out $(( $(date +%s) - start ))s $(grep '^TOTAL' $out.log)"
  done
done
echo ALL_DONE
