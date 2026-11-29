#!/bin/zsh
# EAGLE-3 greedy depth sweep by offline CPU oracle replay (no GPU, no target model).
# Serial, single-threaded on purpose: parallel replays crashed this laptop on 2026-11-10.
# Usage: run_sweep.sh "<depths>" "<nodes>" "<bases>"   e.g.  run_sweep.sh "3 5 7 9" "32 48 64" "B A"
#   basis B = bf16_oracle_screen (BF16 features + BF16 drafter, 6 q, 692 tokens)
#   basis A = quant_final        (NF4/INT6 features + INT6 drafter, 12 q, 1,820 tokens)
cd "$(dirname "$0")/../.." || exit 1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
T=run_logs/eagle3_search_20260907/eagle3_search_20260907
O=run_logs/eagle3_depth_sweep_20261119
K=10
for basis in ${=3:-B A}; do
  [[ $basis == B ]] && trace=$T/bf16_oracle_screen/N60_D5_K10.json || trace=$T/quant_final/N60_D5_K10.json
  for d in ${=1:-3 5 7 9}; do
    for n in ${=2:-32 48 64}; do
      out=$O/${basis}_N${n}_D${d}_K${K}
      [[ -f $out/summary.json ]] && { echo "SKIP $out"; continue; }
      start=$(date +%s)
      nice -n 10 python -B tools/eagle3_tree_replay.py replay --trace $trace --output $out \
        --free-run --nodes $n --depth $d --width $K > $out.log 2>&1 \
        || { echo "FAILED $out (see $out.log)"; continue; }
      echo "DONE $out $(( $(date +%s) - start ))s $(grep '^TOTAL' $out.log)"
    done
  done
done
echo ALL_DONE
