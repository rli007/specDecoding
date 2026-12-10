#!/bin/zsh
# One Qwen3 acceptance stage on Modal (A100-80GB): the 16 prompts of CLAIMS.md A3, 160 tokens, user-only, thinking off.
#   research/family_sweep_20261209/acceptance.sh qwen3_8b dflash bf16      target, drafter, precision (bf16 or nf4)
set -e
cd "$(dirname "$0")/../.."
target=$1; drafter=$2; precision=$3
ids=82,83,92,93,102,103,112,113,122,123,132,133,142,143,152,153
# The EAGLE-3 runs at the drafter's trained RoPE base (stages eagle_*_rope1e4_*) reused these stages' references;
# tools/sd_targets.py now sets that base, so a rerun of this script gives those numbers directly.
stage=${drafter}_${precision}_16q_20261209
common=(--detach scripts/run_eagle3_search_on_modal.py --target $target --stage $stage --max-tokens 160)
if [[ $drafter == dflash ]]; then
  [[ $precision == nf4 ]] && quantize=sphinx || quantize=none
  MODAL_PROFILE=ryan10035869 modal run $common --future-phase prepare_topk --data-stage dflash_data_${precision}_16q_20261209 \
    --topk-horizons 12 --quantize $quantize --future-question-ids $ids
else
  [[ $precision == nf4 ]] && kind=sphinx_mixed || kind=bf16
  MODAL_PROFILE=ryan10035869 modal run $common --oracle --precision $kind --prompt-format user_only --question-ids $ids \
    --configs-file run_logs/eagle3_matched_heldout16_20261112/configs.json
fi
