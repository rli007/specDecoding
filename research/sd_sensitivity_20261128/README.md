# Which speculative-decoding knob matters most on Sphinx? (2026-11-28)

One-at-a-time sensitivity: move one knob, hold the others at a baseline, price the result.
No new GPU or Modal runs. Everything comes from replays and compiles already on disk.

![response curves](fig1_response_curves.png)
![gain vs price](fig2_gain_vs_price.png)

## The one equation

    speedup = tokens committed per round / time per round   (times a constant: plain ms per token)

A knob can only help by raising the numerator or hurt by raising the denominator.
Every knob here raises the numerator with diminishing returns. They differ in what one more unit costs.

## Result (Sphinx basis: NF4/INT6 target and drafter, 64 GB/s)

| Knob | What one more unit costs | Best | Within 3% of best | What a wrong setting costs |
|---|---|---|---|---|
| EAGLE-3 depth D (drafter passes in sequence) | 6.5 ms, 3.6% of a round | 5 | 5 (4 and 6 not measured) | 3: -6%, 7: -4%, 9: -9%, 2: -14%, 1: -27% |
| Chain SD draft length k (1B passes in sequence) | 15.8 ms, 7.5% of a round | 5 | 4 to 6 | 3: -5%, 8: -7%, 12: -17%, 16: -25% |
| Tree size N (rows verified), EAGLE-3 | 0.33 ms up to 64 rows, 2.2 ms beyond | 48 | 32 to 64 | 16: -8%, 8: -18%, **96: -25%**, 128: -41% |
| Tree size N, DFlash + DDTree | same | 48 | 20 to 64 | 8: -14%, **80: -16%**, 96: -27% |
| EAGLE-3 width K (branches per level) | 0.07 ms, 0.04% of a round | 8 to 10 | 4 and up | 3: -5%, 2: -10%, 1: -25% |
| DFlash block length (tokens per pass) | 0.09 ms | 10 | 8 and up | 5: -15% |

Ranking by how carefully each must be set:

1. **Depth and chain draft length.** The only knobs with a real two-sided optimum, because every
   unit is another sequential pass. Too short wastes acceptance, too long pays for passes that
   rarely get used.
2. **Tree size.** A wide flat plateau, then a cliff at 64 rows where the matrix unit stops being
   memory-bound and each row costs about 7x more. Stay on the plateau and the exact value barely
   matters; step past 64 and a quarter of the speedup is gone.
3. **Width and block length.** Nearly free, so the only mistake is setting them too low.
   K = 4 to 6 already gets 98 to 99.6% of K = 10.

## How the optimum falls out of the prices

Keep adding units while the token gain per unit beats the time cost per unit (`marginal.csv`):

| Step | Tokens gained per unit | Time added per unit | Verdict |
|---|---|---|---|
| depth 3 to 5 | +7.2% | +3.8% | worth it |
| depth 5 to 7 | +1.5% | +3.6% | not worth it |
| rows 32 to 40 | +0.30% | +0.18% | worth it |
| rows 48 to 64 | +0.16% | +0.19% | break-even |
| rows 64 to 96 | +0.09% | +1.16% | never |
| width 5 to 6 | +0.49% | +0.04% | free |
| width 8 to 10 | +0.04% | +0.04% | saturated |

## What changes with the hardware

- **Depth does not move.** One drafter pass is about 3.6% of a round on every basis (NF4 or BF16,
  64 or 32 GB/s), so D = 5 wins everywhere.
- **Tree size does move.** At 32 GB/s a row costs 0.88 ms instead of 0.33, and the best tree
  shrinks (EAGLE-3 32 rows, within 3% at 24 to 48; DFlash 20 rows, within 3% at 13 to 40).
  At BF16 the cliff softens: 96 rows lose 7% instead of 25%, because the same extra compute is
  a smaller share of a round that is twice as long.
- **Chain SD's best k** drops from 5 to 4 at BF16 and at 32 GB/s.
- Knobs interact mildly: bigger trees tolerate more depth (at 64 rows D = 7 is within 1% of
  D = 5; at 32 rows it loses 4%). See `eagle3_grid.csv`.

For scale: inside the sane region no knob moves speedup by more than about 6%. The method
(chain SD 1.35x, EAGLE-3 1.92x, DFlash + DDTree 2.03x) and the hardware basis
(EAGLE-3 1.92x at NF4/64 GB/s, 3.07x at NF4/32 GB/s, 3.46x at BF16) move it far more.

## Method

- **Baselines.** EAGLE-3 N = 32, D = 5, K = 10. DFlash + DDTree N = 32, block 13. Chain SD has
  one knob.
- **EAGLE-3 depth:** the exact free-run replays from `research/eagle3_depth_sweep_20261119`
  (D = 3, 5, 7, 9). D = 1 and 2 are re-scored from the D = 3 replays.
- **EAGLE-3 tree size and width:** re-scored from saved candidate pools, `pool_replay.py`.
  Each replay saved every round's full pool (K + D*K*K candidates with scores), and N only
  enters when the best N-1 are kept, so any N can be re-scored without the model. A narrower
  K keeps the top-K children per node. Points are scored on the round starts of all seven
  exact D = 5, K = 10 replays, so every point on a curve sees the same rounds.
- **Accuracy of the re-score** (`pool_replay_validation.csv`, against every exact replay on disk):
  tree size at matching depth: mean absolute error 0.6% (NF4 basis), 0.8% (BF16 basis).
  Width: within 1% (NF4) and 2% (BF16) at matching depth and nearby N.
  Depth is biased 1 to 2.5% low when the saved run is deeper, which is why depth uses exact replays.
- **DFlash:** `research/dflash_ddtree_opt_20261112` (80 MT-Bench first turns, DDTree rule).
  The block sweep exists for all five sizes only with BF16 acceptance.
- **Chain SD:** `voyager_out/llama31_instruct_draft_breadth_ctx512_20260904` (FP16 models,
  5 questions x 2 turns x 512 tokens), priced as in `research/outline_20261116/make_figures.py`.
- **Costs:** compiled Voyager db08440 schedules in `research/fig2_sphinx_calibrated_20261103`.

## Caveats

- Small samples. EAGLE-3 acceptance is 12 questions (NF4 basis) or 6 (BF16 basis). Question
  bootstrap intervals are in `curves.csv`; inside the plateau (N 32 to 64, K 5 and up) settings
  are statistically indistinguishable.
- Depth was measured at 1, 2, 3, 5, 7, 9. The true optimum could be 4 or 6.
- Width above 10 was never drafted, so it cannot be re-scored. K = 1 and 2 cannot fill 32 rows
  (7 and 23 rows used). Frontier passes narrower than 4 rows were never compiled; a 1-row pass
  may be cheaper than priced.
- The three methods use different prompt sets, so compare the shape of each curve, not the
  absolute speedups across methods.
- Two exact width replays (BF16 basis, K = 3 and K = 4 at N = 32) were run on the laptop CPU
  with `run_replays.sh` before the remaining runs were cancelled. They serve only as extra checks.

## Reproduce (seconds, CPU only, no model load)

```bash
python research/sd_sensitivity_20261128/pool_replay.py
```

```bash
python research/sd_sensitivity_20261128/sensitivity.py
```

```bash
python research/sd_sensitivity_20261128/plot.py
```

Files: `curves.csv` every point, `summary.csv` one row per knob and basis, `marginal.csv`
the per-step gain and price, `eagle3_exact_checks.csv` exact replays next to the re-scored
curves, `eagle3_grid.csv` every exact replay priced on every basis.
