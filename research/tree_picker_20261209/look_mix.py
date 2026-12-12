#!/usr/bin/env python3
"""Card H39: how much the pooled gain on the fresh prompts depends on the mix of sources.  Arithmetic on two saved files; seconds.

    python research/tree_picker_20261209/look_mix.py        writes fresh_look_H39_mix.json and fresh_look_H39_look2_mix.json

A pooled tokens/s is total tokens over total time, so a source counts by its answer tokens.  From each source's tokens
(../fresh_prompts_20261209/collect.json) and tokens/s (fresh_look_H39.json) this recomputes the pooled gain with one source
left out.  No interval: that needs the per-prompt results, which stay on the Modal volume.  The file's tokens/s are rounded
to two places, so the recomputed all-source gain differs from the reported one in the second decimal; both are written.
"""
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent
tokens = json.loads((HERE.parent/'fresh_prompts_20261209/collect.json').read_text())['by_source_and_half']
sources = ('vicuna_bench', 'humaneval', 'svamp', 'cnn_dailymail')
for name in ('fresh_look_H39', 'fresh_look_H39_look2'):                   # the first look as charged then, and the second under the fixed scoring
  look, out = json.loads((HERE/f'{name}.json').read_text())['groups'], {}
  for half in ('locked', 'open'):
      out[half] = {}
      for picker in ('judge_look', 'suggest_1b_grow'):
          def gain(keep):
              n = sum(tokens[f'{s}, {half}']['tokens'] for s in keep)
              t = lambda name: sum(tokens[f'{s}, {half}']['tokens']/look[f'{half}, {s}'][name]['tokens_per_s'] for s in keep)
              return round(100*(t('today')/t(picker) - 1), 2)
          out[half][picker] = {'reported_gain_pct': look[half][picker]['gain_pct'], 'recomputed_gain_pct': gain(sources),
                               **{f'without_{s}_gain_pct': gain([x for x in sources if x != s]) for s in sources}}
  (HERE/f'{name}_mix.json').write_text(json.dumps(out, indent=1) + '\n')
  print(name, json.dumps({h: {k: v for k, v in out[h]['suggest_1b_grow'].items()} for h in out}))
