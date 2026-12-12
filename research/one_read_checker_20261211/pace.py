#!/usr/bin/env python3
"""Card H35: what the run would take at the pace the smoke test measured.  Arithmetic on the smoke test's files; seconds.

    python3 research/one_read_checker_20261211/pace.py        writes pace.json

The job's own projection (smoke.json, a_full_run_at_this_pace) averages over both shards of four answers, and the first
shard holds a one-time warm-up of the simulation's compiled kernels: 13 of its 14 target seconds.  This takes the pace of
the second shard for recording, and the scoring step's own pace, which ran after the warm-up.  Training is NOT measured:
the smoke test trained two tiny checkers on 28 places, which says nothing about four checkers on 40,000.
"""
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
smoke = json.loads((HERE/'smoke.json').read_text())
first, second = json.loads((HERE/'smoke_shards.json').read_text())['shards']
rate = json.loads((HERE/'spend.json').read_text())['rate_usd_per_second']
positions = json.loads((ROOT/'run_logs/dflash_topk_sphinx_20261113/summary.json').read_text())['positions'] - 80       # one fewer than its tokens, for each of the 80 old prompts
target, place = second['target_seconds']/second['answers_read'], second['drafter_seconds']/second['places']
warm = first['target_seconds'] + first['drafter_seconds'] - first['answers_read']*target - first['places']*place
score = smoke['score']['drafter_seconds_a_position'] + smoke['score']['checker_seconds_a_position_all_versions']
out = {'what': 'seconds and dollars for the parts of the run the smoke test timed: start-up, recording and scoring.  Training is not in them',
       'rate_usd_per_second': rate, 'target_seconds_an_answer': round(target, 4), 'drafter_seconds_a_place': round(place, 4), 'warm_up_seconds_once': round(warm, 1),
       'score_seconds_a_position': round(score, 4), 'score_positions': positions, 'load_seconds': smoke['seconds']['load'],
       'the_jobs_own_projection_usd_with_the_warm_up_averaged_in': smoke['a_full_run_at_this_pace']['usd_without_training'], 'plans': {}}
for answers in (2500, 5000):
    record = answers*target + 16*answers*place + warm
    timed = smoke['seconds']['load'] + record + positions*score
    out['plans'][str(answers)] = {'answers': answers, 'places': 16*answers, 'record_minutes': round(record/60, 1), 'score_minutes': round(positions*score/60, 1),
                                  'timed_parts_minutes': round(timed/60, 1), 'timed_parts_usd': round(timed*rate, 2),
                                  'minutes_left_for_training_under_the_time_limit': round((6600 - timed)/60, 1)}
out['time_limit_usd'] = round(6600*rate, 2)
(HERE/'pace.json').write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps(out, indent=1))
