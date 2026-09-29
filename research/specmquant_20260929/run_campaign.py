"""Run bounded, sequential, reproducible local compiler probes."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
CASES = []
for precision in ('nf4', 'bf16'):
    for kind, tokens in [('target', 1), ('target', 7), ('target', 60), ('draft', 1), ('carry', 4), ('frontier', 10)]:
        extra = ['--layout', 'binary'] if kind == 'target' and tokens == 60 else []
        CASES.append((f'{kind}_{precision}_n{tokens}', kind, tokens, precision, extra))
CASES += [
    ('target_nf4_n24', 'target', 24, 'nf4', ['--layout', 'binary']),
    ('target_nf4_n60_chain', 'target', 60, 'nf4', []),
    ('target_nf4_n7_layers2', 'target', 7, 'nf4', ['--layers', '2']),
    ('target_nf4_n60_bw256', 'target', 60, 'nf4', ['--layout', 'binary', '--bandwidth', '256']),
    ('target_nf4_n60_vu256', 'target', 60, 'nf4', ['--layout', 'binary', '--vector-width', '256']),
    ('target_mxint8_n7', 'target', 7, 'mxint8', []),
]

def main():
    results = []
    env = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1', 'MPLCONFIGDIR': '/tmp/specmquant-mpl'}
    for name, kind, tokens, precision, extra in CASES:
        output = ROOT / 'runs' / name
        command = [sys.executable, '-B', str(ROOT / 'run_profile.py'), '--kind', kind,
                   '--tokens', str(tokens), '--precision', precision, '--output', str(output), *extra]
        started = time.monotonic()
        if (output / 'summary.json').exists() and (output / 'operations.json').exists():
            status, code = 'complete_reused_same_campaign', 0
        else:
            with (ROOT / f'{name}.log').open('w') as log:
                try:
                    code = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=600).returncode
                    status = 'complete' if code == 0 else 'failed'
                except subprocess.TimeoutExpired:
                    status, code = 'timeout', None
        row = {'name': name, 'status': status, 'exit_code': code, 'command': command,
               'wall_seconds': time.monotonic() - started}
        if (output / 'summary.json').exists():
            row['summary'] = json.loads((output / 'summary.json').read_text())
        results.append(row)
        (ROOT / 'campaign.json').write_text(json.dumps(results, indent=2))
        print(name, status, round(row['wall_seconds'], 1), flush=True)

if __name__ == '__main__':
    main()
