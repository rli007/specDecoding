#!/usr/bin/env python3
"""Claude Code hook entry points for the research loop.  Standard library only.  OFF until the owner adds
them to .claude/settings.json (see lab/hooks.example.json).

    python lab/hook.py session-start     print the loop's status so every session starts oriented
    python lab/hook.py after-edit        after an edit to a ledger, run the checker and report errors

`after-edit` reads the hook's JSON from standard input.  It exits 2 with the errors on standard error when
the edited file is a ledger and the checker fails, which hands the errors back to the agent that edited it.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEDGER = re.compile(r'(^|/)(CLAIMS\.md|CLAUDE\.md|lab/(cards|papers)/[^/]+\.md|lab/PROTOCOL\.md|lab/LOG_[^/]+\.(md|txt)|research/[^/]+/README\.md)$')


def check(*flags):
    return subprocess.run([sys.executable, str(ROOT/'lab'/'check.py'), *flags], capture_output=True, text=True, cwd=ROOT)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ''
    if mode == 'session-start':
        print(check('--brief').stdout.strip())
        print('How work is done here: lab/PROTOCOL.md. Commands: /cycle, /frame, /survey, /audit.')
        return 0
    if mode == 'after-edit':
        try:
            path = json.load(sys.stdin).get('tool_input', {}).get('file_path', '')
        except (json.JSONDecodeError, AttributeError):
            return 0
        try:
            rel = str(Path(path).resolve().relative_to(ROOT))
        except ValueError:
            return 0
        if not LEDGER.search(rel):
            return 0
        result = check()
        if result.returncode == 0:
            return 0
        errors = [line for line in result.stdout.splitlines() if line.startswith('ERROR')]
        if not errors:                                   # the checker itself crashed: show why instead of "0 problems"
            tail = '\n'.join((result.stderr or result.stdout).strip().splitlines()[-6:])
            print(f'lab/check.py could not run after the edit to {rel}:\n{tail}', file=sys.stderr)
            return 2
        print(f'lab/check.py found {len(errors)} problem(s) after the edit to {rel}:\n' + '\n'.join(errors[:15])
              + '\nFix them (cards and papers: then run `python3 lab/check.py --write`).', file=sys.stderr)
        return 2
    print(__doc__)
    return 0


if __name__ == '__main__':
    sys.exit(main())
