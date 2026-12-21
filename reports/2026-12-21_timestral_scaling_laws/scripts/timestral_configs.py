"""The training settings of each Timestral-backbone run: its first command, resolved by the
parser of its own code version, plus the parameter count and the rows of a step from its log."""
import json
import os
import re
import shlex
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from timestral_runs import RUN_ROOT

PYTHON = '/home/jupyter/rnd/.venv/bin/python3'
RESOLVER = Path(__file__).parent / 'resolve_args.py'
COMMAND_LINE = re.compile(r'code_([0-9a-f]+)/train\.py (.*?)(?:\s+\(threads.*\))?$')
SIZE_LINE = re.compile(r'([\d,]+) parameters, \d+ steps of (.+?) rows(?: of \d+ values)?, loss (\w+)')


def train_logs(run_folder):
    """The non-empty train logs of a run, the oldest first."""
    logs = [p for p in run_folder.rglob('train.log') if p.stat().st_size > 0]
    return sorted(logs, key=lambda p: p.stat().st_mtime)


def first_command(logs):
    """The code version and the flags of the first start, without --resume."""
    code, flags = COMMAND_LINE.search(logs[0].read_text().splitlines()[0]).groups()
    tokens = shlex.split(flags)
    if '--resume' in tokens:
        at = tokens.index('--resume')
        tokens = tokens[:at] + tokens[at + 2:]
    return code, tokens


def size_facts(logs):
    """Parameter count and rows of a step, from the first log line that gives them."""
    for log in logs:
        match = SIZE_LINE.search(log.read_text())
        if match:
            return {'parameters': int(match.group(1).replace(',', '')), 'rows': match.group(2)}
    return {'parameters': None, 'rows': None}


def resolve_code_version(code, flag_lists):
    result = subprocess.run([PYTHON, '-I', str(RESOLVER), str(RUN_ROOT / f'code_{code}')],
                            input=json.dumps(flag_lists), capture_output=True, text=True,
                            env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''}, check=True)
    return json.loads(result.stdout)


def run_settings(names):
    """Map each run name to its resolved arguments, pooled weight, code version and size facts."""
    logs = {name: train_logs(RUN_ROOT / name) for name in names}
    commands = {name: first_command(logs[name]) for name in names}
    by_code = defaultdict(list)
    for name, (code, flags) in commands.items():
        by_code[code].append(name)
    with ThreadPoolExecutor(max_workers=4) as pool:
        outputs = dict(zip(by_code, pool.map(
            lambda code: resolve_code_version(code, [commands[n][1] for n in by_code[code]]), by_code)))
    settings = {}
    for code, members in by_code.items():
        for name, args in zip(members, outputs[code]['args']):
            settings[name] = {'args': args, 'pooled_weight': outputs[code]['pooled_weight'], 'code': code,
                              **size_facts(logs[name])}
    return settings
