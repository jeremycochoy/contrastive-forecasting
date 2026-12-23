"""The training settings of each Timestral-backbone run: its first command, resolved by the
parser of its own code version, plus the parameter count and the rows of a step from its log."""
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from timestral_runs import CF_CLONE, RUN_ROOT

PYTHON = '/home/jupyter/rnd/.venv/bin/python3'
RESOLVER = Path(__file__).parent / 'resolve_args.py'
CODE_CACHE = Path(__file__).parent.parent / 'code_cache'  # code copies of versions that RUN_ROOT does not have
CODE_FILES = ['data.py', 'kernels.py', 'loss.py', 'model.py', 'timestral_blocks.py', 'train.py',
              'gift_pretrain_index.json.gz']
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


def code_folder(code):
    """The code copy of a version: code_<sha> of RUN_ROOT, else a copy of its module files from the cf clone in
    CODE_CACHE (made once)."""
    folder = RUN_ROOT / f'code_{code}'
    if folder.is_dir():
        return folder
    cached = CODE_CACHE / f'code_{code}'
    if not cached.is_dir():  # extract in a folder of its own, then rename: scripts that run at the same time agree
        archive = subprocess.run(['git', '-C', str(CF_CLONE), 'archive', code, '--', *CODE_FILES],
                                 capture_output=True, check=True).stdout
        CODE_CACHE.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(dir=CODE_CACHE, prefix=f'.code_{code}_'))
        subprocess.run(['tar', '-x', '-C', str(staging)], input=archive, check=True)
        try:
            staging.rename(cached)
        except OSError:  # another script made it first
            shutil.rmtree(staging)
    return cached


def resolve_code_version(code, flag_lists):
    result = subprocess.run([PYTHON, '-I', str(RESOLVER), str(code_folder(code))],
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
