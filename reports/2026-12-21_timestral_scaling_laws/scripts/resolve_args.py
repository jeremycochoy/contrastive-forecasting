"""Resolve the full training arguments of runs with the parser of one cf code version.

Usage: python3 resolve_args.py <code folder>  < flags.json  > args.json
flags.json is a list of flag lists. The output holds one dict of arguments per flag list,
and the pooled loss weight of that code version."""
import json
import os
import sys


def parse(train, flags):
    """parse_args(argv) of the newer code, or parse_args() with sys.argv of the older code."""
    try:
        return train.parse_args(flags)
    except TypeError:
        sys.argv = ['train.py', *flags]
        return train.parse_args()


def plain(value):
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value if isinstance(value, (int, float, str, bool)) or value is None else str(value)


def main():
    code_dir = sys.argv[1]
    flag_lists = json.load(sys.stdin)
    sys.path.insert(0, code_dir)
    os.chdir(code_dir)
    import train
    resolved = [{k: plain(v) for k, v in vars(parse(train, flags)).items()} for flags in flag_lists]
    json.dump({'args': resolved, 'pooled_weight': getattr(train, 'POOLED_WEIGHT', None)}, sys.stdout)


if __name__ == '__main__':
    main()
