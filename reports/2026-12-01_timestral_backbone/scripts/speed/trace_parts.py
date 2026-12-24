"""The GPU time of each part of a step, forward and backward, from the trace of profile_step.py --trace (#513, implement
brief round 7).

A kernel goes to the CPU op that launched it (the External id). A kernel of the forward goes to the innermost label of
profile_step.py around its op. A kernel of the backward goes to its autograd function (for example CosBackward0), and
the function goes to a part by its name. The result: the GPU ms of each part in a step.

    python3 trace_parts.py <profile folder> [steps]
"""
import collections
import gzip
import json
import sys
from pathlib import Path

# The part of each autograd function of the backward. The functions of loss.sigreg: cos, sin and their sums. Of
# the series and times negatives: the Gram matrix, its mask and its log sum exp. A function not here goes to
# "backward: model and other".
BACKWARD = {"CosBackward0": "SIGReg", "SinBackward0": "SIGReg", "LogsumexpBackward0": "negatives (log sum exp)",
            "MaskedFillBackward0": "negatives (log sum exp)", "StackBackward0": "negatives (log sum exp)",
            "ScaledDotProductEfficientAttentionBackward0": "attention", "CheckpointFunctionBackward": "checkpoint"}


def main():
    folder = Path(sys.argv[1])
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    events = json.loads(gzip.open(folder / "trace.json.gz").read())["traceEvents"]
    ops, kernels, labels, autograd = {}, [], [], []
    for e in events:
        if e.get("ph") != "X":
            continue
        cat, args = e.get("cat", ""), e.get("args", {})
        if cat in ("kernel", "gpu_memcpy", "gpu_memset"):
            kernels.append(e)
        elif cat == "user_annotation" and not e["name"].startswith("ProfilerStep"):
            labels.append(e)
        elif cat == "cpu_op":
            if "External id" in args:
                ops[args["External id"]] = e
            if e["name"].startswith("autograd::engine::evaluate_function: "):
                autograd.append(e)

    def inside(spans, op):   # the innermost span on the thread of op around it
        found = [s for s in spans if s["tid"] == op["tid"] and s["ts"] <= op["ts"] <= s["ts"] + s["dur"]]
        return min(found, key=lambda s: s["dur"]) if found else None

    parts = collections.Counter()
    for k in kernels:
        op = ops.get(k.get("args", {}).get("External id"))
        if op is None:
            parts["(no op)"] += k["dur"]
            continue
        fn = inside(autograd, op)
        if fn is not None:
            name = fn["name"].split(": ", 1)[1]
            parts["backward: " + BACKWARD.get(name, "model and other")] += k["dur"]
            continue
        label = inside(labels, op)
        parts["forward: " + (label["name"] if label else "other")] += k["dur"]
    total = sum(parts.values())
    print(f"{folder}: {total / 1e3 / steps:.1f} GPU ms a step")
    for name, us in parts.most_common():
        print(f"{us / 1e3 / steps:>8.1f} ms {us / total:>5.0%}  {name}")


if __name__ == "__main__":
    main()
