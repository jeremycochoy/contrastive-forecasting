"""The configs of the kernels of all heads from a JSONL of bench_attention_head24.py (cf#513): for each kernel, the
config with the least time of a training step that passed the check, for all G and for each G. Then the checks and
the median times of the final phase.

    python3 head24_pick.py <bench.jsonl>
"""
import json
import sys
from collections import defaultdict

FORWARD_PASSES = {"context": 12, "two": 5, "queries": 1}    # as in bench_attention_head24.py
BACKWARD_PASSES = {"context": 6, "two": 5, "queries": 1}


def main(path):
    records = [json.loads(line) for line in open(path)]
    setup = [r for r in records if r["phase"] == "setup"]
    print("setup:", {k: setup[-1][k] for k in ("gpu", "torch", "triton", "batch")} if setup else None)
    sweep = [r for r in records if r["phase"] == "sweep"]
    if sweep:
        errors = sum("error" in r for r in sweep)
        failed = sum(r.get("check") is False for r in sweep)
        print(f"sweep: {len(sweep)} configs, {errors} with no room on the GPU, {failed} that fail the check")
        for kernel in ("fwd", "dq", "dkdv"):
            timed = sorted((r for r in sweep if r["kernel"] == kernel and "step_ms" in r), key=lambda r: r["step_ms"])
            best_g = {}
            for r in timed:
                best_g.setdefault(r["config"][2], r)
            print(f"{kernel}: best {timed[0]['config']} {timed[0]['step_ms']:.3f} ms a step;",
                  " ".join(f"G={g}: {r['config']} {r['step_ms']:.3f}" for g, r in sorted(best_g.items())))
    for r in records:
        if r["phase"] == "check":
            print("check:", r["design"], r["configs"], r.get("edges"), r["check"], f"{r['err32']:.2e}",
                  f"{r['ratio16']:.5f}", r.get("registers, spills, shared"))
    final = defaultdict(dict)
    for r in records:
        if r["phase"] == "final":
            final[r["design"]][(r["kernel"], r["pass"])] = r["median_ms"]
    if final:
        print("\nmedian ms | fwd context, two, queries | dq | dkdv | step | the attention of a training step")
        for design, t in final.items():
            cells = []
            for kernel in ("fwd", "dq", "dkdv", "step"):
                cells.append(" ".join(f"{t[(kernel, p)]:.3f}" if (kernel, p) in t else "-"
                                      for p in ("context", "two", "queries")))
            total = ""
            if all(("step", p) in t and ("fwd", p) in t for p in FORWARD_PASSES):
                total = sum(t[("step", p)] * BACKWARD_PASSES[p] + t[("fwd", p)] * (n - BACKWARD_PASSES[p])
                            for p, n in FORWARD_PASSES.items())
                total = f"{total:.2f} ms"
            print(f"{design:28s} | " + " | ".join(cells) + f" | {total}")


if __name__ == "__main__":
    main(sys.argv[1])
