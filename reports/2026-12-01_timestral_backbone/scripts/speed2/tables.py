"""The tables of the second speed round (#513), from the results of step_time.py, gates.py and negatives_term.py.

    python3 tables.py <results folder>      # results/speed2: step_time.jsonl, gates.json, term.json
"""
import json
import statistics
import sys
from pathlib import Path

SETUPS = ("align", "real", "contrastive")
NAMES = {"align": "L_align, synthetic rows", "real": "L_align, real rows, covariates", "contrastive": "Contrastive"}
CHANGES = [("base", "The code before the changes"), ("f1", "1. Contiguous variate mask (rank 6)"),
           ("f2", "2. Series negatives in float16 (rank 2)"), ("f3", "3. SIGReg from 1 cosine and 1 sine (rank 5)"),
           ("f4", "4. Attention on the kept keys, query outputs only (ranks 3 and 7)"),
           ("f5", "5. No gradient checkpoint, budget 0.5 (rank 4)")]


def step_times(folder, label):
    rows = [json.loads(line) for line in open(folder / "step_time.jsonl")]
    return {(r["code"], r["setup"]): r for r in rows if r["label"].startswith(label) and not r.get("extra")}


def main():
    folder = Path(sys.argv[1])
    times, after = step_times(folder, "commits"), step_times(folder, "after the copy")
    gates = json.loads((folder / "gates.json").read_text())
    by_change = {s: {(row["before"], row["after"]): row for row in gates[s]} for s in SETUPS}
    gated = dict(zip(["base", "f1", "f2", "f3", "f4", "f5"], ["base", "c1", "c2", "c3", "c4", "c5"]))
    before = dict(zip(["base", "c1", "c2", "c3", "c4", "c5"], [None, "base", "c1", "c2", "c3", "c4"]))
    row_of = lambda s, c, b=None: by_change[s][b or before[c], c]
    print("| Change | " + " | ".join(f"{NAMES[s]} (ms)" for s in SETUPS)
          + " | Gate 1: largest | Gate 2: largest ratio |")
    print("|---|" + "---|" * (len(SETUPS) + 2))
    base = {s: statistics.mean(row_of(s, "base")["gate2"]) for s in SETUPS}
    for code, name in CHANGES:
        rows = [row_of(s, gated[code]) for s in SETUPS]
        g1 = max(max(r["gate1"]) for r in rows)
        g2 = max(statistics.mean(r["gate2"]) / base[s] for r, s in zip(rows, SETUPS))
        cells = [f"{times[code, s]['mean_ms']:,.0f}" if (code, s) in times else "" for s in SETUPS]
        print(f"| {name} | " + " | ".join(cells) + (" | 0 | 1 |" if code == "base" else f" | {g1:.1e} | {g2:.3f} |"))
    full = [row_of(s, "c5", "base") for s in SETUPS]
    print(f"\nThe full set against the code before, gate 1: largest {max(max(r['gate1']) for r in full):.1e}. Gate 1, the "
          "mean of the 8 batches of each change: " + "; ".join(
              f"{gated[c]}: " + ", ".join(f"{statistics.mean(row_of(s, gated[c])['gate1']):.1e}" for s in SETUPS)
              for c, _ in CHANGES[1:]))
    print("Gate 2, the limit (1.1 times the code): " + ", ".join(f"{s} {row_of(s, 'base')['gate2_limit']:.3e}" for s in SETUPS))
    print("\nThe peak memory of the full set (MiB, allocated / reserved): " + "; ".join(
        f"{s} {times['f5', s]['peak_allocated_mib']:,.0f} / {times['f5', s]['peak_reserved_mib']:,.0f}"
        for s in SETUPS if ("f5", s) in times))
    if after:
        print("After the copy (ms): " + "; ".join(f"{c} {s} {r['mean_ms']:,.0f}" for (c, s), r in sorted(after.items())))
    term = json.loads((folder / "term.json").read_text())
    print("\nThe term check of the negatives at the tau of the run, the error of the gradient: " + "; ".join(
        f"{r['code']} {r['setup']} {r['anchors']} {r['gradient']:.2e}" for r in term
        if not r["float32"] and r["tau"] in (1.0, 2.5)))


if __name__ == "__main__":
    main()
