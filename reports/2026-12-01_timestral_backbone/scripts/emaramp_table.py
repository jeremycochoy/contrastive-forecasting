"""The tables `emaramp_w8192` and `phase2_stops` of details.json, from the score files of the repository.

    python3 scripts/emaramp_table.py

`emaramp_w8192`: the 2 width-192 runs with the EMA ramp (--ema-schedule ramp: the teacher momentum ramps from
0.99995 to 1 at the last step), the width-192 run (--ema-schedule constant: 0.99995 at each step) and the
Timestral run moirai_cov8h_d2z at the same step. All 97 configurations, GM-MASE / GM-CRPS, B4. Our runs: the
contexts 8,192 (full, decode b4) and 1,024 (decode b4_c1024). moirai_cov8h_d2z: the context 8,192 only.
The last block of `emaramp_w8192`: the Timestral decode (decode labels ts and ts_c1024, score.py of 8090b8a0,
--decode timestral) minus our decode (b4 and b4_c1024) on the same heads of the 2 EMA-ramp runs.
`phase2_stops`: phase 2 of the width-192 run at its steps 10,000 and 80,000, against its start (the 80k save of
the width-192 run) and the 2 Timestral runs from scratch at the same step.
Sources: results/<run>/scores.csv, results/timestral_moirai_cov8h_d2z_terms.csv,
results/timestral_moirai_cov8h_d2z_32k_terms.csv and, for moirai_cov8h_d2z_32k at the context 32,768 at 80k,
results/timestral_w32768_d192h8_align_cov_rep0_phase2_d2z80k/stop_80k.md.
"""
import csv
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "results"
RAMP0 = "timestral_w8192_d192h8_align_cov_rep0_scratch_emaramp_d2z80k"
RAMP1 = "timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k"
FIXED = "timestral_w8192_d192h8_align_cov_rep0_scratch_d2z80k"
PHASE2 = "timestral_w32768_d192h8_align_cov_rep0_phase2_d2z80k"
STOPS = (10, 20, 40, 60, 80)
NOISE = (0.0186, 0.0105)
# moirai_cov8h_d2z_32k at step 80,000, at the context of 32,768 values: the table of
# results/timestral_w32768_d192h8_align_cov_rep0_phase2_d2z80k/stop_80k.md (no terms CSV has this context).
TS32_80K_AT_32768 = (0.7712, 0.5310)


def ours(run):
    """{(stop_k, decode): (GM-MASE, GM-CRPS)} of one of our runs."""
    with (RES / run / "scores.csv").open() as f:
        return {(int(r["stop_k"]), r["decode"]): (float(r["gm_mase"]), float(r["gm_crps"])) for r in csv.DictReader(f)}


def timestral(stem):
    """{stop_k: (GM-MASE, GM-CRPS)} of a Timestral run, all 97 configurations, context 8,192."""
    with (RES / f"{stem}.csv").open() as f:
        return {int(r["stop_k"]): (float(r["gm_mase"]), float(r["gm_crps"])) for r in csv.DictReader(f)
                if r["term"] == "all"}


def pair(v):
    return f"{v[0]:.4f} / {v[1]:.4f}" if v else "n/a"


def diff(a, b):
    """a minus b, with the minus sign of the report (U+2212)."""
    return (f"{a[0] - b[0]:+.4f} / {a[1] - b[1]:+.4f}".replace("-", "\u2212")) if a and b else "n/a"


def emaramp_table():
    r0, r1, fx, ts = ours(RAMP0), ours(RAMP1), ours(FIXED), timestral("timestral_moirai_cov8h_d2z_terms")
    rows = ["| Stop | No L_rep, EMA ramp 0.99995 to 1, 8,192 | No L_rep, EMA ramp 0.99995 to 1, 1,024 "
            "| L_rep 1, positive pair removed, EMA ramp 0.99995 to 1, 8,192 "
            "| L_rep 1, positive pair removed, EMA ramp 0.99995 to 1, 1,024 "
            "| The width-192 run, EMA fixed at 0.99995, 8,192 | The width-192 run, EMA fixed at 0.99995, 1,024 "
            "| moirai_cov8h_d2z, 8,192 |",
            "|---|---|---|---|---|---|---|---|"]
    for k in STOPS:
        cells = [r0[k, "b4"], r0[k, "b4_c1024"], r1[k, "b4"], r1[k, "b4_c1024"], fx[k, "b4"], fx[k, "b4_c1024"], ts[k]]
        rows.append(f"| {k}k | " + " | ".join(pair(c) for c in cells) + " |")
    rows += ["", "Each run minus moirai_cov8h_d2z at the same step, context 8,192:", "",
             "| Stop | No L_rep, EMA ramp 0.99995 to 1 | L_rep 1, positive pair removed, EMA ramp 0.99995 to 1 "
             "| The width-192 run, EMA fixed at 0.99995 |",
             "|---|---|---|---|"]
    for k in STOPS:
        rows.append(f"| {k}k | {diff(r0[k, 'b4'], ts[k])} | {diff(r1[k, 'b4'], ts[k])} | {diff(fx[k, 'b4'], ts[k])} |")
    rows += ["", "The differences between our runs at the same step and context:", "",
             "| Stop | Context | No L_rep: EMA ramp 0.99995 to 1 minus EMA fixed at 0.99995 "
             "| EMA ramp 0.99995 to 1: L_rep 1, positive pair removed, minus no L_rep |",
             "|---|---|---|---|"]
    for k in STOPS:
        for decode, context in (("b4", "8,192"), ("b4_c1024", "1,024")):
            rows.append(f"| {k}k | {context} | {diff(r0[k, decode], fx[k, decode])} | "
                        f"{diff(r1[k, decode], r0[k, decode])} |")
    return "\n".join(rows)


def decode_table():
    """The Timestral decode minus our decode, on the same head of each stop of the 2 EMA-ramp runs."""
    r0, r1 = ours(RAMP0), ours(RAMP1)
    rows = ["| Stop | Context | EMA ramp 0.99995 to 1 · no L_rep | EMA ramp 0.99995 to 1 · L_rep 1, positive pair removed |",
            "|---|---|---|---|"]
    for k in STOPS:
        for ts, b4, context in (("ts", "b4", "8,192"), ("ts_c1024", "b4_c1024", "1,024")):
            rows.append(f"| {k}k | {context} | {diff(r0[k, ts], r0[k, b4])} | {diff(r1[k, ts], r1[k, b4])} |")
    return "\n".join(rows)


def phase2_table():
    p2, fx = ours(PHASE2), ours(FIXED)
    ts8, ts32 = timestral("timestral_moirai_cov8h_d2z_terms"), timestral("timestral_moirai_cov8h_d2z_32k_terms")
    start = {"b4_c8192": fx[80, "b4"], "b4_c1024": fx[80, "b4_c1024"]}
    contexts = (("b4", "32,768"), ("b4_c8192", "8,192"), ("b4_c1024", "1,024"))

    def ts32_at(k, decode):
        if decode == "b4_c8192":
            return ts32[k]
        return TS32_80K_AT_32768 if (k, decode) == (80, "b4") else None

    rows = ["| Stop of phase 2 | Context | Phase 2 | The width-192 run at 80k (the start of phase 2) "
            "| moirai_cov8h_d2z_32k, same step | moirai_cov8h_d2z, same step |",
            "|---|---|---|---|---|---|"]
    for k in (10, 80):
        for decode, context in contexts:
            ts8_cell = ts8[k] if decode == "b4_c8192" else None
            rows.append(f"| {k}k | {context} | {pair(p2[k, decode])} | {pair(start.get(decode))} | "
                        f"{pair(ts32_at(k, decode))} | {pair(ts8_cell)} |")
    rows += ["", "Phase 2 minus each run at the same context:", "",
             "| Stop of phase 2 | Context | Minus the width-192 run at 80k | Minus moirai_cov8h_d2z_32k "
             "| Minus moirai_cov8h_d2z |",
             "|---|---|---|---|---|"]
    for k in (10, 80):
        for decode, context in contexts:
            ts8_cell = ts8[k] if decode == "b4_c8192" else None
            cells = [diff(p2[k, decode], start.get(decode)), diff(p2[k, decode], ts32_at(k, decode)),
                     diff(p2[k, decode], ts8_cell)]
            if set(cells) != {"n/a"}:
                rows.append(f"| {k}k | {context} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


if __name__ == "__main__":
    print(emaramp_table(), "", decode_table(), "", phase2_table(), sep="\n")
