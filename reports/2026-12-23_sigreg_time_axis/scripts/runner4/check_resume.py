"""cf#528 3Sphere (run_brief_4runs.md, run 1: "Check at the start: the trainer reads step 50,000 and its optimizer state, and the
first losses near 50k equal the level of run 3b near 50k"). It reads the losses CSV of run 3b (cf-528d) and that of the resume
(<run>_r2_losses.csv on cf-528e), and prints:
  1. the first row of the resume: its step (50,001) and its rows of the stream (hf_rows_consumed, synth_rows_consumed) against
     the record of the 50k optimizer file of run 3b (the rows before step 50,001).
  2. the mean and the std of each loss term over run 3b steps 49,001 to 50,000, over run 3b steps 50,001 to 50,119 (the steps
     after the 50k save, before its stop), and over the first N steps of the resume.
    python3 check_resume.py <CSV of run 3b> <CSV of the resume> <50k optimizer file> [N]
"""
import csv
import statistics
import sys

import torch

old_csv, new_csv, opt = sys.argv[1:4]
N = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
TERMS = ("loss", "l_align", "sigreg_e", "sigreg_t", "sigreg_batch", "sigreg_residual")


def rows(path):
    with open(path) as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


old, new = rows(old_csv), rows(new_csv)
st = torch.load(opt, map_location="cpu", weights_only=False)
first = new[0]
print(f"1. the 50k optimizer file: step {st['step']}, hf_rows_consumed {st['hf_rows_consumed']}, synth_rows_consumed "
      f"{st['synth_rows_consumed']}")
print(f"   the first row of the resume: step {first['step']:.0f}, hf_rows_consumed {first['hf_rows_consumed']:.0f}, "
      f"synth_rows_consumed {first['synth_rows_consumed']:.0f}")
o50 = next((r for r in old if r["step"] == 50001), None)
if o50:
    print(f"   run 3b step 50,001 (cf-528d): hf_rows_consumed {o50['hf_rows_consumed']:.0f}, synth_rows_consumed "
          f"{o50['synth_rows_consumed']:.0f}")
ok_step = first["step"] == st["step"] + 1
print(f"   the resume starts at step {st['step'] + 1}: {'yes' if ok_step else 'NO'}")
spans = [("run 3b 49,001-50,000", [r for r in old if 49001 <= r["step"] <= 50000]),
         ("run 3b 50,001-50,119", [r for r in old if 50001 <= r["step"]]),
         (f"resume 50,001-{50000 + min(N, len(new)):,}", new[:N])]
print("2. the mean (std) of each term")
print("   " + " | ".join(f"{t:>18}" for t in ("span", "steps") + TERMS))
for name, rs in spans:
    cells = [f"{name:>18}", f"{len(rs):>18}"]
    for t in TERMS:
        v = [r[t] for r in rs if t in r]
        cells.append(f"{statistics.mean(v):9.4f} ({statistics.pstdev(v):6.3f})" if v else f"{'-':>18}")
    print("   " + " | ".join(cells))
