"""cf#513, 2026-12-24 (run_box_bk_l9fixed_brief.md): the means of L_align (the column l_align) and of SIGReg on h (sigreg_h) over the 1,000
steps before a step k (the steps k - 999 to k), for [L9-Fixed] and for [L9], from the losses CSV files of each run on elisa
($CF/<run>/checkpoints/<run>[_r<n>]_losses.csv: for a step in 2 files, the newest start wins). Also the means of the loss and of L_rep.
One line for each step k that both runs have in full. Exit code 1: no such step.
    python3 means_bk.py 5 10 20
"""
import csv
import glob
import re
import sys

CF = "/home/jupyter/cf_runs/cf-513"
RUNS = {"[L9-Fixed]": "timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k",
        "[L9]": "timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z130k"}
COLS = ("l_align", "sigreg_h", "loss", "l_rep")


def rows_of(run):
    def start(path):
        m = re.search(r"_r(\d+)_losses\.csv$", path)
        return int(m.group(1)) if m else 1
    rows = {}
    for f in sorted(glob.glob(f"{CF}/{run}/checkpoints/{run}*_losses.csv"), key=start):
        if not re.fullmatch(re.escape(run) + r"(_r\d+)?_losses\.csv", f.split("/")[-1]):
            continue
        for r in csv.DictReader(open(f)):
            rows[int(r["step"])] = r
    return rows


data = {name: rows_of(run) for name, run in RUNS.items()}
done = 0
for k in map(int, sys.argv[1:]):
    steps = range(k * 1000 - 999, k * 1000 + 1)
    if not all(all(s in rows for s in steps) for rows in data.values()):
        print(f"{k}k: not all 1,000 steps in both runs yet")
        continue
    mean = {name: {c: sum(float(rows[s][c]) for s in steps) / 1000 for c in COLS} for name, rows in data.items()}
    a, b = mean["[L9-Fixed]"], mean["[L9]"]
    print(f"{k}k (steps {k * 1000 - 999} to {k * 1000}): L_align {a['l_align']:.4f} vs [L9] {b['l_align']:.4f} "
          f"({100 * (a['l_align'] / b['l_align'] - 1):+.1f} %); SIGReg on h {a['sigreg_h']:.4f} vs {b['sigreg_h']:.4f} "
          f"({100 * (a['sigreg_h'] / b['sigreg_h'] - 1):+.1f} %); loss {a['loss']:.2f} vs {b['loss']:.2f}; L_rep {a['l_rep']:.4f} vs "
          f"{b['l_rep']:.4f}")
    done += 1
sys.exit(0 if done else 1)
