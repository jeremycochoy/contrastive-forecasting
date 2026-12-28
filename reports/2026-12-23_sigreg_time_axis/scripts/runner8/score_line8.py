"""cf#528 λ=1/100: one line for each score of lambda100 that has ended on the box (eval/<k>k/<label>_33e5df3d/end = ok: the score
code is /workspace/code_33e5df3d of score.env), with the scores of RSphere λ=1/10 and of run 3b (RSphere λ=1/41) at the same stop
and context (results/<run>/scores.csv of the PR), for the messages to the cf#528 orchestrator (run_brief_lambda100.md: "Send me
each score as it comes (only me)"). score_line7.py of runner7 with the run of lambda100 and the λ=1/10 column.
With --new, only the scores that logs/scores_sent.tsv does not have. With --record, it adds the printed scores to that file.
    python3 score_line8.py [--new] [--record]
"""
import csv
import os
import subprocess
import sys
import time

W = os.path.dirname(os.path.abspath(__file__))
RUN = "timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_lambda0p01_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k"
R10 = "timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_lalign9_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k"
R3B = "timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k"
REF = f"/tmp/contrastive-forecasting-528/reports/2026-12-23_sigreg_time_axis/results/{R3B}/scores.csv"
REF10 = f"/tmp/contrastive-forecasting-528/reports/2026-12-23_sigreg_time_axis/results/{R10}/scores.csv"
CONTEXT = {"ts": "32,768", "ts_c8192": "8,192", "ts_c1024": "1,024"}
SENT = os.path.join(W, "logs", "scores_sent.tsv")


def box():
    env = {}
    for line in open(os.path.join(W, "box.env")):
        k, _, v = line.strip().partition("=")
        env[k] = v
    return env


def main(new, record):
    b = box()
    o = ["-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-o", "ConnectTimeout=20", "-o", "BatchMode=yes",
         "-o", "LogLevel=ERROR"]
    cmd = (f"cd /workspace/cf528/{RUN}/eval 2> /dev/null && for e in */*_33e5df3d/end; do [ \"$(cat $e)\" = ok ] || continue; "
           "d=${e%/end}; echo \"== $d\"; grep -E '^GM-(MASE|CRPS) \\(97 configs\\)' $d/gift_eval_results/summary.txt; done")
    out = subprocess.run(["timeout", "60", "ssh", "-n", *o, "-p", b["P"], b["B"], cmd], capture_output=True, text=True).stdout
    got, cur = {}, None
    for line in out.splitlines():
        if line.startswith("== "):
            k, label = line[3:].split("/")
            cur = (int(k[:-1]), label[: -len("_33e5df3d")])
            got[cur] = {}
        elif cur and line.startswith("GM-"):
            got[cur][line.split()[0]] = float(line.split()[-1])
    ref = {(int(r["stop_k"]), r["decode"]): (float(r["gm_mase"]), float(r["gm_crps"])) for r in csv.DictReader(open(REF))}
    ref10 = {(int(r["stop_k"]), r["decode"]): (float(r["gm_mase"]), float(r["gm_crps"])) for r in csv.DictReader(open(REF10))}
    sent = set()
    if os.path.exists(SENT):
        sent = {(int(r[2][:-1]), r[3]) for r in csv.reader(open(SENT), delimiter="\t") if len(r) >= 4}
    order = {"ts": 0, "ts_c8192": 1, "ts_c1024": 2}
    rows = []
    for key in sorted(got, key=lambda t: (t[0], order.get(t[1], 9))):
        if new and key in sent:
            continue
        m, c = got[key].get("GM-MASE"), got[key].get("GM-CRPS")
        rm, rc = ref.get(key, (None, None))
        tm, tc = ref10.get(key, (None, None))
        k, label = key
        print(f"{k}k, context {CONTEXT.get(label, label)} ({label}): GM-MASE {m:.4f}, GM-CRPS {c:.4f}"
              + (f" (λ=1/10: {tm:.4f}, {tc:.4f}" if tm is not None else " (")
              + (f"; run 3b, λ=1/41: {rm:.4f}, {rc:.4f})" if rm is not None else ")"))
        rows.append((time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()), "lambda100", f"{k}k", label, f"{m:.4f}", f"{c:.4f}"))
    if record and rows:
        with open(SENT, "a") as f:
            for r in rows:
                f.write("\t".join(r) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main("--new" in sys.argv, "--record" in sys.argv))
