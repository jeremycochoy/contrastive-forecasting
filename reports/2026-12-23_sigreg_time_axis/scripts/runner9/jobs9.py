"""cf#528 λ=1/100, the 4 missing stops (run_brief_lambda100_stops.md, "The queue: one GPU"): the GPU queue of runner9. It imports
jobs8.py of runner8 (scripts/runner8/jobs8.py, md5 6e1baa35, in this folder) and changes these parts:
  1. jobs9.json, events.log of this folder, and the log prefix jobs9.
  2. No trainer: a run with "trainer": false has its trainer end (the saves of runner8 are in its folder).
  3. The head gate ("head_gate": true. The brief: "Read the credit before each head"): a head slot starts the next head of
     "head_order" only when heads/<k>k.head_go exists (heads9.sh of elisa writes it after the credit read). Until then the head
     slot starts no job (no score in the place of the head). One event HEADS WAIT for each stop that waits.
  4. The cost guard before each head: total at the end = the USD so far + the price x (each head not done x (the head hours +
     gap_h) + last_scores_h + end_h). The head hours: the wall time of the newest done head, else the default of jobs9.json.
     Above limit_usd: the files logs/heads_stopped and HOLD (the runner sends the numbers and waits for the answer).
  5. "tail_slots": score slots that start a score only when no head runs and no head can start (the 3 scores of the last stop
     at once). The other score slots run one score next to a head (a head holds about 24.8 GB, a score up to 3.3 GB).
  6. The alarms of the heads: ALARM NAN at the first line "NaN/Inf loss detected" of a head log (train_head.py skips such a
     batch, thus its losses CSV has no NaN row), and ALARM STALL when the log of a running head has no new line for 10 min.
  7. The heartbeat: the last step line of each running head.
    cd /workspace/runner9 && JOBS_SLEEP=20 setsid -f nohup python3 jobs9.py >> jobs9.log 2>&1 < /dev/null
"""
import glob
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jobs8 as J  # noqa: E402

J.HERE = HERE
TAIL_SLOTS = set()
HEAD_GATE = []
WAITED = set()
HEAD_STATE = {}
NAN_TEXT = "NaN/Inf loss detected"


def log(text):
    print(f"{J.now()} jobs9: {text}", flush=True)


def runs():
    conf = json.load(open(os.path.join(HERE, "jobs9.json")))
    J.SLOT_GPU.clear(); J.SLOT_GPU.update({str(k): int(v) for k, v in conf.get("slot_gpu", {}).items()})
    TAIL_SLOTS.clear(); TAIL_SLOTS.update(int(x) for x in conf.get("tail_slots", []))
    J.SCORE_SLOTS.clear(); J.SCORE_SLOTS.update([int(x) for x in conf.get("score_slots", [])] + list(TAIL_SLOTS))
    J.GUARD.clear(); J.GUARD.update(conf.get("guard", {}))
    J.HEAD_ORDER[:] = [int(x) for x in conf.get("head_order", [])]
    J.SCORE_GATE[:] = [True] if conf.get("score_gate") else []
    HEAD_GATE[:] = [True] if conf.get("head_gate") else []
    out = []
    for r in conf["runs"]:
        r = dict(r)
        r["run"] = J.env_of(os.path.join(r["dir"], "run.env"), "RUN")
        code = J.env_of(os.path.join(r["dir"], "score.env"), "SCORE_CODE")
        r["sha"] = os.path.basename(code).replace("code_", "")[:8]
        out.append(r)
    return conf.get("gpus", [0]), out


_trainer_ended = J.trainer_ended


def trainer_ended(run):
    return run.get("trainer") is False or _trainer_ended(run)


def ordered(run):
    return sorted(run["stops"], key=lambda k: J.HEAD_ORDER.index(k) if k in J.HEAD_ORDER else len(J.HEAD_ORDER))


def next_head(all_runs):
    """(run, k) of the first head of the order that can still start (its save, no done head, no claim, no guard stop)."""
    for run in all_runs:
        if J.heads_stopped(run):
            continue
        for k in ordered(run):
            if J.save_of(run, k) and not J.head_done(run, k) and not J.claimed(run, f"head_{k}k"):
                return run, k
    return None


def head_running(gpus):
    return any(j and j[1] == "head" and J.alive(int(j[4])) for j in (J.gpu_job(g) for g in gpus))


_pick = J.pick


def pick(g, gpus, all_runs):
    if g in TAIL_SLOTS and (head_running(gpus) or next_head(all_runs)):
        return False
    if g not in J.SCORE_SLOTS and HEAD_GATE:
        nxt = next_head(all_runs)
        if nxt and not os.path.exists(os.path.join(nxt[0]["dir"], "heads", f"{nxt[1]}k.head_go")):
            if (nxt[0]["tag"], nxt[1]) not in WAITED:
                WAITED.add((nxt[0]["tag"], nxt[1]))
                J.ev(nxt[0], f"HEADS WAIT {nxt[1]}k: no heads/{nxt[1]}k.head_go (heads9.sh of elisa: the credit before the head)")
            return False
    return _pick(g, gpus, all_runs)


def head_guard(run, k):
    """True when the head of stop k may start. One event at each decision."""
    G = J.GUARD
    if not G:
        return True
    if J.heads_stopped(run):
        return False
    t = time.time()
    so_far = J.spent_usd(t)
    price = float(sorted(G["prices"])[-1][1])
    left = [s for s in run["stops"] if not J.head_done(run, s)]
    hw = J.head_wall(run)
    head_h, why = (hw[0], f"the wall time of the {hw[1]}k head") if hw else (G["head_h"], "the default")
    rest_h = len(left) * (head_h + G["gap_h"]) + G["last_scores_h"] + G["end_h"]
    total = so_far + price * rest_h
    line = (f"HEAD GUARD {k}k: so far {so_far:.2f} USD ({G.get('extra_usd', 0.0)} USD of the earlier boxes + this box "
            f"{(t - J.utc(G['rent_utc'])) / 3600:.2f} h); the rest at {price} USD/h: {len(left)} heads x ({head_h:.2f} h, {why}, "
            f"+ {G['gap_h']} h), the last 3 scores {G['last_scores_h']} h, the end {G['end_h']} h: total at the end {total:.2f} USD")
    if total <= G["limit_usd"]:
        J.ev(run, f"{line} <= {G['limit_usd']}: start")
        return True
    with open(os.path.join(run["dir"], "logs", "heads_stopped"), "w") as f:
        f.write(f"{J.now()} {line} > {G['limit_usd']}\n")
    with open(os.path.join(HERE, "HOLD"), "a") as f:
        f.write(f"{J.now()} the cost guard of the {k}k head\n")
    J.ev(run, f"{line} > {G['limit_usd']}: NO MORE HEADS (file HOLD: the runner sends the numbers and waits for the answer)")
    return False


_alarms = J.alarms


def alarms(run, gpus):
    _alarms(run, gpus)
    st = HEAD_STATE.setdefault(run["tag"], {"nan": set(), "stall": {}})
    for f in sorted(glob.glob(os.path.join(run["dir"], "logs", "head_*k.log"))):
        if f in st["nan"]:
            continue
        bad = [l for l in J.read(f).splitlines() if NAN_TEXT in l]
        if bad:
            st["nan"].add(f)
            J.ev(run, f"ALARM NAN in {os.path.basename(f)}: {bad[0].strip()[:200]} (the stop rule: the runner stops the head)")
    for g in gpus:
        j = J.gpu_job(g)
        if j and j[1] == "head" and J.alive(int(j[4])):
            f = os.path.join(run["dir"], "logs", f"head_{j[2]}k.log")
            m = J.mtime(f)
            if m and time.time() - m >= 600 and st["stall"].get(f) != m:
                st["stall"][f] = m
                J.ev(run, f"ALARM STALL: no new line in {os.path.basename(f)} for 10 min")


def heartbeat(gpus, all_runs):
    parts = []
    for run in all_runs:
        for g in gpus:
            j = J.gpu_job(g)
            if j and j[1] == "head":
                steps = [l.strip() for l in J.read(os.path.join(run["dir"], "logs", f"head_{j[2]}k.log")).splitlines()
                         if re.match(r"^\[ *[0-9]+\] loss=", l)]
                parts.append(f"{run['tag']} head {j[2]}k: {steps[-1] if steps else 'no step line yet'}")
        logs = glob.glob(os.path.join(run["dir"], "logs", "head_*k.log"))
        parts.append(f"{run['tag']} heads done {len([k for k in run['stops'] if J.head_done(run, k)])} of {len(run['stops'])}, "
                     f"failed range reads {sum(J.read(f).count('range read ') for f in logs)}, NaN lines "
                     f"{sum(J.read(f).count(NAN_TEXT) for f in logs)}")
    smi = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.replace(" ", "").split()
    jobs = "; ".join(f"slot {g}: {' '.join(J.gpu_job(g)[:4]) if J.gpu_job(g) else 'free'}" for g in gpus)
    log(f"heartbeat: {'; '.join(parts)}; GPU index,use %,MiB: {' '.join(smi)}; {jobs}")


J.log, J.runs, J.trainer_ended, J.pick, J.head_guard, J.alarms, J.heartbeat = (
    log, runs, trainer_ended, pick, head_guard, alarms, heartbeat)

if __name__ == "__main__":
    sys.exit(J.main())
