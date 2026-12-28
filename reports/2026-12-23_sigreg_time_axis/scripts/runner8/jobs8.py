"""cf#528 λ=1/100 (run_brief_lambda100.md, "The queue: one GPU"): the GPU queue and the alarms of lambda100 on cf-528n (1 x RTX
5090, on demand). jobs7.py of runner7 with its own file names (jobs8.json, jobs8.log, the prefix "jobs8") and 2 changes:
  - The score gate (jobs8.json "score_gate": true. The cf#528 orchestrator, 2026-12-28 13:5x UTC: "right after the 80k head ends,
    copy the head to elisa and to S3, before the scores" and "before the scores, read the credit"): a score of stop k starts only
    when the file heads/<k>k.scores_go of the run folder exists. scores_gate8.sh of elisa writes it after the md5 and S3 checks
    of the final pair of the head, and after the credit read. One event SCORES WAIT when a done head waits for its gate.
  - A stop of the cost guard (head_guard) writes the file HOLD of this folder too (the brief: "If the total at the end can go
    above 5.5 USD, send me the numbers first and wait for my answer"). Thus the queue does not end, and end8.sh does not destroy
    the box, before the answer of the orchestrator, and run_end writes no logs/run.end. The runner then removes
    logs/heads_stopped and raises "limit_usd" of jobs8.json (the head starts), or removes HOLD (no head: RUN END, QUEUE END).
jobs8.json: slot 0 = GPU 0 (the trainer, then the 80k head, then a score), slots 1 and 2 = score-only slots on GPU 0, thus the
3 scores of 80k at once after the head (a score holds up to 3.3 GB). The trainer alone on GPU 0 (as jobs7.py).
The text of runner7:
cf#528 λ=1/10 (run_brief_lambda10.md, "The queue: one GPU"): the GPU queue and the alarms of lambda10 on cf-528j (1 x RTX 5090).
jobs6.py of runner6 with its own file names (jobs7.json, jobs7.log, the prefix "jobs7") and 3 changes:
  - jobs7.json: slot 0 = GPU 0 (the trainer, then the heads, then the last scores), slot 1 = a score-only slot on GPU 0 (a head
    holds about 24.8 GB and a score 1.0 to 3.3 GB: they fit in 32.6 GB). Thus the heads go one at a time on slot 0, and the 3
    scores of a stop go next to the next head.
  - The brief: "The trainer alone on GPU 0. Never a head next to the trainer". A score slot starts no job while a trainer runs on
    its GPU (trainer_on): a head slot is the slot of the trainer, so it starts no head while the trainer runs.
  - The run reads the Hub stream (no local copy): the TCP peers of the trainer and of the heads are the stream. net_check.log
    keeps the peers of each job. ALARM NET comes only for a score.py job with a TCP peer on another host (a score reads local
    files).
    The heartbeat also gives the count of the failed range reads of the stream ("range read ... failed") in train.log and in
    the head logs.
  - The cf#528 orchestrator, 2026-12-27 10:3x UTC (plan C): the heads in the order of jobs7.json "head_order" (plan C: 80k,
    40k, 10k, 20k, 60k. On cf-528m: 80k, 60k, 40k, 20k, 10k), and a cost guard before each head (head_guard). The total of the
    guard is the USD so far (the prices of jobs7.json "guard", from the rent) plus the price now x the hours of 3 parts:
      - this head: the wall time of the earlier head, or for the first head the rate of the stream test,
      - its 3 scores: the wall time of the scores of an earlier stop, or a default,
      - end_h: the last scores, the copies and the destroy.
    Above limit_usd: no more heads (logs/heads_stopped). The saves of each stop still go to elisa and S3 (pull7.sh), thus a
    later box can score the other stops.
The text of runner6:
cf#528 RSphere λ=1/41 at c = 1.44 (run_brief_c144.md): the GPU queue and the alarms of c144 on cf-528i (2 x RTX 5090).
jobs5.py of runner5 with its own file names (jobs6.json, jobs6.log, the prefix "jobs6"). No other change. jobs6.json: slot 0 =
GPU 0 (the trainer, then heads and scores), slot 1 = GPU 1 (heads first, then scores), slot 2 = a score-only slot on GPU 1
(a head holds about 25.2 GB and a score 1.0 to 3.3 GB: together 28.5 GB of 32.6 GB, as on cf-528h). The text of runner5:
cf#528 L_align 1 (run_brief_lalign1.md): the GPU queue and the alarms of 3Sphere@1 and 3Clean@1 on cf-528h (4 x RTX 5090).
jobs4.py of runner4 with score-only slots (jobs5.json "score_slots"): a slot of that list starts only scores. A score holds
1.0 to 3.3 GB (cf-528f), thus a score slot on the GPU of a head (about 25.2 GB) fits in 32.6 GB, and each stop gets its 3 scores
at once (the brief: "at each stop the head and the 3 scores, at once, as the saves come"). With score slots, the other slots
start a head first, then a score. The slots go in the order of "gpus": the score slots first. The text of runner4:
cf#528 4 runs (run_brief_4runs.md): the GPU queue and the alarms of the runs on cf-528e (4 GPUs). jobs_box.sh of runs 1 to 3c
(one run on 2 GPUs: scripts/runner3c/) for several run folders on 4 GPUs. One job at a time on each GPU. The jobs: the trainer of
a run (supervise.sh, with stop_at.sh and oom_guard.sh), the head of one stop (follow_heads.sh with STOPS=<k>) and one score
(score_one.sh <k> <label>): the scripts of [S64] in each run folder, unchanged.
  - The runs: jobs5.json of this folder (read again each minute): for each run its tag, its folder, its stops, the stops of its
    group ("first") and the GPU of its trainer (null: the first free GPU, GPU 3 first). "slot_gpu" (optional, cf-528g): the
    physical GPU of a slot, thus a GPU of 96 GB runs the jobs of several slots at once. With no entry, a slot is its GPU.
  - A trainer starts when the file go of its folder exists (start4.sh writes it after the checks of the run).
  - The order on a free GPU (the brief: "the 3 trainers first, one GPU each. Then the heads and the scores, first those of
    3Sphere (60k, 80k), then those of the 2 runs of cf#513 at 10k and 20k as soon as they exist"):
      1. a trainer with a go and no start.
      2. the stops of group 0 (3Sphere 60k, 80k), stop by stop: the head, then the scores ts, ts_c8192, ts_c1024.
      3. the stops of group 1 (the 2 runs of cf#513 at 10k, then at 20k), the same.
      4. the other stops, in the order of their saves: the score ts of a done head, then a head, then the other scores (v2 of
         jobs_box.sh: each stop gives its main score early).
    A head starts 30 s or more after the write of the optimizer file of its save (the trainer writes the pair).
  - The state of each run stays in its folder, as with jobs_box.sh: heads/<k>k.done, eval/<k>k/<label>_<sha8>/end, and the
    claims logs/claims/<job> (a job starts one time. A failed job stays failed: the runner decides). Thus a new start of this
    script continues. The state of each GPU: gpu<g>.job of this folder ("<tag> <kind> <k> <label> <pid>"), then gpu<g>.last.
  - Each minute, the alarms of each run: an EMERGENCY save, a nan or inf value in the last 50 rows of the losses CSV (the stop
    rule), a new start of the trainer, an out-of-memory line, no new CSV row for 10 min. Each 10 min: a heartbeat line and a
    line of net_check.log (the TCP peers of the python3 jobs on other hosts: none, the data is local).
  - The events go to events.log of this folder and to logs/events.log of the run folder. When no job of a run runs and no job
    of it can start after the end of its trainer: "RUN END <tag>". The script ends when each run has its RUN END and the file
    HOLD of this folder does not exist (HOLD: 3Clean can come).
    cd /workspace/runner7 && setsid -f nohup python3 jobs7.py >> jobs7.log 2>&1 < /dev/null
(runner8: cd /workspace/runner8 && setsid -f nohup python3 jobs8.py >> jobs8.log 2>&1 < /dev/null)
"""
import calendar
import glob
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LABELS = ("ts", "ts_c8192", "ts_c1024")
SLEEP = int(os.environ.get("JOBS_SLEEP", "60"))
AGE = int(os.environ.get("JOBS_AGE", "30"))
PROCS = {}  # pid -> Popen of the jobs that this process started


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def log(text):
    print(f"{now()} jobs8: {text}", flush=True)


def ev(run, text):
    line = f"{now()} [{run['tag'] if run else '-'}] {text}"
    with open(os.path.join(HERE, "events.log"), "a") as f:
        f.write(line + "\n")
    if run:
        os.makedirs(os.path.join(run["dir"], "logs"), exist_ok=True)
        with open(os.path.join(run["dir"], "logs", "events.log"), "a") as f:
            f.write(f"{now()} {text}\n")
    log("EVENT " + line[21:])


def env_of(path, name):
    return subprocess.run(["bash", "-c", 'source "$1" > /dev/null 2>&1; printf %s "${!2}"', "_", path, name],
                          capture_output=True, text=True).stdout


def runs():
    conf = json.load(open(os.path.join(HERE, "jobs8.json")))
    SLOT_GPU.clear(); SLOT_GPU.update({str(k): int(v) for k, v in conf.get("slot_gpu", {}).items()})
    SCORE_SLOTS.clear(); SCORE_SLOTS.update(int(x) for x in conf.get("score_slots", []))
    GUARD.clear(); GUARD.update(conf.get("guard", {}))
    HEAD_ORDER[:] = [int(x) for x in conf.get("head_order", [])]
    SCORE_GATE[:] = [True] if conf.get("score_gate") else []
    out = []
    for r in conf["runs"]:
        r = dict(r)
        r["run"] = env_of(os.path.join(r["dir"], "run.env"), "RUN")
        code = env_of(os.path.join(r["dir"], "score.env"), "SCORE_CODE")
        r["sha"] = os.path.basename(code).replace("code_", "")[:8]
        out.append(r)
    return conf.get("gpus", [0, 1, 2, 3]), out


def read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return ""


def save_of(run, k):
    """The whole save of stop k (the newest start), or None: follow_heads.sh and jobs_box.sh."""
    ck = os.path.join(run["dir"], "checkpoints")
    restarts = sorted(glob.glob(os.path.join(ck, f"{glob.escape(run['run'])}_r[0-9]*_{k}k_optimizer.pth")), reverse=True)
    for f in restarts + [os.path.join(ck, f"{run['run']}_{k}k_optimizer.pth")]:
        if os.path.exists(f):
            return f[: -len("_optimizer.pth")] + ".pth"
    return None


def head_done(run, k):
    return bool(read(os.path.join(run["dir"], "heads", f"{k}k.done")))


def claimed(run, job):
    return os.path.exists(os.path.join(run["dir"], "logs", "claims", job))


def claim(run, job, g):
    d = os.path.join(run["dir"], "logs", "claims")
    os.makedirs(d, exist_ok=True)
    try:
        fd = os.open(os.path.join(d, job), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, f"{now()} GPU {g}\n".encode())
    os.close(fd)
    return True


def alive(pid):
    if pid in PROCS:
        return PROCS[pid].poll() is None
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:  # a zombie of another parent is not a running job
        return read(f"/proc/{pid}/stat").split(") ")[-1][:1] != "Z"
    except Exception:
        return True


def gpu_job(g):
    t = read(os.path.join(HERE, f"gpu{g}.job")).split()
    return t if len(t) == 5 else None


def busy(g):
    j = gpu_job(g)
    return bool(j) and alive(int(j[4]))


SCORE_SLOTS = set()  # the slots that start only scores (jobs5.json "score_slots", cf-528h)
SLOT_GPU = {}  # slot -> physical GPU (jobs5.json "slot_gpu". cf-528g: 3 slots on GPU 1 of 96 GB). No entry: the slot is the GPU.


def phys(g):
    return SLOT_GPU.get(str(g), g)


def spawn(run, args, logname, g, extra_env=None):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(phys(g)), CUDA_DEVICE_ORDER="PCI_BUS_ID", **(extra_env or {}))
    os.makedirs(os.path.join(run["dir"], "logs"), exist_ok=True)
    out = open(os.path.join(run["dir"], "logs", logname), "a")
    p = subprocess.Popen(args, cwd=run["dir"], env=env, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True)
    out.close()
    PROCS[p.pid] = p
    return p.pid


def set_job(g, run, kind, k, label, pid):
    with open(os.path.join(HERE, f"gpu{g}.job.tmp"), "w") as f:
        f.write(f"{run['tag']} {kind} {k} {label} {pid}\n")
    os.replace(os.path.join(HERE, f"gpu{g}.job.tmp"), os.path.join(HERE, f"gpu{g}.job"))


def start_trainer(run, g):
    pid = spawn(run, ["bash", "supervise.sh"], "supervise.log", g)
    spawn(run, ["bash", "stop_at.sh"], "stop_at.log", g)
    spawn(run, ["bash", "oom_guard.sh"], "oom_guard.log", g)
    with open(os.path.join(run["dir"], "logs", "trainer.gpu"), "w") as f:
        f.write(f"{g} {now()} {pid}\n")
    set_job(g, run, "trainer", "-", "-", pid)
    ev(run, f"TRAINER START on GPU {phys(g)}{'' if phys(g) == g else f' (slot {g})'}: supervise.sh pid {pid} (with stop_at.sh and oom_guard.sh)")
    return True


def start_head(run, k, g):
    if head_done(run, k) or claimed(run, f"head_{k}k") or heads_stopped(run):
        return False
    save = save_of(run, k)
    if not save:
        return False
    if time.time() - os.stat(save[:-4] + "_optimizer.pth").st_mtime < AGE:
        return False
    if not head_guard(run, k):
        return False
    if not claim(run, f"head_{k}k", g):
        return False
    pid = spawn(run, ["bash", "follow_heads.sh"], "follow_heads.log", g, {"STOPS": str(k)})
    set_job(g, run, "head", k, "-", pid)
    ev(run, f"HEAD START {k}k on GPU {phys(g)}{'' if phys(g) == g else f' (slot {g})'}: {os.path.basename(save)} (follow_heads.sh, pid {pid})")
    return True


def start_score(run, k, label, g):
    if not head_done(run, k) or claimed(run, f"score_{k}k_{label}"):
        return False
    if SCORE_GATE and not os.path.exists(os.path.join(run["dir"], "heads", f"{k}k.scores_go")):
        key = (run["tag"], k)
        if key not in GATE_SEEN:   # runner8: one event for each stop that waits
            GATE_SEEN.add(key)
            ev(run, f"SCORES WAIT {k}k: no heads/{k}k.scores_go (scores_gate8.sh of elisa: the head on elisa and in S3, the credit)")
        return False
    if not claim(run, f"score_{k}k_{label}", g):
        return False
    pid = spawn(run, ["bash", "score_one.sh", str(k), label], "score_loop.log", g)
    set_job(g, run, "score", k, label, pid)
    ev(run, f"SCORE START {k}k {label} on GPU {phys(g)}{'' if phys(g) == g else f' (slot {g})'} (score_one.sh, pid {pid})")
    return True


def try_job(run, k, what, g):
    return start_head(run, k, g) if what == "head" else start_score(run, k, what, g)


GUARD = {}   # jobs8.json "guard" (read each minute by runs())
HEAD_ORDER = []   # jobs8.json "head_order"
SCORE_GATE = []   # runner8: jobs8.json "score_gate" (a list of one bool, read each minute by runs())
GATE_SEEN = set()   # runner8: the (tag, stop) of the SCORES WAIT events


def utc(text):
    return calendar.timegm(time.strptime(text, "%Y-%m-%dT%H:%M:%SZ"))


def spent_usd(t):
    """The USD of the run up to the time t: GUARD["extra_usd"] (the boxes of the run before this box, destroyed: their spent
    USD), and this box from its rent with the prices of GUARD["prices"] ([UTC, USD/h] from that time on)."""
    pts = sorted((utc(u), float(v)) for u, v in GUARD["prices"])
    total = float(GUARD.get("extra_usd", 0.0))
    for i, (u, v) in enumerate(pts):
        end = min(pts[i + 1][0] if i + 1 < len(pts) else t, t)
        total += max(0.0, end - u) / 3600 * v
    return total


def heads_stopped(run):
    return os.path.exists(os.path.join(run["dir"], "logs", "heads_stopped"))


def mtime(path):
    try:
        return os.stat(path).st_mtime
    except OSError:
        return None


def head_wall(run):
    """(hours, stop) of the newest done head: from its claim to its file <k>k.done. None with no done head."""
    best = None
    for k in run["stops"]:
        c, d = mtime(os.path.join(run["dir"], "logs", "claims", f"head_{k}k")), mtime(os.path.join(run["dir"], "heads", f"{k}k.done"))
        if c and d and head_done(run, k) and (best is None or d > best[2]):
            best = ((d - c) / 3600, k, d)
    return best[:2] if best else None


def scores_wall(run):
    """(hours, stop) of the newest stop with its 3 scores ended: from its first score claim to its last end file. None if none."""
    best = None
    for k in run["stops"]:
        starts = [mtime(os.path.join(run["dir"], "logs", "claims", f"score_{k}k_{l}")) for l in LABELS]
        ends = [mtime(os.path.join(run["dir"], "eval", f"{k}k", f"{l}_{run['sha']}", "end")) for l in LABELS]
        if all(starts) and all(ends) and (best is None or max(ends) > best[2]):
            best = ((max(ends) - min(starts)) / 3600, k, max(ends))
    return best[:2] if best else None


def head_guard(run, k):
    """True when the head of stop k may start (the cost guard of the cf#528 orchestrator). It writes an event at each decision."""
    if not GUARD:
        return True
    if heads_stopped(run):
        return False
    t = time.time()
    so_far = spent_usd(t)
    price = float(sorted(GUARD["prices"])[-1][1])
    hw = head_wall(run)
    head_h, head_why = (hw[0], f"the wall time of the {hw[1]}k head") if hw else (
        GUARD["head_steps"] / GUARD["first_head_rate"] / 3600 + GUARD["head_start_h"],
        f"the stream test, {GUARD['first_head_rate']} steps/s, + {GUARD['head_start_h']} h")
    sw = scores_wall(run)
    sc_h, sc_why = (sw[0], f"the wall time of the {sw[1]}k scores") if sw else (GUARD["scores_h"], "the default")
    total = so_far + price * (head_h + sc_h + GUARD["end_h"])
    line = (f"HEAD GUARD {k}k: so far {so_far:.2f} USD ({GUARD.get('extra_usd', 0.0)} USD of the earlier boxes + this box "
            f"{(t - utc(GUARD['rent_utc'])) / 3600:.2f} h), at {price} USD/h: the head "
            f"{head_h:.2f} h ({head_why}), its 3 scores {sc_h:.2f} h ({sc_why}), the end {GUARD['end_h']} h: total {total:.2f} USD")
    if total <= GUARD["limit_usd"]:
        ev(run, f"{line} <= {GUARD['limit_usd']}: start")
        return True
    with open(os.path.join(run["dir"], "logs", "heads_stopped"), "w") as f:
        f.write(f"{now()} {line} > {GUARD['limit_usd']}\n")
    with open(os.path.join(HERE, "HOLD"), "a") as f:   # runner8: no queue end before the answer of the orchestrator
        f.write(f"{now()} the cost guard of the {k}k head\n")
    ev(run, f"{line} > {GUARD['limit_usd']}: NO MORE HEADS (file HOLD: the queue waits for the runner)")
    return False


def trainer_started(run):
    return os.path.exists(os.path.join(run["dir"], "logs", "trainer.gpu"))


def trainer_ended(run):
    return os.path.exists(os.path.join(run["dir"], "logs", "trainer.end"))


def trainer_on(g, gpus, all_runs):
    """True when a trainer runs on the physical GPU of slot g (in any slot of that GPU), or when a run with its file go and no
    trainer end has its trainer on that GPU (the test of test_jobs7/, case b: the loop visits the score slot first, before the
    slot of the trainer writes its job)."""
    for s in gpus:
        j = gpu_job(s)
        if j and j[1] == "trainer" and phys(s) == phys(g) and alive(int(j[4])):
            return True
    for r in all_runs:
        want = r.get("trainer_gpu")
        if want is not None and phys(want) == phys(g) and g != want and os.path.exists(os.path.join(r["dir"], "go")) \
                and not trainer_ended(r):
            return True
    return False


def others_busy(g, gpus):
    """True when another slot of the physical GPU of slot g runs a job."""
    return any(s != g and phys(s) == phys(g) and busy(s) for s in gpus)


def pick(g, gpus, all_runs):
    """GPU g is free: start the first job of the order of the brief. False when no job fits."""
    if trainer_on(g, gpus, all_runs):   # runner7: the trainer alone on its GPU (the brief)
        return False
    if g in SCORE_SLOTS:   # cf-528h: a score slot starts only scores (rule 4, the scores in the order of the saves)
        return pick_rest(g, all_runs)
    for run in all_runs:   # 1. a trainer with a go
        if os.path.exists(os.path.join(run["dir"], "go")) and not trainer_started(run):
            want = run.get("trainer_gpu")
            if want is None:
                free = [x for x in gpus if not busy(x) and not gpu_job(x)]
                if g == (3 if 3 in free else free[0] if free else g):
                    return start_trainer(run, g)
            elif want == g:
                if others_busy(g, gpus):   # runner7: the trainer starts alone on its GPU
                    return False
                return start_trainer(run, g)
    pinned = {r.get("trainer_gpu") for r in all_runs
              if os.path.exists(os.path.join(r["dir"], "go")) and not trainer_started(r) and r.get("trainer_gpu") is not None}
    if g in pinned:
        return False   # the GPU waits for its trainer
    for group in (0, 1):   # 2. and 3.
        ks = sorted({k for r in all_runs if r.get("group") == group for k in r.get("first", [])})
        for k in ks:
            for run in all_runs:
                if run.get("group") == group and k in run.get("first", []):
                    for what in ("head",) + LABELS:
                        if try_job(run, k, what, g):
                            return True
    return pick_rest(g, all_runs)


def pick_rest(g, all_runs):
    rest = []   # 4. the other stops, in the order of their saves
    for run in all_runs:
        for k in run["stops"]:
            if run.get("group") in (0, 1) and k in run.get("first", []):
                continue
            s = save_of(run, k)
            if s:
                rest.append((os.stat(s[:-4] + "_optimizer.pth").st_mtime, run, k))
    rest.sort(key=lambda t: t[0])
    if HEAD_ORDER:   # runner7: the heads and the scores in the order of jobs7.json "head_order", then the other stops
        rest.sort(key=lambda t: HEAD_ORDER.index(t[2]) if t[2] in HEAD_ORDER else len(HEAD_ORDER))
    if g in SCORE_SLOTS:
        order = (("ts",), ("ts_c8192", "ts_c1024"))
    elif SCORE_SLOTS:
        order = (("head",), ("ts",), ("ts_c8192", "ts_c1024"))
    else:
        order = (("ts",), ("head",), ("ts_c8192", "ts_c1024"))
    for what in order:
        for _, run, k in rest:
            for w in what:
                if try_job(run, k, w, g):
                    return True
    return False


def ended(g, by_tag):
    tag, kind, k, label, pid = gpu_job(g)
    run = by_tag.get(tag)
    if run is None:
        log(f"GPU {g}: the job {tag} {kind} has no run in jobs8.json")
    elif kind == "trainer":
        tail = " | ".join(read(os.path.join(run["dir"], "logs", "supervise.log")).splitlines()[-2:])
        with open(os.path.join(run["dir"], "logs", "trainer.end"), "w") as f:
            f.write(f"{g} {now()} {pid}\n")
        ev(run, f"TRAINER END on GPU {phys(g)}{'' if phys(g) == g else f' (slot {g})'}: {tail}")
    elif kind == "head":
        if head_done(run, k):
            last = [l for l in read(os.path.join(run["dir"], "logs", f"head_{k}k.log")).splitlines() if re.match(r"^\[ *15000\]", l)]
            ev(run, f"HEAD END {k}k on GPU {phys(g)}{'' if phys(g) == g else f' (slot {g})'}: {(last[-1] if last else '')[:90]}")
        else:
            tail = " | ".join(read(os.path.join(run["dir"], "logs", f"head_{k}k.log")).splitlines()[-2:])
            ev(run, f"HEAD FAILED {k}k on GPU {phys(g)}{'' if phys(g) == g else f' (slot {g})'}: {tail[:300]}")
    elif kind == "score":
        s = os.path.join(run["dir"], "eval", f"{k}k", f"{label}_{run['sha']}")
        if read(os.path.join(s, "end")) == "ok":
            gm = [l for l in read(os.path.join(s, "gift_eval_results", "summary.txt")).splitlines()
                  if re.match(r"^GM-(MASE|CRPS) \(97 configs\)", l)]
            ev(run, f"SCORE END {k}k {label} on GPU {phys(g)}{'' if phys(g) == g else f' (slot {g})'}: {' '.join(gm)}")
        else:
            ev(run, f"SCORE FAILED {k}k {label} on GPU {phys(g)}{'' if phys(g) == g else f' (slot {g})'}: end '{read(os.path.join(s, 'end'))}'")
    with open(os.path.join(HERE, f"gpu{g}.history"), "a") as f:
        f.write(f"{now()} {tag} {kind} {k} {label} {pid}\n")
    os.replace(os.path.join(HERE, f"gpu{g}.job"), os.path.join(HERE, f"gpu{g}.last"))


def csv_of(run):
    c = glob.glob(os.path.join(run["dir"], "checkpoints", f"{glob.escape(run['run'])}*_losses.csv"))
    return max(c, key=os.path.getmtime) if c else None


STATE = {}


def alarms(run, gpus):
    st = STATE.setdefault(run["tag"], {"starts": None, "stall": set(), "emergency": set(), "nan": False, "oom": False})
    d = run["dir"]
    for f in glob.glob(os.path.join(d, "checkpoints", "*EMERGENCY*")):
        if f not in st["emergency"]:
            st["emergency"].add(f)
            ev(run, f"ALARM NAN: an EMERGENCY save {os.path.basename(f)}")
    csv = csv_of(run)
    if csv and not st["nan"]:
        rows = read(csv).splitlines()[-50:]
        bad = [r for r in rows if any(x.strip().lower() in ("nan", "inf", "-inf", "+inf") for x in r.split(","))]
        if bad:
            st["nan"] = True
            ev(run, f"ALARM NAN: a nan or inf value in the last 50 rows of {os.path.basename(csv)}: {bad[0][:200]}")
    n = len(re.findall(r"supervise: start [0-9]+ of", read(os.path.join(d, "logs", "supervise.log"))))
    if st["starts"] is None:
        st["starts"] = max(n, 1)
    elif n > st["starts"]:
        st["starts"] = n
        lines = [l for l in read(os.path.join(d, "logs", "supervise.log")).splitlines() if "supervise: start" in l or "ended with" in l]
        ev(run, f"ALARM TRAINER RESTART: {' | '.join(lines[-2:])}")
    if not st["oom"]:
        for f in [os.path.join(d, "logs", "train.log")] + glob.glob(os.path.join(d, "logs", "head_*k.log")):
            if "out of memory" in read(f).lower():
                st["oom"] = True
                ev(run, f"ALARM OOM in {os.path.basename(f)}")
                break
    if csv and trainer_started(run) and not trainer_ended(run) and time.time() - os.path.getmtime(csv) >= 600:
        n_rows = read(csv).count("\n")
        if n_rows not in st["stall"]:
            st["stall"].add(n_rows)
            ev(run, f"ALARM STALL: no new row in {os.path.basename(csv)} for 10 min")


def open_left(run):
    """True when a job of the run can still start: its trainer runs or waits, a save with no head claim, or a done head with a
    score with no claim."""
    if not trainer_ended(run):
        return True
    for k in run["stops"]:
        if save_of(run, k) and not head_done(run, k) and not claimed(run, f"head_{k}k") and not heads_stopped(run):
            return True
        if head_done(run, k) and any(not claimed(run, f"score_{k}k_{l}") for l in LABELS):
            return True
    return False


def run_end(run, gpus):
    p = os.path.join(run["dir"], "logs", "run.end")
    if os.path.exists(p):
        return True
    if heads_stopped(run) and os.path.exists(os.path.join(HERE, "HOLD")):
        return False   # runner8 (test_jobs8/case_g): a stop of the cost guard: no run.end before the decision of the runner
    if open_left(run) or any(gpu_job(g) and gpu_job(g)[0] == run["tag"] for g in gpus):
        return False
    heads = [f"{k}k" for k in run["stops"] if head_done(run, k)]
    ok = len(glob.glob(os.path.join(run["dir"], "eval", "*k", f"*_{run['sha']}", "end")))
    good = sum(read(f) == "ok" for f in glob.glob(os.path.join(run["dir"], "eval", "*k", f"*_{run['sha']}", "end")))
    stopped = [f"{k}k" for k in run["stops"] if not head_done(run, k)] if heads_stopped(run) else []
    note = f"; no head (the cost guard): {' '.join(stopped)}" if stopped else ""
    with open(p, "w") as f:
        f.write(f"{now()} heads {' '.join(heads)}; scores ok {good} of {len(heads) * len(LABELS)}{note}\n")
    ev(run, f"RUN END: heads done {' '.join(heads) or 'none'}; scores ok {good} of {len(heads) * len(LABELS)} "
            f"({ok} ended){note}")
    return True


def heartbeat(gpus, all_runs):
    parts = []
    for run in all_runs:
        csv = csv_of(run)
        step = read(csv).splitlines()[-1].split(",")[0] if csv and read(csv) else "none"
        rates = re.findall(r"([0-9.]+) steps/s", read(os.path.join(run["dir"], "logs", "train.log"))[-4000:])
        fails = sum(read(f).count("range read ") for f in [os.path.join(run["dir"], "logs", "train.log")]
                    + glob.glob(os.path.join(run["dir"], "logs", "head_*k.log")))
        parts.append(f"{run['tag']} step {step} ({rates[-1] + ' steps/s' if rates else 'no rate'}; failed range reads {fails})")
    smi = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.replace(" ", "").split()
    jobs = "; ".join(f"GPU {g}: {' '.join(gpu_job(g)[:4]) if gpu_job(g) else 'free'}" for g in gpus)
    log(f"heartbeat: {'; '.join(parts)}; GPU index,use %,MiB: {' '.join(smi)}; {jobs}")


def net_check(all_runs):
    pids = subprocess.run(["pgrep", "-f", r"python3 .*/(train|train_head|score)[.]py "], capture_output=True, text=True).stdout.split()
    with open(os.path.join(HERE, "net_check.log"), "a") as f:
        if not pids:
            f.write(f"{now()} no python3 job\n")
            return
        line = subprocess.run(["python3", os.path.join(all_runs[0]["dir"], "net_peers.py"), *pids], capture_output=True,
                              text=True).stdout.strip()
        f.write(f"{now()} the python3 jobs (train.py, train_head.py, score.py) and their TCP peers on other hosts: {line}\n")
    scores = set(subprocess.run(["pgrep", "-f", r"python3 .*/score[.]py "], capture_output=True, text=True).stdout.split())
    bad = [x for x in line.split() if x.split(":")[0] in scores and not re.match(r"^[0-9]+:(none|gone)$", x)]
    if bad and not STATE.get("net"):   # runner7: the trainer and the heads read the Hub stream. A score reads local files.
        STATE["net"] = True
        ev(None, f"ALARM NET: a score job has a TCP connection to another host: {' '.join(bad)}")


def main():
    gpus, all_runs = runs()
    log(f"start: {len(all_runs)} runs ({' '.join(r['tag'] for r in all_runs)}), GPUs {gpus}")
    i = 0
    while True:
        gpus, all_runs = runs()
        by_tag = {r["tag"]: r for r in all_runs}
        for g in gpus:
            if gpu_job(g) and not busy(g):
                ended(g, by_tag)
        for g in gpus:
            if not gpu_job(g):
                pick(g, gpus, all_runs)
        for run in all_runs:
            alarms(run, gpus)
        if i % 10 == 0:
            heartbeat(gpus, all_runs)
            net_check(all_runs)
        done = [run_end(run, gpus) for run in all_runs]
        if all(done) and not os.path.exists(os.path.join(HERE, "HOLD")):
            ev(None, "QUEUE END: each run has its RUN END, no file HOLD")
            return 0
        i += 1
        time.sleep(SLEEP)


if __name__ == "__main__":
    sys.exit(main())
