"""Estimate the times of the next stops of run 1 of cf#513 on one GPU that the jobs share in equal parts.

The jobs: the trainer (to STOP_K), one head of HEAD_STEPS at each stop (at most MAX_HEADS at one time),
then 2 scores of each head, one score at one time. Each job runs at its rate alone divided by the count
of the jobs on the GPU. The inputs come from the logs of the run (the rates alone, the time of a score).
    python3 timeline.py <start ISO time> <trainer step> <train rate alone> <head rate alone> <score min alone>
        [<running head: stop:steps done> ...]   (the other saved stops have their head and scores)
"""
import sys
from datetime import datetime, timedelta

STOPS, STOP_K, HEAD_STEPS, MAX_HEADS, SCORES = (10, 25, 50, 75, 100), 100, 30000, 2, 2


def main():
    t0 = datetime.fromisoformat(sys.argv[1].replace("Z", "+00:00"))
    step, tr, hr, score_s = float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]) * 60
    heads = {int(a.split(":")[0]): float(a.split(":")[1]) for a in sys.argv[6:]}   # running heads: done steps
    queued = []   # at the start, each saved stop has its head done or running (the arguments)
    scores, score_left, done, events, now, dt = [], None, set(), [], 0.0, 5.0
    saved = {k for k in STOPS if k * 1000 <= step}
    while True:
        while queued and len(heads) < MAX_HEADS:
            heads[queued.pop(0)] = 0.0
        if score_left is None and scores:
            score_left = [scores.pop(0), score_s]
        n = (step < STOP_K * 1000) + len(heads) + (score_left is not None)
        if n == 0:
            break
        if step < STOP_K * 1000:
            step += tr / n * dt
            for k in STOPS:
                if k not in saved and step >= k * 1000:
                    saved.add(k)
                    queued.append(k)
                    events.append((now, f"{k}k save"))
        for k in list(heads):
            heads[k] += hr / n * dt
            if heads[k] >= HEAD_STEPS:
                del heads[k]
                scores += [(k, i) for i in range(SCORES)]
                events.append((now, f"{k}k head"))
        if score_left is not None:
            score_left[1] -= dt / n
            if score_left[1] <= 0:
                k, i = score_left[0]
                events.append((now, f"{k}k score {i + 1} of {SCORES}"))
                score_left = None
        now += dt
    for s, what in events:
        print(f"{(t0 + timedelta(seconds=s)).strftime('%a %H:%M')} UTC  {what}")


if __name__ == "__main__":
    main()
