"""Estimate the times of the next stops of run 2 of cf#513, next to the last jobs of run 1, on one GPU
that the jobs share in equal parts (timeline.py for 2 runs).

The jobs: the trainer of run 2 (to STOP_K), one head of HEAD_STEPS at each stop of run 2, the jobs of
run 1 that remain (its running heads and its queued scores), and 2 scores of each head. The limits
hold for the box: at most MAX_HEADS heads and one score at one time, first come first served. Each job
runs at its rate alone divided by the count of the jobs on the GPU (run 1: 4.5 steps/s alone, 2.2 next
to one head, 1.5 next to 2 heads).
    python3 timeline_r2.py <start ISO time> <run 2 step> <run 2 train rate alone> <head rate alone>
        <score min alone> [--head <run>:<stop>:<steps done> ...] [--scores <run>:<stop>:<count> ...]
"""
import argparse
from datetime import datetime, timedelta

STOPS, STOP_K, HEAD_STEPS, MAX_HEADS, SCORES = (10, 25, 50, 75, 100), 100, 30000, 2, 2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("start")
    p.add_argument("step", type=float)
    p.add_argument("train_rate", type=float)
    p.add_argument("head_rate", type=float)
    p.add_argument("score_min", type=float)
    p.add_argument("--head", action="append", default=[], help="a running head: <run>:<stop>:<steps done>")
    p.add_argument("--scores", action="append", default=[], help="queued scores: <run>:<stop>:<count>")
    a = p.parse_args()
    t0 = datetime.fromisoformat(a.start.replace("Z", "+00:00"))
    step, tr, hr, score_s = a.step, a.train_rate, a.head_rate, a.score_min * 60
    heads = {(h.split(":")[0], int(h.split(":")[1])): float(h.split(":")[2]) for h in a.head}
    scores = [(s.split(":")[0], int(s.split(":")[1]), i) for s in a.scores for i in range(int(s.split(":")[2]))]
    queued, score_left, events, now, dt = [], None, [], 0.0, 5.0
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
                    queued.append(("run 2", k))
                    events.append((now, f"run 2: {k}k save"))
        for key in list(heads):
            heads[key] += hr / n * dt
            if heads[key] >= HEAD_STEPS:
                del heads[key]
                scores += [(key[0], key[1], i) for i in range(SCORES)]
                events.append((now, f"{key[0]}: {key[1]}k head"))
        if score_left is not None:
            score_left[1] -= dt / n
            if score_left[1] <= 0:
                r, k, i = score_left[0]
                events.append((now, f"{r}: {k}k score {i + 1} of {SCORES}"))
                score_left = None
        now += dt
    for s, what in events:
        print(f"{(t0 + timedelta(seconds=s)).strftime('%a %H:%M')} UTC  {what}")


if __name__ == "__main__":
    main()
