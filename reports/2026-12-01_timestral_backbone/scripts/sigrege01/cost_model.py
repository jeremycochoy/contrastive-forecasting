"""The cost of 320,000 steps with the 7 stops of run_synth_only_brief.md, on 2 boxes, from the measured rates (cf#513).
A: cf-513p, RTX 6000 Ada, the heads beside the trainer (one head at a time. A head of a later stop waits for the head
before it). B: cf-513q, RTX 5090, the trainer stopped at each stop save for the head and the 2 scores (paused hours).
The script gives 2 estimates. The first estimate (2026-12-11 16:56 UTC) used the head rates of the first 500 head steps,
with the start of the head: 1.71 steps/s and 21.4 MB/s of Hub download on the 5090 (headtest_alone_cf-513q.log,
head_download_cf-513q.log), 0.85 steps/s beside the trainer on the 6000 Ada (headtest_cf-513p.log). The corrected
estimate (20:14 UTC) uses the steady rates of the head of the 10k stop on the 5090: 3.15 steps/s and 87.3 MB/s, 314 GB/h
(head_rate_10k_cf-513q.log). For the 6000 Ada it scales the 2 head rates by the same factor 3.15 / 1.71: an estimate.
    python3 cost_model.py
"""
STOPS = [10, 25, 50, 75, 160, 240, 320]
HEAD_STEPS = 30000
SCORE_H = 0.35          # one B4 score at 8,192 (estimate: about 2 x the 6.5 min of a score at 4,096, with a margin)


def box_a(free=0.745, busy=0.52, head_beside=0.85, head_alone=1.25, usd=0.668, dl_usd_h=0.0):
    """Time (h) and cost (USD) with the heads beside the trainer. A busy period (head + 2 scores) of a stop starts at
    its save, or at the end of the busy period before it."""
    t, step, busy_end, queue, i = 0.0, 0, 0.0, [], 0
    dt = 1.0 / 60                                   # a step of the model: 1 minute
    head_h = HEAD_STEPS / head_beside / 3600 + 2 * SCORE_H
    while step < 320000:
        if i < len(STOPS) and step >= STOPS[i] * 1000:
            queue.append(STOPS[i]); i += 1
        if t >= busy_end and queue:
            queue.pop(0); busy_end = t + head_h
        rate = busy if t < busy_end else free
        step += rate * 3600 * dt; t += dt
    end_train = t
    rest = max(busy_end - t, 0.0)                   # the busy period of the 240k stop, if it runs past the end
    last = HEAD_STEPS / head_alone / 3600 + 2 * SCORE_H   # the 320k head and scores, alone
    total = end_train + rest + last
    return total, total * usd, end_train


def box_b(free=1.015, head_alone=1.71, usd=0.548, dl_head_usd_h=0.20):
    """Time (h) and cost (USD) with the trainer stopped at each stop for the head and the 2 scores."""
    train = 320000 / free / 3600
    head = HEAD_STEPS / head_alone / 3600
    paused = len(STOPS) * (head + 2 * SCORE_H)
    total = train + paused
    return total, total * usd + len(STOPS) * head * dl_head_usd_h, train, paused


def report(title, a, b):
    ta, ca, ea = a
    tb, cb, trb, pb = b
    print(title)
    print("  A cf-513p RTX 6000 Ada, 0.668 USD/h, download 0 USD/GB, heads beside the trainer: training ends at %.0f h, "
          "all stops done at %.0f h, %.0f USD" % (ea, ta, ca))
    print("  B cf-513q RTX 5090, 0.548 USD/h and the Hub download of each head: training %.0f h + %.0f h paused for "
          "7 heads and 14 scores = %.0f h, %.0f USD" % (trb, pb, tb, cb))
    print("  B against A: %+.0f %% of the USD, %+.0f %% of the hours" % (100 * (cb / ca - 1), 100 * (tb / ta - 1)))


FACTOR = 3.15 / 1.71    # the steady head speed of the 5090 over the speed of its first 500 steps
report("First estimate (2026-12-11 16:56 UTC; the first 500 head steps; head download 21.4 MB/s, 0.20 USD/h):",
       box_a(), box_b())
report("Corrected estimate (2026-12-11 20:14 UTC; the steady head of the 10k stop on the 5090: 3.15 steps/s, 2.7 h, "
       "87.3 MB/s, 314 GB/h, 0.82 USD/h; the 6000 Ada head rates scaled by %.2f, an estimate):" % FACTOR,
       box_a(head_beside=0.85 * FACTOR, head_alone=1.25 * FACTOR), box_b(head_alone=3.15, dl_head_usd_h=314 * 0.0026))
