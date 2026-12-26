"""cf#528 run 2 (run_brief_r2.md, "Money and the box"): the rentable offers with N GPUs and a disk of D GB or more, ranked by
the total price of the job: $/h x the hours of the job + the download price per GB x 924 GB (the copy of GiftEvalPretrain).
The hours: COPY_H (the copy and the checks) + WORK_H / speed, with WORK_H = the hours of run 1 on 2 x RTX 5090 from the trainer
start to the last copy (19:44 to 23:30 UTC, 2026-12-23: 3.8 h), and speed = a guess of the step rate of the GPU against an
RTX 5090 (the run is small: the memory bandwidth sets the rate). Read only (the kit query).
    python3 offers_total.py <N GPUs> <min disk GB> <max $/h> [COPY_H]
"""
import sys
import time

from vastrun_kit import offers, vastai_cli

SPEED = {"RTX 5090": 1.0, "RTX PRO 6000": 1.0, "H100": 1.2, "H200": 1.3, "A100": 0.8, "RTX 4090": 0.65, "L40S": 0.55,
         "RTX 6000Ada": 0.6, "L40": 0.5, "RTX 5080": 0.55, "RTX 3090": 0.45, "RTX A6000": 0.45, "RTX 4080": 0.45,
         "RTX 5070": 0.4, "A40": 0.4, "RTX PRO 5000": 0.8, "RTX 3090 Ti": 0.5, "B200": 1.4}
n_gpus, min_disk, maxp = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
COPY_H = float(sys.argv[4]) if len(sys.argv) > 4 else 2.0
WORK_H, GB = 3.8, 924
f = offers.OfferFilters(gpu_name=list(SPEED), max_bid=maxp, num_gpus=n_gpus)
rows = vastai_cli.run_vastai_raw(["search", "offers", offers.build_offer_query(f), "--limit", "10000"])
rows, _ = offers.filter_offers(rows, f)
now = time.time()
out = []
for r in rows:
    if r.get("num_gpus") != n_gpus or (r.get("disk_space") or 0) < min_disk:
        continue
    g = r.get("gpu_name") or ""
    sp = SPEED.get(g) or next((v for k, v in sorted(SPEED.items(), key=lambda kv: -len(kv[0])) if k in g), None)
    if not sp:
        continue
    hours = COPY_H + WORK_H / sp
    dl = float(r.get("inet_down_cost") or 0)
    total = r.get("dph_total", 0) * hours + dl * GB
    out.append((total, hours, r))
out.sort(key=lambda t: t[0])
print(f"{'offer':<10} {'machine':<7} {'gpu':<12} n {'$/h':>7} {'dl$/GB':>7} {'data$':>6} {'hours':>5} {'total$':>7} {'days':>5} "
      f"{'disk':>5} {'rel':>6} {'cpu':>5} {'ramGB':>5} {'down':>6} {'up':>6} cuda geo")
for total, hours, r in out[:30]:
    dl = float(r.get("inet_down_cost") or 0)
    days = ((r.get("end_date") or 0) - now) / 86400
    print(f"{r['id']:<10} {r.get('machine_id'):<7} {(r.get('gpu_name') or '')[:12]:<12} {r.get('num_gpus')} {r.get('dph_total', 0):7.4f} "
          f"{dl:7.4f} {dl * GB:6.2f} {hours:5.1f} {total:7.2f} {days:5.1f} {r.get('disk_space') or 0:5.0f} {(r.get('reliability2') or 0):.4f} "
          f"{r.get('cpu_cores_effective') or 0:5.1f} {(r.get('cpu_ram') or 0) / 1024:5.0f} {r.get('inet_down') or 0:6.0f} "
          f"{r.get('inet_up') or 0:6.0f} {r.get('cuda_max_good')} {r.get('geolocation')}")
