"""cf#528 RSphere λ=1/41 at c = 1.44 (run_brief_c144.md: one run, at least 2 GPUs of 32 GB or more, a disk of 1,050 GB, the lowest
total price). offers5.py of runner5, unchanged but this line. The text of runner5:
cf#528 4 runs (run_brief_4runs.md: 4 GPUs of 32 GB or more, a disk of 1,050 GB, the lowest total price). offers_total.py of run 3b,
with WORK_H as an argument and the CPU cores and the RAM in the filter (3 trainers, a head and a score at once).
The text of run 3b:
the rentable offers with N GPUs and a disk of D GB or more, ranked by the total price of the job (offers_total.py of run 2):
    ($/h of the GPUs + the disk price of D GB) x the hours of the job + the download price per GB x 924 GB (GiftEvalPretrain).
The disk price: storage_cost ($ per GB per month of 720 h) x D / 720. The run-2 script did not count it (cf-528b: 3.4685 $/h
in the list, 3.8556 $/h with its 1,050 GB disk).
The hours: SETUP_H (the setup, the copy check, the GPU tests and the speed check) + the copy hours + WORK_H / speed. The copy
hours: 924 GB at min(0.7 x inet_down / 8, 350) MB/s (cf-528b: 15,048 Mbps in the list, about 300 MB/s with 48 HTTP connections), with WORK_H = the hours of run 3 on
cf-528b (2 x RTX PRO 6000 S) from the trainer start to the last copy (03:21 to 07:24 UTC, 2026-12-25: 4.05 h), and speed = a
guess of the step rate of the GPU against an RTX PRO 6000 S. Both the datacenter and the other offers (the 2 scans of
vastrun-provision). Read only (the kit query).
    python3 offers4.py <N GPUs> <min disk GB> <max $/h> [SETUP_H] [DISK_GB] [WORK_H] [MIN_CPU] [MIN_RAM_GB]
No offer in mainland China (CN): huggingface.co is often blocked there.
"""
import sys
import time

from vastrun_kit import offers, vastai_cli

# The GPUs with 32 GB or more only: a head of the protocol holds about 25,150 MiB (run 1 on an RTX 5090: 24,834 to 25,154 MiB.
# Run 3 on an RTX PRO 6000: 24,863 to 25,183 MiB), more than the 24,564 MiB of an RTX 4090. The RTX 5090 at 0.75: run 1 gave
# 11.2 to 11.7 steps/s on cf-528a (2 x RTX 5090), run 2 15.4 on cf-528b, with the same speed on synthetic rows on cf-528b.
SPEED = {"RTX 5090": 0.75, "RTX PRO 6000 S": 1.0, "RTX PRO 6000 WS": 1.0, "RTX PRO 6000 Max-Q": 0.85, "H100": 1.1,
         "H200": 1.1, "A100": 0.7, "L40S": 0.6, "RTX 6000Ada": 0.6, "L40": 0.55, "RTX A6000": 0.45, "A40": 0.4,
         "RTX PRO 5000": 0.7, "B200": 1.1}
n_gpus, min_disk, maxp = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
SETUP_H = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
DISK = float(sys.argv[5]) if len(sys.argv) > 5 else 1050.0
WORK_H = float(sys.argv[6]) if len(sys.argv) > 6 else 4.05
MIN_CPU = float(sys.argv[7]) if len(sys.argv) > 7 else 0
MIN_RAM = float(sys.argv[8]) if len(sys.argv) > 8 else 0
GB = 924
seen, rows = set(), []
for prosumer in (False, True):
    f = offers.OfferFilters(gpu_name=sorted({k.replace(" S", "").replace(" WS", "").replace(" Max-Q", "") for k in SPEED}),
                            max_bid=maxp, num_gpus=n_gpus, prosumer=prosumer)
    got = vastai_cli.run_vastai_raw(["search", "offers", offers.build_offer_query(f), "--limit", "10000"])
    got, _ = offers.filter_offers(got, f)
    for r in got:
        if r["id"] not in seen:
            seen.add(r["id"]); rows.append(r)
now = time.time()
out = []
for r in rows:
    if r.get("num_gpus") != n_gpus or (r.get("disk_space") or 0) < min_disk:
        continue
    g = r.get("gpu_name") or ""
    sp = SPEED.get(g) or next((v for k, v in sorted(SPEED.items(), key=lambda kv: -len(kv[0])) if k in g), None)
    if not sp:
        continue
    if (r.get("geolocation") or "").endswith(", CN"):
        continue
    if float(r.get("cpu_cores_effective") or 0) < MIN_CPU or float(r.get("cpu_ram") or 0) / 1024 < MIN_RAM:
        continue
    copy_h = GB * 1000 / min(0.7 * float(r.get("inet_down") or 1) / 8, 350.0) / 3600
    hours = SETUP_H + copy_h + WORK_H / sp
    dph = float(r.get("dph_base") or 0) + float(r.get("storage_cost") or 0) * DISK / 720
    dl = float(r.get("inet_down_cost") or 0)
    total = dph * hours + dl * GB
    out.append((total, hours, dph, r, copy_h))
out.sort(key=lambda t: t[0])
print(f"{'offer':<10} {'machine':<7} {'gpu':<14} n {'$/h':>7} {'disk$/h':>7} {'dl$/GB':>7} {'data$':>6} {'copy':>5} {'hours':>5} {'total$':>7} "
      f"{'days':>5} {'disk':>5} {'rel':>6} {'cpu':>5} {'ramGB':>5} {'down':>6} {'up':>6} dc cuda geo")
for total, hours, dph, r, copy_h in out[:30]:
    dl = float(r.get("inet_down_cost") or 0)
    days = ((r.get("end_date") or 0) - now) / 86400
    print(f"{r['id']:<10} {r.get('machine_id'):<7} {(r.get('gpu_name') or '')[:14]:<14} {r.get('num_gpus')} {dph:7.4f} "
          f"{float(r.get('storage_cost') or 0) * DISK / 720:7.4f} {dl:7.4f} {dl * GB:6.2f} {copy_h:5.1f} {hours:5.1f} {total:7.2f} {days:5.1f} "
          f"{r.get('disk_space') or 0:5.0f} {(r.get('reliability2') or 0):.4f} {r.get('cpu_cores_effective') or 0:5.1f} "
          f"{(r.get('cpu_ram') or 0) / 1024:5.0f} {r.get('inet_down') or 0:6.0f} {r.get('inet_up') or 0:6.0f} "
          f"{'y' if r.get('datacenter') or r.get('hosting_type') == 1 else 'n'} {r.get('cuda_max_good')} {r.get('geolocation')}")
