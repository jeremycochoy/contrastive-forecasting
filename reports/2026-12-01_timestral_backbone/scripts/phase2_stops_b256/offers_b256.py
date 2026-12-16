"""cf#513, 2026-12-16: the offers for Task B (the scratch run at window 32,768, batch 256) and its heads.
The checks of the brief (those of cf-513ah): reliability 0.99 or more, a disk of DISK GB or more, a download price of at
most MAXDL USD/GB, 1 Gbps or more down. GPUs: RTX PRO 6000 (96 GB), H100, H200 (80 GB or more), and RTX 5090 (heads).
    <python of vastrun-kit> offers_b256.py <disk GB> <max USD/h> <max dl USD/GB> <num gpus> [gpu substring]
"""
import sys
import time

from vastrun_kit import offers, vastai_cli

D = float(sys.argv[1]); MAXT = float(sys.argv[2]); MAXDL = float(sys.argv[3]); NG = int(sys.argv[4])
ONLY = sys.argv[5] if len(sys.argv) > 5 else None
gpus = ["RTX PRO 6000 WS", "RTX PRO 6000 S", "RTX PRO 6000", "H100 NVL", "H100 PCIE", "H100 SXM", "H200", "H200 NVL", "RTX 5090"]
f = offers.OfferFilters(gpu_name=gpus, max_bid=12, num_gpus=NG, min_reliability=0.95, prosumer=True, min_tflops=20,
                        min_disk_gb=int(D))
q = offers.build_offer_query(f)
rows = vastai_cli.run_vastai_raw(["search", "offers", q, "--storage", str(int(D)), "--limit", "10000"])
rows = rows[0] if rows and isinstance(rows[0], list) else rows
now = time.time(); keep = []; seen = {}
for r in rows:
    if r.get("num_gpus") != NG:
        continue
    if ONLY and ONLY.lower() not in str(r.get("gpu_name")).lower():
        continue
    days = ((r.get("end_date") or 0) - now) / 86400; dl = float(r.get("inet_down_cost") or 0)
    base = float(r.get("dph_base") or 0); sc = float(r.get("storage_cost") or 0); total = base + sc * D / 730.0
    why = []
    if not r.get("rentable"): why.append("not rentable")
    if total > MAXT: why.append("price")
    if dl > MAXDL: why.append("dl price")
    if (r.get("disk_space") or 0) < D: why.append("disk")
    if days < 2: why.append("end date")
    if float(r.get("reliability2") or 0) < 0.99: why.append("rel")
    if float(r.get("inet_down") or 0) < 1000: why.append("down")
    if float(r.get("cuda_max_good") or 0) < 12.8: why.append("cuda")
    if "CN" in str(r.get("geolocation")): why.append("CN")
    for w in why: seen[w] = seen.get(w, 0) + 1
    keep.append((len(why), total, r, days, dl, base, why))
keep.sort(key=lambda t: (t[0], t[1]))
print(time.strftime("%FT%TZ", time.gmtime()), len(rows), "offers;", sum(1 for k in keep if not k[0]), "pass; rejected by:", seen)
for n, total, r, days, dl, base, why in keep[:30]:
    print(f" {'PASS' if not n else ','.join(why):<16} {r['id']:<9} m{r.get('machine_id'):<6} {NG}x {r['gpu_name']:<16} {r.get('gpu_ram', 0) / 1024:4.0f}G "
          f"{str(r.get('geolocation'))[:16]:<16} {base:.3f}+disk {total - base:.3f}={total:.3f}/h dl {dl:.4f} down {r.get('inet_down') or 0:5.0f} "
          f"disk {r.get('disk_space') or 0:5.0f} cpu {r.get('cpu_cores_effective') or 0:4.1f} ram {(r.get('cpu_ram') or 0) / 1024:4.0f} "
          f"rel {r.get('reliability2') or 0:.3f} days {days:.0f} ver {r.get('verification')} cuda {r.get('cuda_max_good')}")
