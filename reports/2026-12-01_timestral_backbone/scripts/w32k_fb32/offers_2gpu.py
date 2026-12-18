# cf#513, 2026-12-17: the offers for the w32k p16 run (offers_disk_ng.py with the checks of cf-513ah):
# 2 GPUs of 31 GB or more, reliability 0.99 or more, a disk of D GB or more, at most MAXDL USD/GB, 1 Gbps or more, at most MAXT USD/h.
#   python offers_2gpu.py <D> <MAXT> <MAXDL> [NG=2]
import sys, time
from vastrun_kit import offers, vastai_cli
D = float(sys.argv[1]); MAXT = float(sys.argv[2]); MAXDL = float(sys.argv[3]); NG = int(sys.argv[4]) if len(sys.argv) > 4 else 2
gpus = ["RTX 5090", "RTX PRO 6000 WS", "RTX PRO 6000 S", "RTX 6000Ada", "H100 NVL", "H100 PCIE", "H100 SXM", "A100 SXM4", "A100 PCIE", "L40S", "L40", "A40", "RTX A6000", "RTX PRO 5000", "RTX PRO 4500"]
f = offers.OfferFilters(gpu_name=gpus, max_bid=2.5, num_gpus=NG, min_reliability=0.95, prosumer=True, min_tflops=20, min_disk_gb=int(D))
q = offers.build_offer_query(f); print("query:", q[:300])
rows = vastai_cli.run_vastai_raw(["search", "offers", q, "--storage", str(int(D)), "--limit", "10000"])
rows = rows[0] if rows and isinstance(rows[0], list) else rows
now = time.time(); keep = []; seen = {}
for r in rows:
    days = ((r.get("end_date") or 0) - now) / 86400; dl = float(r.get("inet_down_cost") or 0)
    base = float(r.get("dph_base") or 0); sc = float(r.get("storage_cost") or 0); total = base + sc * D / 730.0
    why = []
    if r.get("num_gpus") != NG: continue
    if str(r.get("verification")) != "verified": why.append("not verified")
    if not r.get("rentable"): why.append("not rentable")
    if total > MAXT: why.append("price")
    if dl > MAXDL: why.append("dl price")
    if (r.get("disk_space") or 0) < D: why.append("disk")
    if days < 2: why.append("end date")
    if float(r.get("cuda_max_good") or 0) < 13: why.append("cuda")
    if (r.get("gpu_ram") or 0) / 1024 < 31: why.append("vram")
    if float(r.get("reliability2") or 0) < 0.99: why.append("rel")
    if float(r.get("inet_down") or 0) < 1000: why.append("down")
    if "CN" in str(r.get("geolocation")): why.append("CN")
    for w in why: seen[w] = seen.get(w, 0) + 1
    keep.append((len(why), total, r, days, dl, sc, base, why))
keep.sort(key=lambda t: (t[0], t[1]))
print(time.strftime("%FT%TZ", time.gmtime()), len(rows), "offers;", sum(1 for k in keep if not k[0]), "pass; rejected by:", seen)
for n, total, r, days, dl, sc, base, why in keep[:30]:
    print(f" {'PASS' if not n else ','.join(why):<22} {r['id']:<9} m{r.get('machine_id'):<6} {r['gpu_name']:<15} {str(r.get('geolocation'))[:18]:<18} gpu {base:.3f} + disk {total-base:.3f} = {total:.3f} USD/h (api {float(r.get('dph_total') or 0):.3f}) dl {dl:.4f} down {r.get('inet_down') or 0:5.0f} disk {r.get('disk_space') or 0:5.0f} bw {r.get('disk_bw') or 0:5.0f} cpu {r.get('cpu_cores_effective') or 0:4.1f} ram {(r.get('cpu_ram') or 0)/1024:3.0f} rel {r.get('reliability2') or 0:.3f} days {days:.0f}")
