"""cf#513, 2026-12-15: the offers for a head box that reads the Hub (the order of the orchestrator of 12:29 UTC):
1 x RTX 5090 or RTX 4090, verified, reliability 0.99 or more, at most MAXT USD/h with a disk of D GB, download at most
MAXDL USD/GB, the end date 2 days or more ahead, CUDA 13 or more (the image), not in CN, 8 CPUs or more. PASS rows first, by price.
The column inet_down (Mbit/s) is the figure of vast.ai: the Hub gate on the box measures the real link.
  python3 offers_hub_head.py <D> <MAXT> <MAXDL>
"""
import sys
import time

from vastrun_kit import offers, vastai_cli

D = float(sys.argv[1]); MAXT = float(sys.argv[2]); MAXDL = float(sys.argv[3])
f = offers.OfferFilters(gpu_name=["RTX 5090", "RTX 4090"], max_bid=2.5, num_gpus=1, min_reliability=0.99, prosumer=True,
                        min_tflops=20, min_disk_gb=int(D))
q = offers.build_offer_query(f)
print("query:", q[:300])
rows = vastai_cli.run_vastai_raw(["search", "offers", q, "--storage", str(int(D)), "--limit", "10000"])
rows = rows[0] if rows and isinstance(rows[0], list) else rows
now = time.time(); keep = []; seen = {}
for r in rows:
    days = ((r.get("end_date") or 0) - now) / 86400; dl = float(r.get("inet_down_cost") or 0)
    base = float(r.get("dph_base") or 0); sc = float(r.get("storage_cost") or 0); total = base + sc * D / 730.0
    why = []
    if r.get("num_gpus") != 1 or r.get("gpu_name") not in ("RTX 5090", "RTX 4090"): continue
    if str(r.get("verification")) != "verified": why.append("not verified")
    if not r.get("rentable"): why.append("not rentable")
    if float(r.get("reliability2") or r.get("reliability") or 0) < 0.99: why.append("reliability")
    if total > MAXT: why.append("price")
    if dl > MAXDL: why.append("dl price")
    if (r.get("disk_space") or 0) < D: why.append("disk")
    if days < 2: why.append("end date")
    if float(r.get("cuda_max_good") or 0) < 13: why.append("cuda")
    if "CN" in str(r.get("geolocation")): why.append("CN")
    if float(r.get("cpu_cores_effective") or 0) < 8: why.append("cpu")
    for w in why: seen[w] = seen.get(w, 0) + 1
    keep.append((len(why), total, r, days, dl, why))
keep.sort(key=lambda t: (t[0], t[1]))
print(time.strftime("%FT%TZ", time.gmtime()), len(rows), "offers;", sum(1 for k in keep if not k[0]), "pass; rejected by:", seen)
for n, total, r, days, dl, why in keep[:30]:
    rel = float(r.get("reliability2") or r.get("reliability") or 0)
    print(f" {'PASS' if not n else ','.join(why):<20} {r['id']:<9} m{r.get('machine_id'):<6} {r['gpu_name']:<9} "
          f"{str(r.get('geolocation'))[:18]:<18} {total:.3f} USD/h  dl {dl:.4f}  rel {rel:.4f}  "
          f"down {float(r.get('inet_down') or 0):7.0f}  up {float(r.get('inet_up') or 0):6.0f}  end {days:5.1f} d  "
          f"cuda {r.get('cuda_max_good')}  cpu {r.get('cpu_cores_effective')}")
