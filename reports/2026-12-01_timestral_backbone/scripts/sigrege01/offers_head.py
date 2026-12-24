"""The offers for a head box of cf#513 (run_head_boxes_brief.md): 1 GPU, an RTX 3090 Ti (at most 0.40 USD/h with the disk)
or an RTX 5090 (at most 0.65 USD/h with the disk), verified, reliability at least 0.95, a disk of D GB. The price with
the disk: dph_base + storage_cost x D / 730. It prints the passing offers first, the cheapest first, with the download
price of the box (a head streams GiftEvalPretrain from the Hub).
    <python of vastrun-kit> offers_head.py [disk GB]
"""
import sys
import time

from vastrun_kit import offers, vastai_cli

D = float(sys.argv[1]) if len(sys.argv) > 1 else 60
CAP = {"RTX 3090 Ti": 0.40, "RTX 5090": 0.65}
f = offers.OfferFilters(gpu_name=list(CAP), max_bid=1.0, num_gpus=1, min_reliability=0.95, prosumer=True, min_tflops=20,
                        min_disk_gb=int(D))
q = offers.build_offer_query(f)
print("query:", q[:300])
rows = vastai_cli.run_vastai_raw(["search", "offers", q, "--storage", str(int(D)), "--limit", "10000"])
rows = rows[0] if rows and isinstance(rows[0], list) else rows
now, keep, seen = time.time(), [], {}
for r in rows:
    if r.get("num_gpus") != 1 or r.get("gpu_name") not in CAP:
        continue
    days = ((r.get("end_date") or 0) - now) / 86400
    dl = float(r.get("inet_down_cost") or 0)
    base, sc = float(r.get("dph_base") or 0), float(r.get("storage_cost") or 0)
    total = base + sc * D / 730.0
    why = []
    if str(r.get("verification")) != "verified": why.append("not verified")
    if not r.get("rentable"): why.append("not rentable")
    if total > CAP[r["gpu_name"]]: why.append("price")
    if (r.get("reliability2") or 0) < 0.95: why.append("reliability")
    if days < 2: why.append("end date")
    if float(r.get("cuda_max_good") or 0) < 13: why.append("cuda")
    if "CN" in str(r.get("geolocation")): why.append("CN")
    for w in why:
        seen[w] = seen.get(w, 0) + 1
    keep.append((len(why), total, r, days, dl, why))
keep.sort(key=lambda t: (t[0], t[1]))
print(time.strftime("%FT%TZ", time.gmtime()), len(rows), "offers;", sum(1 for k in keep if not k[0]), "pass; rejected by:", seen)
for n, total, r, days, dl, why in keep[:30]:
    print(f" {'PASS' if not n else ','.join(why):<16} {r['id']:<9} m{r.get('machine_id'):<6} {r['gpu_name']:<11} "
          f"{str(r.get('geolocation'))[:18]:<18} {total:.3f} USD/h (api {float(r.get('dph_total') or 0):.3f}) dl {dl:.4f} "
          f"down {r.get('inet_down') or 0:5.0f} cpu {r.get('cpu_cores_effective') or 0:4.1f} ram {(r.get('cpu_ram') or 0)/1024:3.0f} "
          f"rel {r.get('reliability2') or 0:.3f} days {days:.0f} ip {r.get('public_ipaddr')}")
