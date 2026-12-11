"""The offer search of the resume of the DropKey 0.25 run (cf#513, box cf-513n), through the vastrun-kit chokepoint
(read only): 1-GPU RTX 5090 or 4090, verified, reliability >= 0.97, end date >= 2 days away, CUDA >= 13 (the image is
torch 2.9.1+cu130), >= 12 CPUs, dph <= MAXP, download <= 0.004 USD/GB, not CN. Datacenter and other hosts (prosumer=True).
    python search_offers_cf513n.py [MAXP]
"""
import sys
import time

from vastrun_kit import offers, vastai_cli

maxp = float(sys.argv[1]) if len(sys.argv) > 1 else 0.80
f = offers.OfferFilters(gpu_name=["RTX 5090", "RTX 4090"], max_bid=maxp, num_gpus=1, min_reliability=0.97, prosumer=True)
rows = vastai_cli.run_vastai_raw(["search", "offers", offers.build_offer_query(f), "--limit", "10000"])
rows, _ = offers.filter_offers(rows, f)
now = time.time()
keep = []
for r in rows:
    days = ((r.get("end_date") or 0) - now) / 86400
    dl = float(r.get("inet_down_cost") or 0)
    if (r.get("num_gpus") == 1 and r.get("rentable") and str(r.get("verification")) == "verified"
            and (r.get("dph_total") or 9) <= maxp and dl <= 0.004 and days >= 2
            and float(r.get("cuda_max_good") or 0) >= 13.0 and (r.get("cpu_cores_effective") or 0) >= 12
            and "CN" not in str(r.get("geolocation"))):
        keep.append((r["dph_total"] + 160 * dl, days, r))
keep.sort(key=lambda t: t[0])
print(time.strftime("%FT%TZ", time.gmtime()), len(keep), "pass (dph <= %.2f, download <= 0.004, CUDA 13, end 2 days, "
      "rel 0.97, 12 CPUs, verified, not CN); eff = dph + 160 GB/h x download price" % maxp)
for eff, days, r in keep:
    print(f" {r['id']:<9} m{r.get('machine_id'):<6} {r.get('gpu_name')[-4:]} {str(r.get('geolocation'))[:20]:<20} "
          f"dph {r['dph_total']:.3f} dl$/GB {float(r.get('inet_down_cost') or 0):.4f} eff {eff:.3f} "
          f"down {r.get('inet_down') or 0:6.0f} cpu {r.get('cpu_cores_effective') or 0:4.1f} "
          f"ram {(r.get('cpu_ram') or 0) / 1024:4.0f} rel {r.get('reliability2') or 0:.3f} days {days:.0f} "
          f"disk {r.get('disk_space') or 0:.0f}")
