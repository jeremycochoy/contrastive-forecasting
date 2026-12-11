"""The offer search of a new box of cf#513, ranked by compute per dollar (the rule of the user, 2026-12-11): the steps/s
of the card type divided by the full cost per hour, price + GBH x the download price (GBH: the GB of each hour of the
stream, 160 for a run of real rows). Through the vastrun-kit chokepoint, read only. Filters: 1 GPU, verified,
reliability >= MIN_REL, end date >= MIN_DAYS days away, CUDA >= 13, >= MIN_CPU CPUs, price <= MAXP, not CN.
    python search_perdollar.py '<gpu>=<steps/s>,<gpu>=<steps/s>' [MAXP] [MIN_DAYS] [GBH] [MIN_REL] [MIN_CPU] [MIN_VRAM_GB]
"""
import sys
import time

from vastrun_kit import offers, vastai_cli

rate = {k.strip(): float(v) for k, v in (p.split("=") for p in sys.argv[1].split(","))}
maxp = float(sys.argv[2]) if len(sys.argv) > 2 else 0.80
min_days = float(sys.argv[3]) if len(sys.argv) > 3 else 3
gbh = float(sys.argv[4]) if len(sys.argv) > 4 else 160
min_rel = float(sys.argv[5]) if len(sys.argv) > 5 else 0.97
min_cpu = float(sys.argv[6]) if len(sys.argv) > 6 else 12
min_vram = int(sys.argv[7]) if len(sys.argv) > 7 else None
f = offers.OfferFilters(gpu_name=list(rate), max_bid=maxp, num_gpus=1, min_reliability=min_rel, prosumer=True, min_tflops=20,
                        min_vram_gb=min_vram)
rows = vastai_cli.run_vastai_raw(["search", "offers", offers.build_offer_query(f), "--limit", "10000"])
if rows and isinstance(rows[0], list):
    rows = rows[0]
rows, _ = offers.filter_offers(rows, f)
now = time.time()
keep = []
for r in rows:
    days = ((r.get("end_date") or 0) - now) / 86400
    dl = float(r.get("inet_down_cost") or 0)
    if (r.get("num_gpus") == 1 and r.get("rentable") and str(r.get("verification")) == "verified"
            and r.get("gpu_name") in rate and (r.get("dph_total") or 9) <= maxp and days >= min_days
            and float(r.get("cuda_max_good") or 0) >= 13.0 and (r.get("cpu_cores_effective") or 0) >= min_cpu
            and "CN" not in str(r.get("geolocation"))):
        full = r["dph_total"] + gbh * dl
        keep.append((rate[r["gpu_name"]] / full, full, days, r))
keep.sort(key=lambda t: -t[0])
print(time.strftime("%FT%TZ", time.gmtime()), len(keep), "pass (%s; price <= %.2f, end %g days, rel %.2f, %g CPUs, "
      "CUDA 13, verified, not CN); full = price + %g GB/h x download price; rank = steps/s / full"
      % (", ".join("%s %.2f steps/s" % kv for kv in rate.items()), maxp, min_days, min_rel, min_cpu, gbh))
for score, full, days, r in keep[:25]:
    print(f" {score:5.2f} {r['id']:<9} m{r.get('machine_id'):<6} {r.get('gpu_name'):<16} {str(r.get('geolocation'))[:18]:<18} "
          f"price {r['dph_total']:.3f} dl {float(r.get('inet_down_cost') or 0):.4f} full {full:.3f} "
          f"down {r.get('inet_down') or 0:5.0f} cpu {r.get('cpu_cores_effective') or 0:4.1f} "
          f"vram {(r.get('gpu_ram') or 0) / 1024:3.0f} rel {r.get('reliability2') or 0:.3f} days {days:.0f}")
