"""List 1-GPU RTX 5090 / 4090 offers with the fields that the brief of cf#513 asks for.
The search goes through the vastrun-kit chokepoint (read only), with the query of vastrun-search."""
import sys, time
from vastrun_kit import offers, vastai_cli
gpus = sys.argv[1].split(",") if len(sys.argv) > 1 else ["RTX 5090", "RTX 4090"]
maxp = float(sys.argv[2]) if len(sys.argv) > 2 else 0.9
f = offers.OfferFilters(gpu_name=gpus, max_bid=maxp, num_gpus=1)
rows = vastai_cli.run_vastai_raw(["search", "offers", offers.build_offer_query(f), "--limit", "10000"])
rows, _ = offers.filter_offers(rows, f)
rows = [r for r in rows if r.get("num_gpus") == 1]
rows.sort(key=lambda r: r.get("dph_total") or 9)
now = time.time()
print("offer      machine gpu       $/h    dl$/GB  up$/GB  days_left verif       rel    cpu_eff ram_GB  down  up    cuda drv        geo / ip")
for r in rows:
    days = ((r.get("end_date") or 0) - now) / 86400
    print(f"{r['id']:<10} {r.get('machine_id'):<7} {r.get('gpu_name')[:9]:<9} {r.get('dph_total',0):.4f} "
          f"{(r.get('inet_down_cost') or 0):.4f}  {(r.get('inet_up_cost') or 0):.4f}  {days:8.1f}  {str(r.get('verification'))[:10]:<10} "
          f"{(r.get('reliability2') or 0):.4f} {r.get('cpu_cores_effective') or 0:6.1f} {(r.get('cpu_ram') or 0)/1024:6.0f} "
          f"{r.get('inet_down') or 0:5.0f} {r.get('inet_up') or 0:5.0f} {r.get('cuda_max_good')} {r.get('driver_version')} "
          f"{r.get('geolocation')} / {r.get('public_ipaddr')}")
