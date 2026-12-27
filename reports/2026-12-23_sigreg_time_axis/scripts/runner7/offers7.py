"""cf#528 λ=1/10 (run_brief_lambda10.md, "The box"): the spot offers of one RTX 5090 for the run, read only (the kit query).
The filter of the brief: 1 x RTX 5090 (32 GB), interruptible (vastai search offers --type bid: the min_bid of each offer),
no download charge (inet_down_cost 0), download 4,000 Mbps or more, not in mainland China, reliability 0.99 or more, a
disk of 100 GB or more. Both scans of the kit (datacenter, and the other hosts), as offers6.py of runner6.
The rank: the price of the box at the bid of the brief, max(BID, min_bid) + the disk price of DISK GB (storage_cost, in USD
for each GB and month of 720 h, x DISK / 720). Then the download speed (the stream sets the speed of the run).
    python3 offers7.py [BID 0.52] [DISK 100] [MAX_BID 0.65]
"""
import sys
import time

from vastrun_kit import offers, vastai_cli

BID = float(sys.argv[1]) if len(sys.argv) > 1 else 0.52
DISK = float(sys.argv[2]) if len(sys.argv) > 2 else 100.0
MAX_BID = float(sys.argv[3]) if len(sys.argv) > 3 else 0.65
seen, rows = set(), []
for prosumer in (False, True):
    f = offers.OfferFilters(gpu_name=["RTX 5090"], max_bid=MAX_BID, num_gpus=1, prosumer=prosumer, spot=True,
                            min_reliability=0.99, min_download_mbps=4000, min_disk_gb=int(DISK))
    got = vastai_cli.run_vastai_raw(["search", "offers", offers.build_offer_query(f), "--type", "bid", "--limit", "10000"])
    got, _ = offers.filter_offers(got, f)
    for r in got:
        if r["id"] not in seen:
            seen.add(r["id"]); rows.append(r)
now = time.time()
out = []
for r in rows:
    if r.get("num_gpus") != 1 or (r.get("gpu_name") or "") != "RTX 5090":
        continue
    if (r.get("geolocation") or "").endswith(", CN") or float(r.get("inet_down_cost") or 0) != 0:
        continue
    if float(r.get("inet_down") or 0) < 4000 or float(r.get("reliability2") or 0) < 0.99 or (r.get("disk_space") or 0) < DISK:
        continue
    disk_h = float(r.get("storage_cost") or 0) * DISK / 720
    price = max(BID, float(r.get("min_bid") or 0)) + disk_h
    out.append((price, -float(r.get("inet_down") or 0), disk_h, r))
out.sort(key=lambda t: t[:2])
print(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}: {len(out)} offers (bid {BID}, disk {DISK:.0f} GB, max min_bid {MAX_BID})")
print(f"{'offer':<10} {'machine':<7} {'min_bid':>7} {'dph':>7} {'disk$/h':>7} {'$/h':>6} {'down':>6} {'up':>6} {'rel':>6} "
      f"{'cpu':>5} {'ramGB':>5} {'disk':>5} {'days':>5} dc {'cuda':>5} geo")
for price, _, disk_h, r in out[:20]:
    days = ((r.get("end_date") or 0) - now) / 86400
    print(f"{r['id']:<10} {r.get('machine_id'):<7} {float(r.get('min_bid') or 0):7.4f} {float(r.get('dph_base') or 0):7.4f} "
          f"{disk_h:7.4f} {price:6.4f} {r.get('inet_down') or 0:6.0f} {r.get('inet_up') or 0:6.0f} "
          f"{(r.get('reliability2') or 0):.4f} {r.get('cpu_cores_effective') or 0:5.1f} {(r.get('cpu_ram') or 0) / 1024:5.0f} "
          f"{r.get('disk_space') or 0:5.0f} {days:5.1f} {'y' if r.get('datacenter') or r.get('hosting_type') == 1 else 'n'} "
          f"{r.get('cuda_max_good')} {r.get('geolocation')}")
