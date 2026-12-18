# cf#513, 2026-12-17 (the user, 19:26:20 UTC: "Maybe look for non data center option? very high reliability prosumer?"): the
# 2-GPU offers of RTX 5090 and RTX PRO 6000, with the host type (datacenter or not) and the checks of R32: verified, reliability
# 0.99 or more (0.995 or more for a host that is not a datacenter), at most MAXT USD/h, at most 0.003 USD/GB, 1 Gbps or more,
# a disk of 1,200 GB or more.
#   python offers_nondc.py [MAXT=1.8]
import sys, time
from vastrun_kit import offers, vastai_cli
MAXT = float(sys.argv[1]) if len(sys.argv) > 1 else 1.8; D = 1200
f = offers.OfferFilters(gpu_name=["RTX 5090", "RTX PRO 6000 WS", "RTX PRO 6000 S", "RTX PRO 6000 Max-Q"], max_bid=5, num_gpus=2, min_reliability=0.95, prosumer=True, min_tflops=20, min_disk_gb=D)
rows = vastai_cli.run_vastai_raw(["search", "offers", offers.build_offer_query(f), "--storage", str(D), "--limit", "10000"])
rows = rows[0] if rows and isinstance(rows[0], list) else rows
now = time.time(); out = []
for r in rows:
    if r.get("num_gpus") != 2 or not any(g in str(r.get("gpu_name")) for g in ("5090", "PRO 6000")):
        continue
    dc = bool(r.get("hosting_type") == 1 or r.get("datacenter")); rel = float(r.get("reliability2") or 0)
    total = float(r.get("dph_base") or 0) + float(r.get("storage_cost") or 0) * D / 730.0; dl = float(r.get("inet_down_cost") or 0)
    why = []
    if str(r.get("verification")) != "verified": why.append("not verified")
    if not r.get("rentable"): why.append("not rentable")
    if total > MAXT: why.append("price")
    if dl > 0.003: why.append("dl price")
    if (r.get("disk_space") or 0) < D: why.append("disk")
    if float(r.get("inet_down") or 0) < 1000: why.append("down")
    if rel < (0.99 if dc else 0.995): why.append("rel")
    if ((r.get("end_date") or 0) - now) / 86400 < 2: why.append("end date")
    out.append((len(why), total, r, dc, rel, dl, why))
out.sort(key=lambda t: (t[0], t[1]))
print(time.strftime("%FT%TZ", time.gmtime()), len(out), "2-GPU 5090/PRO 6000 offers;", sum(1 for o in out if not o[0]), "pass")
for n, total, r, dc, rel, dl, why in out[:20]:
    print(f" {'PASS' if not n else ','.join(why):<20} {r['id']:<9} m{r.get('machine_id'):<6} {'datacenter' if dc else 'NOT datacenter':<14} {r['gpu_name']:<16} {str(r.get('geolocation'))[:18]:<18} {total:.3f} USD/h dl {dl:.4f} down {r.get('inet_down') or 0:5.0f} rel {rel:.3f} ip {r.get('public_ipaddr')}")
