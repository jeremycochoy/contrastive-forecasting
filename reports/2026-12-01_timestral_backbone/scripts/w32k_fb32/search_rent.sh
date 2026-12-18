#!/bin/bash
# cf#513, 2026-12-18: the box of the fb32 run (run_w32k_p32fb_brief.md: "Rent a box at once, with the rental checks of
# cf-513ap"). offers_2gpu.py each 2 min: 2 GPUs of 31 GB or more, reliability 0.99 or more, disk of 1,200 GB or more, at most
# 0.003 USD/GB, 1 Gbps or more, at most 1.8 USD/h, verified. At the first PASS of 2 RTX 5090 or 2 RTX PRO 6000 (the GPUs of the
# expected rate; the orchestrator did not take the 2x A40 offer of cf-513ap): rent_offer.sh with the label cf-513aq.
# It ends with the line "RENTED <row>" or "STOP".
W=/home/jupyter/cf_runs/cf-513/w32k_fb32; L=$W/logs/search_rent.log; PY=/home/jupyter/.local/share/uv/tools/vastrun-kit/bin/python
cd /home/jupyter/contrastive-forecasting || exit 2
while :; do
  [ -e $W/STOP_SEARCH ] && { echo "STOP (stop file)"; exit 0; }
  out=$(timeout 240 $PY $W/offers_2gpu.py 1200 1.8 0.003 2 2>&1)
  echo "$out" | grep -E "offers;" >> $L
  echo "$out" | grep -E "^ PASS" >> $L
  p=$(echo "$out" | grep -E "^ PASS" | grep -E "RTX 5090|RTX PRO 6000" | head -n 1)
  if [ -n "$p" ]; then
    offer=$(echo "$p" | awk '{print $2}'); m=$(echo "$p" | awk '{print $3}' | tr -d m)
    echo "$(date -u +%FT%TZ) rent offer $offer machine $m" >> $L
    OFFER=$offer MACHINE=$m LABEL=cf-513aq bash $W/rent_offer.sh >> $W/logs/rent_cf-513aq_m$m.log 2>&1
    have=$(timeout 60 vastrun-status --json 2>/dev/null | python3 -c "import json,sys; print(sum(1 for r in json.load(sys.stdin) if r.get('label')=='cf-513aq'))" 2>/dev/null)
    if [ "$have" = 1 ]; then echo "$(date -u +%FT%TZ) RENTED" >> $L; echo "RENTED $p"; exit 0; fi
    echo "$(date -u +%FT%TZ) rent of $offer failed (log rent_cf-513aq_m$m.log)" >> $L
  fi
  sleep 120
done
