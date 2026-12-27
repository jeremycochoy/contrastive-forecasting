#!/bin/bash
# cf#528 run 3c (fix_score.sh of runs 2 to 3b), for a score that fails only at its summary. Run 2, 2026-12-25 00:4x UTC: The frozen code copy of setup_box2.sh (git
# archive without paper/) had no paper/data/gift_eval/seasonal_naive.csv, and score.py reads it for summary.txt. The 97 rows of
# all_results.csv were complete. logs/code_fix_naive.log: the file is now in both copies (the tree md5 matches).
# This script, on the box, for one score <k> <label> with end "failed": score.py with the flags of try 2 of score_one.sh
# (--resume: the rows of all_results.csv stay, after the check of context.txt), on GPU <g>; then score_one.sh <k> <label>,
# which finds summary.txt and writes the result file and end "ok"; then an EVENT line in logs/events.log.
#   bash fix_score.sh <k> <label> <gpu>
set -uo pipefail
K=${1:?}; LAB=${2:?}; G=${3:?}
RUN=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1_sigregressphere1_sigreghsphere_b64_fb64_d2z80k
B=root@91.226.144.238; P=40322; H=/workspace/cf528/$RUN
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
timeout 1200 ssh -n $O -p "$P" "$B" "
set -u
cd $H && source run.env && source score.env || exit 2
SHA=\$(basename \$SCORE_CODE); SHA=\${SHA#code_}; SHA=\${SHA:0:8}
out=$H/eval/${K}k/${LAB}_\$SHA
[ \"\$(cat \$out/end 2> /dev/null)\" = failed ] || { echo \"\$out/end is not 'failed'\"; exit 2; }
[ -s \$out/gift_eval_results/all_results.csv ] || { echo 'no all_results.csv'; exit 2; }
save=\$(sed -n 's/^save //p' heads/${K}k.done); head=\$(sed -n 's/^head //p' heads/${K}k.done)
case $LAB in *_c[0-9]*) c=\${LAB##*_c};; *) c=full;; esac
flags=''; [ \"\${DECODE_FLAG:-0}\" = 1 ] && flags=\"--decode \$DECODES\"; [ \"\$c\" = full ] || flags=\"\$flags --context \$c\"; flags=\"\$flags --resume\"
echo \"\$(date -u +%FT%TZ) fix_score.sh: score.py --backbone \$save --head \$head \$flags (GPU $G)\" | tee -a \$out/score.log
(cd \$out && CUDA_VISIBLE_DEVICES=$G CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=\$SCORE_THREADS MKL_NUM_THREADS=\$SCORE_THREADS OPENBLAS_NUM_THREADS=\$SCORE_THREADS \
  GIFT_EVAL=\$GIFT_EVAL python3 \$SCORE_CODE/score.py --backbone \$save --head \$head \$flags --out \$out/gift_eval_results >> \$out/score.log 2>&1)
echo \"\$(date -u +%FT%TZ) fix_score.sh: score.py exit code \$?\" | tee -a \$out/score.log
CUDA_VISIBLE_DEVICES=$G CUDA_DEVICE_ORDER=PCI_BUS_ID bash score_one.sh $K $LAB >> logs/score_loop.log 2>&1
e=\$(cat \$out/end)
if [ \"\$e\" = ok ]; then
  echo \"\$(date -u +%FT%TZ) SCORE END ${K}k $LAB on GPU $G (fix_score.sh: score.py --resume after the fix of the code copy): \$(grep -E '^GM-(MASE|CRPS) \(97 configs\)' \$out/gift_eval_results/summary.txt | paste -sd' ')\" >> logs/events.log
else
  echo \"\$(date -u +%FT%TZ) SCORE FAILED ${K}k $LAB on GPU $G (fix_score.sh): end '\$e'\" >> logs/events.log
fi
tail -n 1 logs/events.log; tail -n 4 \$out/score.log | cut -c1-200
"
