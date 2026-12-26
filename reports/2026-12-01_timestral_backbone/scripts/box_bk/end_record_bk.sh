#!/bin/bash
# cf#513, 2026-12-25 (run_box_bk_l9fixed_brief.md): the end record of [L9-Fixed], <the results folder of the report>/<run>/end_record.txt,
# from the elisa copies (the losses CSV files, the logs of the boxes, the S3 record) and the S3 checks of cf-513bk and cf-513bm.
#   bash end_record_bk.sh <the results folder of the report>
set -euo pipefail
RES=${1:?}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_bk; L=$W/logs
RUN=timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k; E=$CF/$RUN; D=$RES/$RUN
last=$(tail -n 1 "$E/checkpoints/${RUN}_r2_losses.csv" | cut -d, -f1)
{
echo "The end of [L9-Fixed] = $RUN (cf#513, PR #527)"
echo
echo "The trainer: step $last of 130,000 (D2Z to 130k). Steps 1 to 35,000 on cf-513bk GPU 0 (start_record.txt), 35,001 to $last on"
echo "  cf-513bm GPU 0 (resume_record.txt, the files <run>_r2_*). The ends of supervise.sh:"
grep -h -E "trainer ended|stop file, end" "$E/logs_box_cf-513bk/supervise.log" | sed 's/^/    cf-513bk: /'
grep -h -E "trainer ended|stop file, end" "$E/logs_box/supervise.log" | sed 's/^/    cf-513bm: /'
echo "The losses CSV files on elisa: $(for f in "$E"/checkpoints/${RUN}*_losses.csv; do echo "$(basename "$f") ($(($(wc -l < "$f") - 1)) rows)"; done | paste -sd',' | sed 's/,/, /g')."
echo "S3 (s3://model.artifacts/manual/cf_runs/cf-513/$RUN/): $(grep -c '/ckpt/' "$E/s3_box_record.tsv") ckpt records and $(grep -c '/heads/' "$E/s3_box_record.tsv") head records in s3_box_record.tsv."
for f in s3_complete_check_cf-513bk.txt s3_complete_check_cf-513bm.txt; do
  [ -e "$L/$f" ] && { echo "  $f:"; grep -v -E "^$" "$L/$f" | sed 's/^/    /' | cut -c1-250; }
done
echo "  The one problem of the cf-513bk check: the 35k optimizer file. The cf-513bm puller deleted it from S3 after the r2_40k save, by the"
echo "  rule of the brief (in S3: the optimizer files of the stops and of the newest save). 35k is not a stop. The 35k backbone is in S3."
echo "The stops (stop_<k>k.md, scores.csv): $(cut -d, -f2 "$D/scores.csv" | tail -n +2 | sort -n -u | sed 's/$/k/' | paste -sd' '). The heads of 10k to 80k on cf-513bl"
echo "  (logs_cf-513bl_<k>k/), the 130k head on cf-513bm GPU 0 (logs_cf-513bm_130k/). The scores on cf-513bk (10k) and on cf-513bm GPU 1 (20k to"
echo "  130k). At 130k the 8,192 and 1,024 scores ran on cf-513bm GPU 0 (logs_cf-513bm_130k/stops_gpu0.log)."
echo "The boxes: results/boxes_2026-12-24/box_record_cf-513bk.txt, results/boxes_2026-12-25/box_record_cf-513bl.txt and box_record_cf-513bm.txt."
} > "$D/end_record.txt"
echo "$D/end_record.txt: $(wc -l < "$D/end_record.txt") lines"
