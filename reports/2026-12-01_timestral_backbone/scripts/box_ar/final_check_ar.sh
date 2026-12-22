#!/bin/bash
# cf#513, 2026-12-22 (run_box_ar_brief.md: "At the end: each file of the 3 runs on elisa and in S3"): the final check of cf-513ar with
# box_final_check.sh of w32k_p16 (no job on the box; for each run and its stops scored on this box: s3_heads_check.py, eval_to_s3.py,
# s3_complete_check.py; the small files of the box to box_archive/cf-513ar_2026-12-21/; our token file deleted). The stops: the
# claims of cf-513ar in head_claims/ (C+L_rep 10k, 40k, 60k, 80k; E 40k, 60k; S64 20k; S128 20k, 40k, 60k; blue and orange with the
# sphere 10k to 80k).
#   bash final_check_ar.sh > logs/cf-513ar_final_check.log 2>&1
set -uo pipefail
REP=timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k
E=timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
S64=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
S128=timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
BS=timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
OS=timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
DAY=2026-12-21 TOKENS=delete bash /home/jupyter/cf_runs/cf-513/w32k_p16/box_final_check.sh cf-513ar root@151.237.25.16 24216 \
  "$REP:10,40,60,80" "$E:40,60" "$S64:20" "$S128:20,40,60" "$BS:10,20,40,60,80" "$OS:10,20,40,60,80"
