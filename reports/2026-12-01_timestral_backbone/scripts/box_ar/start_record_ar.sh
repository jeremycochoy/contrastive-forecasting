#!/bin/bash
# cf#513, 2026-12-21 (run_box_ar_brief.md): start_record_fb32.sh of w32k_fb32 for blue and orange on cf-513ar.
# results/<run>/start_record.txt: the orders, the FLAGS, the checks (blue: checks 1 to 4 of run_w32k_c_blue_elisa_brief.md;
# orange: the checks of run_box_ar_brief.md, check 3 and check 4), the allocator, the code, the box, the GPU tests, the first
# lines of train.log, the first steps (the rate, the data wait, the peak memory) and the 1k check.
#   bash start_record_ar.sh <blue|orange> > <results/run>/start_record.txt
set -euo pipefail
WHICH=${1:?}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_ar; L=$W/logs
BLUE=timestral_w32768_d256h8_tau25_cw20_cov_p16_scratch_emaramp_b64_fb64_d2z80k
ORANGE=timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_p16_scratch_emaramp_b64_fb64_d2z80k
C=timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k
case $WHICH in blue) RUN=$BLUE; G=0 ;; orange) RUN=$ORANGE; G=1 ;; *) echo "blue or orange"; exit 2 ;; esac
FL=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$CF/box_train/$RUN/run.env")
CODE=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$CODE"' _ "$CF/box_train/$RUN/run.env"); C8=${CODE##*/code_}
echo "The start of $RUN (cf#513) on cf-513ar, 2026-12-21"
echo
echo 'The orders: the user (2026-12-20 20:04:50 UTC): "We may want to try the Blue and orange with D2Z to 80k. Same architecture and data as the run C, simply change of the loss to the loss of contrastive blue." (20:04:52 UTC): "And then Orange." (20:04:54 UTC): "Full autonomy." (19:56:36 UTC): "We are comparing to run C so we don'"'"'t want to change nay cofounder, we want clean baselines and comparisons." (2026-12-21, about 12:40 UTC): "You are allowed to rent a machine for the big runs btw. Ideally, cheap per compute." The orchestrator: run_w32k_c_blue_elisa_brief.md (the FLAGS of blue, its 4 checks) and run_box_ar_brief.md (the box cf-513ar; the local copy of GiftEvalPretrain: --data-root /workspace/gift, as run C; orange: the FLAGS of blue with --forecast-negatives matched --representation-pair false).' | fold -s -w 118 | sed '2,$s/^/  /'
if [ "$WHICH" = blue ]; then
  echo "The run: the FLAGS of run C ($C) with the loss of the blue contrastive run"
  echo "  (timestral_w4096_tau25_cw20, code 151f228f): --loss contrastive --contrastive-weight 20 --sigreg-e 0.025 --sigreg-h 0.25"
  echo "  --tau 2.5. --rep-weight 0 of run C goes away (parse_args stops on --rep-weight with --loss contrastive). run_folder/run.env:"
else
  echo "The run: the FLAGS of blue ($BLUE) with --forecast-negatives matched"
  echo "  --representation-pair false (the loss of orange, timestral_w4096_tau25_cw20_matched_norep, code 3ca9ebd8). run_folder/run.env:"
fi
echo "  $FL" | fold -s -w 116 | sed '2,$s/^/  /'
echo "The FLAGS strings (flags_check.py of make_run_ar.sh; \"ref run\" in its text is the reference run named in the line):"
if [ "$WHICH" = blue ]; then sed -n '/^== the FLAGS check 1/,/^== the FLAGS check 2/p' "$L/make_run_ar.log" | sed '$d'
else sed -n '/^== the FLAGS check 2/,/^== run.sh of blue/p' "$L/make_run_ar.log" | sed '$d'; fi | sed 's/^== /  /; s/^\([^ ]\)/    \1/'
echo "The resolved args (args_check_ar.py: vars(parse_args(...)) of e2c14843 on the CPU of elisa, before the start):"
if [ "$WHICH" = blue ]; then
  grep -E '^(  blue vs run C|check 1 |  blue vs 151f228f|  note: |check 2 |check 3 \(blue\))' "$L/args_check_ar.txt" | sed 's/^  /    /; s/^\([^ ]\)/  \1/'
else
  grep -E '^(  orange vs blue|orange check|check 3 \(orange\))' "$L/args_check_ar.txt" | sed 's/^  /    /; s/^\([^ ]\)/  \1/'
fi
grep -E '^orchestrator ' "$L/args_check_ar.txt" | sed 's/^/  /'
echo "Check 4 (the data): the local copy /workspace/gift of GiftEvalPretrain at the revision 6830b624de7ed2b3d3e5b85bb6959d81dcc5d874"
echo "  (copy_gift.sh; check_local_copy.py --sha256: $(grep -E 'local copy: PASS' "$L/check_local_copy_cf-513ar.log" | head -n 1 | cut -c1-80);"
echo "  the first 3 batches of the head stream of the local copy have the md5 of the Hub stream: $(cat "$L/head_batch_md5_cf-513ar.log" 2> /dev/null | cut -c1-40)...)."
grep -E '^check 4: ' "$L/start_checks_$RUN.txt" | sed 's/^/  /'
echo "The allocator: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True for the trainer only (run.sh exports TRAIN_ALLOC_CONF of run.env),"
echo "  as the trainer of [C] + L_rep. The heads and the scores run as those of run C (no allocator setting)."
echo "The code: /workspace/cf513/code_$C8 on the box (git $(git -C "$CF/code_$C8" rev-parse HEAD 2> /dev/null || echo "$C8"), the slim snapshot of"
echo "  make_snapshot_slim.sh: no reports/ folder; md5 of the tree $(cd "$CF/code_$C8" && find . -path ./.git -prune -o -type f ! -path '*/__pycache__/*' -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32) on elisa and on the box)."
echo "  The code of run C and of [C] + L_rep (train, heads, scores with the Timestral decode)."
echo "The box: cf-513ar (vast 67124392, 4x RTX 5090, 32,607 MiB each, Bulgaria), GPU $G (CUDA_VISIBLE_DEVICES=$G in the environment"
echo "  of the trainer, nvidia-smi of GPU $G lists its PID). GPU 0: blue, GPU 1: orange, GPU 2: the trainer of [C] + L_rep from its"
echo "  25k save (from 13:44 UTC, the order of the user of about 13:0x UTC), GPU 3: the heads and the scores."
echo "  See results/boxes_2026-12-21/box_record.txt."
echo "The GPU tests of code $C8 on GPU 2 of this box (pytest 9.0.1, during the data copy, all GPUs idle):"
awk '/gpu_tests: start tests\//{f=$NF} /^(=+ )?[0-9]+ (passed|failed)/{sub(/^=+ /,""); sub(/ =+$/,""); print "  " f ": " $0}' "$L/gpu_tests_e2c14843_cf-513ar.log"
echo "The start: $(grep -m 1 -E 'supervise: start 1 of' "$CF/$RUN/logs_box/supervise.log" 2> /dev/null | cut -c1-80 || echo 'see logs_box/supervise.log')."
echo "The first lines of train.log:"
sed 's/^/  /' "$L/start_checks_$RUN.txt" | grep -v '^  check 4' | cut -c1-240
echo "The first steps (train_sampler.sh, first_steps.py; the data wait: 100 % minus the mean GPU use from step ~100 to step 600,"
echo "  the measure of [C] + L_rep):"
grep -E '^(rate|GPU use|CPU use|peak|data wait)' "$L/first_steps_$RUN/first_steps.txt" | sed 's/^/  /'
echo "The 1k check (first_save_check.py: each AdamW state finite, forecast_query moves from 0):"
sed 's/^/  /' "$L/first_save_check_$RUN.txt"
echo "The saves: each 5k. stop_at.sh ends the trainer after the 80k save. The elisa puller copies each save to S3, with the"
echo "  optimizer files of the stops 10, 20, 40, 60 and 80 and of the newest save."
