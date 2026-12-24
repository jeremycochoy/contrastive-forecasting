#!/bin/bash
# cf#513, 2026-12-22 (run_box_aw_blue_small_brief.md): start_record_av.sh of box_av for [SC64] and [SC128b] on cf-513aw.
# results/<run>/start_record.txt: the orders, the FLAGS, the checks of the brief (the resolved args against blue with the sphere and
# against [S64] or [S128], the FLAGS strings, the GPU tests), the code, the data and the Hub token, the first and the second start (stopped: Hub 429, then the depth of the reads),
# the allocator, the box, the first lines of train.log, the first steps (the rate, the data wait, the peak memory) and the 1k check.
#   bash start_record_aw.sh <sc64|sc128b> > <results/run>/start_record.txt
set -euo pipefail
WHICH=${1:?}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_aw; L=$W/logs
case $WHICH in
  sc64) RUN=timestral_w32768_d64h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; G=0; CN="[SC64]"; REF="[S64]"
        SIZE="width 64, 4 heads of 16, 3 + 3 layers (the size of [S64])" ;;
  sc128b) RUN=timestral_w32768_d128h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; G=1; CN="[SC128b]"; REF="[S128]"
          SIZE="width 128, 4 heads of 32, 3 + 3 layers (the user, 12:1x UTC: 4 heads of 32 for the tuned kernel of head size 32; [S128] has 8 heads of 16)" ;;
  *) echo "sc64 or sc128b"; exit 2 ;;
esac
BS=timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
FL=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$CF/box_train/$RUN/run.env")
F1=$W/first_start_429/$RUN/train_box.log
echo "The start of $CN = $RUN (cf#513) on cf-513aw, 2026-12-22"
echo
echo 'The orders: the user (2026-12-22 12:0x UTC): "On a side machine, could you also train our blue one at size 3+3, like the two small runs we did". The rule of the user: a run starts as soon as its code and box exist (stream the data, do not wait for a copy). The recipe of blue stays: only the size changes, as [S64] and [S128] changed only the size of [E]. The user (12:1x UTC, through the orchestrator): the width-128 run uses 4 heads of 32 in place of 8 heads of 16. The orchestrator: run_box_aw_blue_small_brief.md (the box cf-513aw, 2x RTX 5090, the names [SC64] and [SC128b]).' | fold -s -w 118 | sed '2,$s/^/  /'
echo "The run: $CN = blue with the sphere ($BS) at $SIZE. run_folder/run.env:" | fold -s -w 118 | sed '2,$s/^/  /'
echo "  $FL" | fold -s -w 116 | sed '2,$s/^/  /'
echo "  These FLAGS are those of blue with the sphere (box_archive/cf-513ar_2026-12-21) with the size flags, the run name, and no"
echo "  --data-root /workspace/gift (the Hub stream: the same draws as the local copy). The trainer runs through train_lookahead.py with 8"
echo "  chunks in flight for each large family and 64 read threads (TRAIN_LOOKAHEAD=8 and HEAD_READ_THREADS=64 of run.env): the batches"
echo "  stay the same (each pool draws its chunks with its own generator)."
echo "The checks of the brief, before the start (args_check_aw.py: vars(parse_args(...)) of f2c21236 on the CPU of elisa):"
grep -F "$CN" "$L/args_check_aw.txt" | sed 's/^  /    /; s/^\([^ ]\)/  \1/'
grep -E "^(the loss keys|args_check_aw: )" "$L/args_check_aw.txt" | sed 's/^/  /'
echo "  $REF has the loss of L_align (--rep-weight 0). The loss keys above come from the 5 loss flags of blue (--loss contrastive"
echo "  --contrastive-weight 20 --sigreg-e 0.025 --sigreg-h 0.25 --tau 2.5): --loss contrastive sets its recipe (align_weight 0,"
echo "  representation_pair true, forecast_negatives forecasts-rows), and train.py refuses --rep-weight with --loss contrastive."
[ "$WHICH" = sc128b ] && echo "  [SC128b] also differs from [S128] in the heads: 4 heads of 32 against 8 heads of 16 (the order of the user of 12:1x UTC)."
echo "The FLAGS strings (flags_check.py in make_run_aw.sh, logs/make_run_aw.log; \"ref run\" in its text is blue with the sphere):"
sed -n "/^== the FLAGS check: $RUN/,/PASS\|FAIL/p" "$L/make_run_aw.log" | sed '1d' | sed 's/^/    /'
echo "The GPU tests of f2c21236 on both GPUs of this box (pytest 9.0.1, before the start):"
grep -E "GPU TESTS f2c21236 on cf-513aw GPU [01]: tests/" "$L/events.log" | sed -E 's/^[^ ]+ GPU TESTS f2c21236 on cf-513aw /  /'
echo "The code: f2c21236deeacb1d7044439a2f8360edd685e5d7 (\$CF/code_f2c21236 on elisa, /workspace/cf513/code_f2c21236 on the box, md5"
echo "  of the tree 867b110165b564c0f8679e4cef118c78 on both), for the trainer, the heads and the scores (the Timestral decode)."
echo "The data: the Hub stream of GiftEvalPretrain at the revision 6830b624de7ed2b3d3e5b85bb6959d81dcc5d874. The token: that of the"
echo "  old account (experiments/hf_token.txt, the rule of the orchestrator: one Hub account for each box), in /root/.cf513_hf_token"
echo "  (mode 600, md5 = the elisa file, never printed). Hub gate with this token: $(grep -o 'network interfaces [0-9.]* MB/s' "$L/first_steps_box_token2.log")."
TL=$CF/$RUN/logs_box/train.log
if [ -s "$TL" ]; then
  echo "  The Hub reads of the trainer to step $(grep -E '^\[ *[0-9]+\]' "$TL" | tail -n 1 | sed -E 's/^\[ *([0-9]+)\].*/\1/'): $(grep -c -E 'range read .* failed' "$TL" || true) failed range reads (each read again, $(grep -c '429' "$TL" || true) of them with a Hub 429)," \
       "$(grep -c -E ' failed, retry [0-9]+/' "$TL" || true) chunks or files loaded again. A chunk loaded again keeps its rows: no chunk replaced."
fi
grep -E '^information: the first batch' "$L/start_checks_$RUN.txt" | sed 's/^/  /'
echo "The first start (12:19:41 UTC, the token of the agent account, which the 3 Hub trainers of cf-513av also use): the Hub gave 429"
echo "  (Too Many Requests) to all 5 trainers from about 12:20 UTC. The runner stopped the 2 trainers of cf-513aw at 12:26 UTC (step"
echo "  $(grep -E '^\[ *[0-9]+\]' "$F1" | tail -n 1 | sed -E 's/^\[ *([0-9]+)\].*/\1/'), $(grep -c '429' "$F1") lines with 429), deleted its 0k save from S3, and started again from step 0 at 12:29:45 UTC with the"
echo "  token of the old account. The logs of the first start: runner/box_aw/first_start_429/ on elisa."
F2=$W/second_start_la4/$RUN/first_steps/first_steps.txt
echo "The second start (12:29:45 UTC, the token of the old account, 4 chunks in flight and 32 read threads): no 429, but the Hub"
echo "  reads limited the trainer: $(grep -E '^rate from' "$F2" | sed -E 's/^rate from step /steps /'), $(grep -o -E 'about [0-9]+ % of the step time' "$F2" | sed 's/ of the step time/ data wait/')."
echo "  The runner stopped it at 12:36 UTC (step $(grep -E '^\[ *[0-9]+\]' "$W/second_start_la4/$RUN/train_box.log" | tail -n 1 | sed -E 's/^\[ *([0-9]+)\].*/\1/')), deleted its 0k save from S3, and started again from step 0 at 12:36:58 UTC"
echo "  with 8 chunks in flight and 64 read threads. The losses at steps 200 and 800 of the 3 starts are equal: the same batches."
echo "  The logs of the second start: runner/box_aw/second_start_la4/ on elisa."
echo "The allocator: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True for the trainer only, as blue with the sphere. No change of the"
echo "  math. run.env also exports NUMPY_MADVISE_HUGEPAGE=0 (the fix of cf-513ar for the stalls of numpy): no change of the math."
echo "The box: cf-513aw (vast 67319024, 2x RTX 5090, 32,607 MiB each, Sweden), GPU $G (CUDA_VISIBLE_DEVICES=$G in the environment"
echo "  of the trainer, nvidia-smi of GPU $G lists its PID). GPU 0: [SC64], GPU 1: [SC128b]. Heads and scores: jobs_aw.sh. See"
echo "  results/boxes_2026-12-22/box_record_cf-513aw.txt."
echo "The start: $(grep -m 1 -E 'supervise: start 1 of' "$CF/$RUN/logs_box/supervise.log" 2> /dev/null | cut -c1-80 || echo 'see logs_box/supervise.log')."
echo "The first lines of train.log:"
sed 's/^/  /' "$L/start_checks_$RUN.txt" | grep -v '^  information' | cut -c1-240
echo "The first steps (train_sampler.sh, first_steps.py; the data wait: 100 % minus the mean GPU use from step ~100 to step 600):"
grep -E '^(rate|GPU use|CPU use|peak|data wait)' "$L/first_steps_$RUN/first_steps.txt" | sed 's/^/  /'
echo "The 1k check (first_save_check.py: each AdamW state finite, forecast_query moves from 0):"
sed 's/^/  /' "$L/first_save_check_$RUN.txt" 2> /dev/null || echo "  (not yet)"
echo "The saves: each 5k. stop_at.sh ends the trainer after the 80k save. The elisa puller copies each save to S3, with the"
echo "  optimizer files of the stops 10, 20, 40, 60 and 80 and of the newest save."
