#!/bin/bash
# cf#513, 2026-12-22 (run_box_av_f_brief.md): start_record_as.sh of box_as for [F] and [F+Lrep] on cf-513av.
# results/<run>/start_record.txt: the orders, the FLAGS, the checks 1 to 3 of the brief (1: the resolved args against [E] or [E+Lrep];
# 2: the GPU tests of the commit; 3: the forward pass on the GPU with a real batch: the attention scale of each layer), the allocator,
# the code, the box, the first lines of train.log, the first steps (the rate, the data wait, the peak memory) and the 1k check.
#   bash start_record_av.sh <f|frep> > <results/run>/start_record.txt
set -euo pipefail
WHICH=${1:?}; SHA8=3f3945b4; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_av; L=$W/logs
E=timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
EL=timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
case $WHICH in
  f) RUN=timestral_w32768_d512h8_align_cov_rep0_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k; G=0; TWIN=$E; TN="[E]"; CN="[F]"; RX=R0; TX="[F] vs [E]" ;;
  frep) RUN=timestral_w32768_d512h8_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k; G=1; TWIN=$EL; TN="[E+Lrep]"; CN="[F+Lrep]"; RX=R1; TX="[F+Lrep] vs [E+Lrep]" ;;
  *) echo "f or frep"; exit 2 ;;
esac
FL=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$CF/box_train/$RUN/run.env")
ALLOC=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$TRAIN_ALLOC_CONF"' _ "$CF/box_train/$RUN/run.env")
FULL=$(git -C "$W/code_$SHA8" rev-parse HEAD)
C3=$L/attn_scale_check_${RUN}_hub.log
echo "The start of $CN = $RUN (cf#513) on cf-513av, 2026-12-22"
echo
echo 'The orders: the user (2026-12-22 08:37:41 UTC): "I think I want to try [F] and [F+Lrep] which are E and E+Lrep, exactly the same configuration, but muPDepth configured so that trainng with muP at there current size change nothing, but when we double the head size to 64, then muPDepth kick in and adjust the LR and parameters. Can you do this? The two runs runing at the same time on a new machine and head scoring as soon as they come (maybe on the same machine) ?" (2026-12-15 20:23:23 UTC): "Don'"'"'t change the recipie." The orchestrator: run_box_av_f_brief.md (the box cf-513av, 4x RTX PRO 6000 WS; the FLAGS of the PR comment 7946330756; the checks 1 to 3; the start after its message "start [F]"). The change of order of the user (the orchestrator, about 11:50 UTC): "start both trainers NOW on the Hub stream (the same draws as the local copy), with the code 3f3945b4 and the FLAGS of PR comment 7946330756, no SIGReg factor. Do not wait for READY. Let the copy go on beside them; if a Hub 429 retry replaces a chunk, count it in the start record, as the earlier runs did."' | fold -s -w 118 | sed '2,$s/^/  /'
if [ "$WHICH" = f ]; then
  echo "The run: [F] (the code name of the user) = [E] ($E) with --width 512 (8 heads of 64) and muP based on [E]:"
else
  echo "The run: [F+Lrep] (the code name of the user) = [E+Lrep] ($EL) with --width 512 (8 heads of 64) and muP based on [E]:"
fi
echo "  --mup true --mup-base-width 256 --mup-base-layers 6 --mup-init-input 1 --mup-init-output 1 (at width 256 these flags change"
echo "  nothing: test_mup.py; at width 512 they set the attention scale sqrt(32) / 64, the rate 5e-4 and the weight decay 0.2 for most"
echo "  hidden weights, and a bias of the patch embedding sqrt(2) times larger: the PR comment 7946330756). run_folder/run.env:"
echo "  $FL" | fold -s -w 116 | sed '2,$s/^/  /'
echo "  These FLAGS are the string of the PR comment 7946330756 with no --data-root /workspace/gift (the order of about 11:50 UTC: the"
echo "  Hub stream, the same draws as the local copy). The trainer runs through train_lookahead.py with 4 more Hub reads in flight"
echo "  (TRAIN_LOOKAHEAD=4 of run.env, as the earlier Hub runs): the batches stay the same."
echo "The code: $FULL (runner/box_av/code_$SHA8 on elisa and /workspace/cf513/code_$SHA8 on the box, the slim snapshot of"
echo "  make_snapshot_slim.sh: no reports/ folder; md5 of the tree $(cd "$W/code_$SHA8" && find . -path ./.git -prune -o -type f ! -path '*/__pycache__/*' -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32) on elisa and on the box)."
echo "  The trainer, the heads and the scores (the Timestral decode) of this run use it until the next commit of the implementer"
echo "  (the brief: then each trainer stops right after its next save and resumes with the new code and the same FLAGS). $TN used f2c21236."
echo "Check 1 of the brief (args_check_av.py: vars(parse_args(...)) of $SHA8 against that of $TN on f2c21236, on the CPU of elisa, before"
echo "  the start; the brief allows width, the 5 muP flags, run_name and data_root):"
grep -F -e "  $TX: " -e "check 1 ($TX)" -e "shape ($RX)" "$L/args_check_av.txt" | sed 's/^  /    /; s/^\([^ ]\)/  \1/'
grep -E "^(information: the FLAGS of $([ "$WHICH" = f ] && echo 'E ' || echo 'EL ')|args_check_av: )" "$L/args_check_av.txt" | sed 's/^/  /'
echo "The FLAGS strings (flags_check.py, logs/flags_check_hub.txt; \"ref run\" in its text is $TN):"
if [ "$WHICH" = f ]; then sed -n '/^== the FLAGS check 1/,/^== the FLAGS check 2/p' "$L/flags_check_hub.txt" | sed '$d'
else sed -n '/^== the FLAGS check 2/,/^== end/p' "$L/flags_check_hub.txt" | sed '$d'; fi | sed 's/^== /  /; s/^\([^ ]\)/    \1/'
echo "Check 2 of the brief (the GPU tests of the commit on GPU 2 of this box, pytest 9.0.1, before the start):"
awk '/gpu_tests: start tests\//{f=$NF} /^(=+ )?[0-9]+ (passed|failed)/{sub(/^=+ /,""); sub(/ =+$/,""); print "  " f ": " $0}' "$L/gpu_tests_${SHA8}_cf-513av.log"
echo "Check 3 of the brief (attn_scale_check.py on cf-513av before the start, the first batch of the run from the Hub stream, as the run;"
echo "  part 1: the model of the run with torch.compile; part 2: one forward pass of the training objective with no torch.compile and"
echo "  a recorder of the scale of each attention call; the brief: the attention scale of each layer is sqrt(32) / 64):"
grep -E "^(code |the scale of the test|first batch|part 1 \(|part 1:|part 2: x|part 2: the model|peak|attn_scale_check)" "$C3" | cut -c1-330 | sed 's/^/  /'
n_ok=$(grep -c -E "^part 2: (transformer|teacher)[^:]*: PASS" "$C3" || true); n_all=$(grep -c -E "^part 2: (transformer|teacher)" "$C3" || true)
echo "  part 2: $n_ok of $n_all layers (6 encoder, 6 forecaster, 6 EMA teacher encoder) PASS; the first: $(grep -m 1 -E '^part 2: transformer.encoder_layers.0:' "$C3" | sed -E 's/^part 2: [^:]*: PASS: //' | cut -c1-150)"
CTRL=$L/attn_scale_check_${RUN}_hub_control.log
[ -s "$CTRL" ] && echo "  The control (the same script with no muP flag, --expect-fail): $(grep -E '^attn_scale_check' "$CTRL" | tail -n 1 | cut -c1-160); its first layer: $(grep -m 1 -E '^part 2: transformer.encoder_layers.0:' "$CTRL" | sed -E 's/^part 2: [^:]*: //' | cut -c1-120)."
SS=$L/save_scale_check_${RUN}_1k_3f3945b4.txt
[ -s "$SS" ] && echo "  The 1k save of the run, loaded with M.load_backbone of 3f3945b4 (as train_head.py and score.py), on the CPU (save_scale_check.py): $(grep -E '^the attribute attn_scale' "$SS" | cut -c1-110); $(tail -n 1 "$SS")."
N1=$L/attn_scale_check_${RUN}_hub_1bf9dba2.log
[ -s "$N1" ] && echo "  The same check with the code 1bf9dba2 (the next commit of the implementer, staged on the box): $(grep -E '^attn_scale_check' "$N1" | tail -n 1 | cut -c1-80)."
echo "The data: the trainer reads the Hub stream of GiftEvalPretrain at the revision 6830b624de7ed2b3d3e5b85bb6959d81dcc5d874 (the"
echo "  token of the box). The copy of the box (/workspace/gift, copy_gift.sh) went on beside the trainers; the heads read it after"
echo "  its check (READY: check_local_copy.py --sha256, the first 3 batches of the head stream = the Hub stream)."
TL=$L/first_steps_$RUN/train.log   # the copy of train.log at the first steps (start_av.sh): the counts at the start
if [ -s "$TL" ]; then
  echo "  The Hub reads of the trainer to step $(grep -E '^\[ *[0-9]+\]' "$TL" | tail -n 1 | sed -E 's/^\[ *([0-9]+)\].*/\1/'): $(grep -c -E 'range read .* failed' "$TL" || true) failed range reads" \
       "(data.py reads the same bytes again, up to 20 tries), $(grep -c 'a chunk failed, retry' "$TL" || true) replaced chunks (after 20 failed reads of one range," \
       "the pool draws a new chunk: the line 'a chunk failed, retry'), $(grep -c 'a source file failed, retry' "$TL" || true) small files read again (the same file)."
fi
grep -E '^information: the first batch' "$L/start_checks_$RUN.txt" | sed 's/^/  /'
echo "The allocator: $([ -n "$ALLOC" ] && echo "PYTORCH_CUDA_ALLOC_CONF=$ALLOC for the trainer only (run.sh exports TRAIN_ALLOC_CONF of run.env), as the trainer of $TN" || echo "none, as the trainer of $TN"). The allocator changes no math."
echo "  run.env also exports NUMPY_MADVISE_HUGEPAGE=0 (the fix of cf-513ar for the stalls of numpy in memory compaction): no change of the math."
echo "The box: cf-513av (vast 67307019, 4x RTX PRO 6000 Blackwell Workstation Edition, 97,887 MiB each, British Columbia), GPU $G"
echo "  (CUDA_VISIBLE_DEVICES=$G in the environment of the trainer, nvidia-smi of GPU $G lists its PID). GPU 0: [F], GPU 1: [F+Lrep]."
echo "  GPUs 2 and 3: the head and the 3 scores of each stop when its save pair is in S3 (jobs_av.sh); the GPU of a trainer takes"
echo "  heads and scores after its trainer. See results/boxes_2026-12-22/box_record_cf-513av.txt."
echo "The start: $(grep -m 1 -E 'supervise: start 1 of' "$CF/$RUN/logs_box/supervise.log" 2> /dev/null | cut -c1-80 || echo 'see logs_box/supervise.log')."
echo "The first lines of train.log:"
sed 's/^/  /' "$L/start_checks_$RUN.txt" | grep -v '^  information' | cut -c1-240
echo "The first steps (train_sampler.sh, first_steps.py; the data wait: 100 % minus the mean GPU use from step ~100 to step 600):"
grep -E '^(rate|GPU use|CPU use|peak|data wait)' "$L/first_steps_$RUN/first_steps.txt" | sed 's/^/  /'
echo "The 1k check (first_save_check.py: each AdamW state finite, forecast_query moves from 0):"
sed 's/^/  /' "$L/first_save_check_$RUN.txt"
echo "The saves: each 5k. stop_at.sh ends the trainer after the 80k save. The elisa puller copies each save to S3, with the"
echo "  optimizer files of the stops 10, 20, 40, 60 and 80 and of the newest save."
