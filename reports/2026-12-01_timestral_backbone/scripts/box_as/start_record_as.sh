#!/bin/bash
# cf#513, 2026-12-21 (run_box_as_sphere_brief.md): start_record_ar.sh of box_ar for the 2 sphere runs on cf-513as.
# results/<run>/start_record.txt: the orders, the FLAGS, the checks 1 to 4 of the brief (1: the diff of the commit against
# e2c14843; 2: the resolved args against the twin with no sphere; 3: the forward pass on the GPU with a real batch; 4: the GPU
# tests of the commit and the first batch), the allocator, the code, the box, the first lines of train.log, the first steps (the
# rate, the data wait, the peak memory) and the 1k check.
#   bash start_record_as.sh <c|rep> <sha8> > <results/run>/start_record.txt
set -euo pipefail
WHICH=${1:?}; SHA8=${2:?}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_as; L=$W/logs
C=timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k
REP=timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k
case $WHICH in
  c) RUN=timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; G=0; TWIN=$C; TN="run C"; CN="[E]" ;;
  rep) RUN=timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; G=1; TWIN=$REP; TN="[C] + L_rep"; CN="[E+Lrep]" ;;
  *) echo "c or rep"; exit 2 ;;
esac
FL=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$CF/box_train/$RUN/run.env")
ALLOC=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$TRAIN_ALLOC_CONF"' _ "$CF/box_train/$RUN/run.env")
FULL=$(git -C "$W/code_$SHA8" rev-parse HEAD)
echo "The start of $CN = $RUN (cf#513) on cf-513as, 2026-12-21"
echo
echo 'The orders: the user (2026-12-21 13:26:41 UTC): "Why the timestral setting was writing in a way that turn off latent sphere. It'"'"'s not good. Fix the code and start on a separate machine [C] + L_rep with latent sphere and [C] + Latent sphere. [...] It means that each latent from the encoder has to be normalized on the sphere, period. And then, when the forecaster output a new latent, it'"'"'s also normalized on the sphere. It'"'"'s normalized after the sigreg, to not fuckup the sigred loss signal. It'"'"'s important the network "eat" normalized tokens, or they will be confused. We don'"'"'t normalize the embedded thingy." (2026-12-15 20:23:23 UTC): "Don'"'"'t change the recipie." The orchestrator: run_box_as_sphere_brief.md (the box cf-513as; the FLAGS of the twin with --latent-sphere true; the checks 1 to 4) and, about 13:45 UTC, the query tokens stay off the sphere (as e: a learned input embedding, as in run C).' | fold -s -w 118 | sed '2,$s/^/  /'
if [ "$WHICH" = c ]; then
  echo "The run: [E] (the code name of the user) = [C] + the latent sphere: the FLAGS of run C ($C) with --latent-sphere true. run_folder/run.env:"
else
  echo "The run: [E+Lrep] (the code name of the user) = [C] + L_rep + the latent sphere: the FLAGS of [C] + L_rep ($REP, its"
  echo "  elisa run.env) with --data-root /workspace/gift (as run C) and --latent-sphere true. run_folder/run.env:"
fi
echo "  $FL" | fold -s -w 116 | sed '2,$s/^/  /'
echo "The code: the sphere commit $FULL (runner/box_as/code_$SHA8 on elisa and /workspace/cf513/code_$SHA8 on the box, the slim snapshot of"
echo "  make_snapshot_slim.sh: no reports/ folder; md5 of the tree $(cd "$W/code_$SHA8" && find . -path ./.git -prune -o -type f ! -path '*/__pycache__/*' -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32) on elisa and on the box)."
echo "  The trainer, the heads and the scores (the Timestral decode) of this run use it. The twin with no sphere used e2c14843."
echo "Check 1 of the brief (the diff of the commit against e2c14843 touches only the sphere: code, tests, docs):"
sed 's/^/  /' "$L/check1_$SHA8.txt"
echo "Check 2 of the brief (args_check_as.py: vars(parse_args(...)) of the commit against that of the twin on e2c14843, on the CPU"
echo "  of elisa, before the start):"
grep -E "^(  run [01] |check 2 \(run $([ "$WHICH" = c ] && echo 0 || echo 1)|shape \(R$([ "$WHICH" = c ] && echo 0 || echo 1)\)|orchestrator |default of |args_check_as: )" "$L/args_check_as.txt" \
  | grep -E "$([ "$WHICH" = c ] && echo 'run 0|R0|orchestrator|default|args_check_as' || echo 'run 1|R1|default|args_check_as')" | sed 's/^  /    /; s/^\([^ ]\)/  \1/'
echo "The FLAGS strings (flags_check.py of make_run_as.sh; \"ref run\" in its text is $TN):"
if [ "$WHICH" = c ]; then sed -n '/^== the FLAGS check 1/,/^== the FLAGS check 2/p' "$L/make_run_as.log" | sed '$d'
else sed -n '/^== the FLAGS check 2/,/^== run.sh of run 0/p' "$L/make_run_as.log" | sed '$d'; fi | sed 's/^== /  /; s/^\([^ ]\)/    \1/'
echo "Check 3 of the brief (sphere_gpu_check.py on GPU $G of cf-513as before the start, the first batch of the run from the Hub stream:"
echo "  the copy was not complete yet, and check_local_copy.py --sha256 shows the same rows; torch.compile as in the run; pass A: one"
echo "  training step from init; pass B: random RMSNorm scales and a random forecast_query, so that each test can fail; roll_out:"
echo "  2 forecast blocks of the Timestral decode with no torch.compile):"
grep -E "^(code |first batch|pass A|pass B|roll_out|peak|sphere_gpu_check)" "$L/sphere_check_$RUN.log" | cut -c1-330 | sed 's/^/  /'
LA=$(sed -n 's/^pass A: loss \([0-9.]*\);.*/\1/p' "$L/sphere_check_$RUN.log"); L1=$(sed -n '2p' "$L/first_steps_$RUN/${RUN}_losses.csv" | cut -d, -f2)
echo "  The loss of pass A ($LA) equals the loss of step 1 of the trainer ($L1, the losses CSV): the same batch and the same init."
echo "  The same script on e2c14843 with --latent-sphere true (the sphere on e and on the query tokens) fails the tests of e and of"
echo "  the query tokens (logs/sphere_check_test_e2c14843.log of the runner folder)."
echo "Check 4 of the brief, part 1 (the GPU tests of the commit on GPU 1 of this box, pytest 9.0.1, before the start):"
awk '/gpu_tests: start tests\//{f=$NF} /^(=+ )?[0-9]+ (passed|failed)/{sub(/^=+ /,""); sub(/ =+$/,""); print "  " f ": " $0}' "$L/gpu_tests_${SHA8}_cf-513as.log"
echo "Check 4 of the brief, part 2 (the first batch, from the first lines of train.log):"
grep -E '^check 4: ' "$L/start_checks_$RUN.txt" | sed 's/^/  /'
echo "The data: the local copy /workspace/gift of GiftEvalPretrain at the revision 6830b624de7ed2b3d3e5b85bb6959d81dcc5d874"
echo "  (copy_gift.sh; check_local_copy.py --sha256: $(grep -E 'local copy: PASS' "$L/check_local_copy_cf-513as.log" | head -n 1 | cut -c1-80);"
echo "  the first 3 batches of the head stream of the local copy have the md5 of the Hub stream: $(cut -c1-40 "$L/head_batch_md5_cf-513as.log" 2> /dev/null)...)."
if [ "$WHICH" = rep ]; then
  echo "  [C] + L_rep read the Hub stream on elisa to its 25k save, then the local copy of cf-513ar: the same rows (sha256 = the Hub)."
  echo "  Its chunk order differs from that of this run from step 10,400 on (the elisa outage drew 33 chunks again) and from its"
  echo "  resume at 25k (a resume starts a new stream position). This run reads the chunk order of run C from step 1."
fi
echo "The allocator: $([ -n "$ALLOC" ] && echo "PYTORCH_CUDA_ALLOC_CONF=$ALLOC for the trainer only (run.sh exports TRAIN_ALLOC_CONF of run.env), as the trainer of [C] + L_rep" || echo "none, as the trainer of run C on cf-513an"). The allocator changes no math."
echo "The box: cf-513as (vast 67132547, 2x RTX 5090, 32,607 MiB each, Pennsylvania), GPU $G (CUDA_VISIBLE_DEVICES=$G in the environment"
echo "  of the trainer, nvidia-smi of GPU $G lists its PID). GPU 0: [E], GPU 1: [E+Lrep]. After its trainer, each GPU takes the 80k"
echo "  head and the 80k scores of its run. The head box cf-513at does the heads and the scores of 10k, 20k, 40k and 60k (the order"
echo "  of the orchestrator, about 14:20 UTC). See results/boxes_2026-12-21/box_record_cf-513as.txt."
echo "The start: $(grep -m 1 -E 'supervise: start 1 of' "$CF/$RUN/logs_box/supervise.log" 2> /dev/null | cut -c1-80 || echo 'see logs_box/supervise.log')."
echo "The first lines of train.log:"
sed 's/^/  /' "$L/start_checks_$RUN.txt" | grep -v '^  check 4' | cut -c1-240
echo "The first steps (train_sampler.sh, first_steps.py; the data wait: 100 % minus the mean GPU use from step ~100 to step 600):"
grep -E '^(rate|GPU use|CPU use|peak|data wait)' "$L/first_steps_$RUN/first_steps.txt" | sed 's/^/  /'
echo "The 1k check (first_save_check.py: each AdamW state finite, forecast_query moves from 0):"
sed 's/^/  /' "$L/first_save_check_$RUN.txt"
echo "The saves: each 5k. stop_at.sh ends the trainer after the 80k save. The elisa puller copies each save to S3, with the"
echo "  optimizer files of the stops 10, 20, 40, 60 and 80 and of the newest save."
