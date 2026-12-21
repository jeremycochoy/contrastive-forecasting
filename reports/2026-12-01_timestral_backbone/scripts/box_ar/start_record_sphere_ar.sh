#!/bin/bash
# cf#513, 2026-12-21: results/<run>/start_record.txt of blue and orange with the latent sphere on cf-513ar (start_record_ar.sh for
# the sphere runs). The orders, the FLAGS, the checks of the orchestrator of 13:53 UTC (the resolved args, the norms and the first
# step on the GPU), check 4 (the first batch), the code f2c21236, the box, the first lines of train.log, the first steps and the 1k
# check. The checks of blue and orange against run C and the references of their loss (args_check_ar.txt) also hold: the sphere
# runs differ from blue and orange only in latent_sphere.
#   bash start_record_sphere_ar.sh <blue|orange> > <results/run>/start_record.txt
set -euo pipefail
WHICH=${1:?}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_ar; L=$W/logs
case $WHICH in
  blue) RUN=timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; OLD=timestral_w32768_d256h8_tau25_cw20_cov_p16_scratch_emaramp_b64_fb64_d2z80k; G=0 ;;
  orange) RUN=timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; OLD=timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_p16_scratch_emaramp_b64_fb64_d2z80k; G=1 ;;
  *) echo "blue or orange"; exit 2 ;;
esac
FL=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$CF/box_train/$RUN/run.env")
echo "The start of $RUN (cf#513) on cf-513ar, 2026-12-21"
echo
echo 'The orders: the user (2026-12-20 20:04:50 UTC): "We may want to try the Blue and orange with D2Z to 80k. Same architecture and data as the run C, simply change of the loss to the loss of contrastive blue." (20:04:52 UTC): "And then Orange." The user (2026-12-21, about 13:5x UTC, through the orchestrator): blue and orange train with the latent sphere. The user (13:58 UTC): start the sphere runs as early as possible, and "we don'"'"'t need the checkpoint of the wrong blue and wrong orange, it will use space for nothing". The orchestrator: commit f2c21236, the FLAGS of blue and orange with --latent-sphere true, from step 0 on GPUs 0 and 1 of cf-513ar.' | fold -s -w 118 | sed '2,$s/^/  /'
echo "The run: the FLAGS of $OLD with --latent-sphere true (make_run_sphere_ar.sh). run_folder/run.env:"
echo "  $FL" | fold -s -w 116 | sed '2,$s/^/  /'
echo "The no-sphere run of the same FLAGS started at 13:37:42 UTC and stopped at 14:01:15 UTC (its end_record.txt)."
echo "The FLAGS strings (flags_check.py; \"ref run\" in its text is the no-sphere run):"
if [ "$WHICH" = blue ]; then sed -n '/^== the FLAGS check: blue/,/^== the FLAGS check: orange/p' "$L/make_run_sphere_ar.log" | sed '$d'
else sed -n '/^== the FLAGS check: orange/,/^== run.env of blue/p' "$L/make_run_sphere_ar.log" | sed '$d'; fi | sed 's/^== /  /; s/^\([^ ]\)/    \1/'
echo "The resolved args (args_check_sphere_ar.py: f2c21236 for this run, e2c14843 for the no-sphere run, on the CPU of elisa):"
grep -E "^(  $WHICH with the sphere vs|$WHICH with the sphere:)" "$L/args_check_sphere_ar.txt" | sed 's/^  /    /; s/^\([^ ]\)/  \1/'
echo "  The no-sphere run passed the checks against run C and the reference of its loss (args_check_ar.txt): only the loss keys"
echo "  differ from run C. Thus this run differs from run C only in the loss keys and latent_sphere."
echo "The sphere on the GPU (sphere_check_ar.py on GPU $G of the box before the start: the model of the run, its first batch from the"
echo "  local copy, random RMSNorm scales and a random query vector as in tests/test_sphere.py of f2c21236):"
grep -v -E "Warning|warn|Triggered internally|^  check\(" "$L/sphere_check_$RUN.txt" | sed 's/^/  /'
echo "Check 4 (the data): the local copy /workspace/gift at the revision 6830b624 (check_local_copy.py --sha256 PASS)."
grep -E '^check 4: ' "$L/start_checks_$RUN.txt" | sed 's/^/  /'
echo "The allocator: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True for the trainer only. The heads and the scores: code f2c21236."
echo "The code: /workspace/cf513/code_f2c21236 on the box (md5 of the tree $(grep -o 'box [0-9a-f]* MATCH' "$L/code_f2c21236_cf-513ar.log" | cut -d' ' -f2), the"
echo "  same on elisa). Its files are those of git archive f2c21236 (no reports/, paper/, experiments/), with a .pytest_cache folder."
echo "  f2c21236 changes only model.py, train.py (the sphere), tests and docstrings against e2c14843. kernels.py and"
echo "  timestral_blocks.py of the GPU tests change only in a docstring (kernels.py) or not at all: no new GPU test."
echo "The box: cf-513ar (vast 67124392, 4x RTX 5090), GPU $G (CUDA_VISIBLE_DEVICES=$G in the environment of the trainer, nvidia-smi"
echo "  lists its PID). GPU 2: the trainer of [C] + L_rep, GPU 3: the heads. See results/boxes_2026-12-21/box_record.txt."
echo "The start: $(grep -m 1 -E 'supervise: start 1 of' "$CF/$RUN/logs_box/supervise.log" 2> /dev/null | cut -c1-80 || echo 'see logs_box/supervise.log')."
echo "The first lines of train.log:"
sed 's/^/  /' "$L/start_checks_$RUN.txt" | grep -v '^  check 4' | cut -c1-240
echo "The first steps (train_sampler.sh, first_steps.py; the data wait: 100 % minus the mean GPU use from step ~100 to step 600):"
grep -E '^(rate|GPU use|CPU use|peak|data wait)' "$L/first_steps_$RUN/first_steps.txt" | sed 's/^/  /'
if [ -s "$L/first_save_check_$RUN.txt" ]; then
  echo "The 1k check (first_save_check.py: each AdamW state finite, forecast_query moves from 0):"
  sed 's/^/  /' "$L/first_save_check_$RUN.txt"
fi
echo "The saves: each 5k. stop_at.sh ends the trainer after the 80k save. The elisa puller copies each save to S3, with the"
echo "  optimizer files of the stops 10, 20, 40, 60 and 80 and of the newest save. The heads of 10k to 60k: the head box"
echo "  cf-513at (the split of the orchestrator, 14:1x UTC). The 80k head: cf-513ar."
