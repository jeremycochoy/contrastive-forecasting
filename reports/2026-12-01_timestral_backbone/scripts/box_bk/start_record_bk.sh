#!/bin/bash
# cf#513, 2026-12-24 (run_box_bk_l9fixed_brief.md): the start record of [L9-Fixed], from the logs of the start (start_bk.sh, check_step1_bk.sh,
# args_check_bk.py, gpu_tests_bk.sh), to <the results folder of the report>/<run>/start_record.txt. It also copies the run folder files
# (run.env, score.env) to <run>/box_files_cf-513bk/.
#   bash start_record_bk.sh <the results folder of the report>
set -euo pipefail
RES=${1:?}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_bk; L=$W/logs
RUN=timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k; D=$RES/$RUN
L9=timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z130k
mkdir -p "$D/box_files_cf-513bk"
cp -p "$CF/box_train/$RUN/run.env" "$CF/box_train/$RUN/score.env" "$CF/box_train/$RUN/stops_gpu1_bk.sh" "$D/box_files_cf-513bk/"
FL=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$CF/box_train/$RUN/run.env")
F=$L/first_steps_$RUN
{
echo "The start of [L9-Fixed] = $RUN (cf#513, PR #527), 2026-12-24"
echo
echo "The order: run_box_bk_l9fixed_brief.md of the orchestrator (22:47 UTC). The words of the user (UTC, 2026-12-24):"
echo "  21:58:09: «Thats why it doesn't work the muP. You can't mix CompleteP and muP together. MuP Depth has to be muP depth and nothing"
echo "  else. So we need to do L9-Fixed that is muP with the real muPDepth's paper rule, and we will just decay to zero to 130k samples. We"
echo "  will check that on the trajectory it's quickly bellow the broken L9. If it's not really looking better after 40k steps, It's"
echo "  probably worth stopping.»"
echo "  22:11:17: «Complete P should use width and depth complete P rule. muP should use width and depth MuP rule. No mixing.»"
echo "The run: the FLAGS of [L9] ($L9, line 7 of the run.env of box_files_cf-513bc) with the run name of [L9-Fixed], on the code 756450d0:"
echo "  its --mup true is muP for the width and Depth-muP for the depth (Tensor Programs VI): each residual branch x sqrt(6/9) and the AdamW"
echo "  rate of each weight matrix of a branch x sqrt(6/9), at 9 layers on the base of 6. [L9] had the branch scale 6/9 and no depth rule"
echo "  of the rate. Seed 1, 130,000 steps, D2Z to 130k, the Hub stream (no --data-root). Width 256 = the base width: no attention scale."
echo "box_files_cf-513bk/run.env (TRAIN_LOOKAHEAD=4: 4 more Hub reads in flight, the batches stay the same):"
fold -s -w 118 <<< "$FL" | sed 's/^/  /'
echo
echo "The checks before the start (the brief):"
echo "1. The resolved args (args_check_bk.py, on the CPU of elisa) and the muP record of a step-1 save:"
sed 's/^/    /' "$L/args_check_bk.txt"
grep -E "the step-1 save .*muP record" "$L/check_step1_save.txt" | sed 's/^/    /'
echo "    The step-1 save: the trainer of the run (run.sh, train_lookahead.py) with the FLAGS + --save-at 1 in a copy of the run folder on GPU 0"
echo "    (check_step1_bk.sh). It stopped after its save of step 1; its .pth files left the box after the check."
grep -E "^first batch" "$L/check_step1_bk.txt" | head -n 1 | sed 's/^/    its /'
[ -s "$L/first_save_mup_$RUN.txt" ] && sed 's/^/    the first save of the run: /' "$L/first_save_mup_$RUN.txt" | head -n 2
echo "2. The GPU tests of 756450d0 on GPU 1 (gpu_tests_box_bk.sh, pytest 9.0.1):"
grep -E "^20.*GPU TESTS" "$L/events.log" | tail -n 1 | sed -E 's/^[^ ]+ GPU TESTS 756450d0 on cf-513bk GPU 1: /    /' | fold -s -w 118 | sed '2,$s/^/    /'
echo "3. On the GPU, the step-1 model (check_step1_bk.py model, train.build of the FLAGS on GPU 0) and the step-1 save (CPU):"
sed 's/^/    /' "$L/check_step1_model.txt"
grep -E "its optimizer file|load_backbone|^PASS" "$L/check_step1_save.txt" | sed 's/^/    the step-1 save: /'
echo "    Note: the first run of the save check (23:05:40 UTC) gave FAIL for the optimizer file. It was a bug of check_step1_bk.py: it read the"
echo "    parameter indices of the optimizer file in the order of named_parameters, and optimizer.state_dict() numbers them group by group."
echo "    The fixed check (load_state_dict into the AdamW of the FLAGS, each parameter by identity) passed on the same save."
echo
echo "The code: 756450d0d7c3f7b298b17668b1a73a28f791cdfd ($CF/code_756450d0 on elisa, /workspace/cf513/code_756450d0 on the box, md5 of the"
echo "  tree d7d529c843d2853f7ee5c848b7fe3781 on both sides). The trainer, the heads and the scores use it."
echo "The box: cf-513bk (vast 67822973, 2 x RTX 5090, 32,607 MiB each, Taiwan, 1.174 USD/h, 224 CPU cores, disk 60 GB), the trainer on GPU 0."
echo "  The data: the Hub stream of GiftEvalPretrain with the token of [L9] (/root/.cf513_hf_token2). The Hub gate of the box: $(grep -o 'network interfaces [0-9.]* MB/s' "$L/first_steps_bk.log" | head -n 1) (gate 80: FAIL)."
echo "The first lines of train.log:"
sed 's/^/  /' "$L/start_checks_$RUN.txt" | cut -c1-220
echo "The first steps (train_sampler.sh, first_steps.py. The data wait: 100 % minus the mean GPU use from step ~100 to step 600):"
grep -v -E "^$" "$F/first_steps.txt" | sed 's/^/  /'
echo "The 1k check (first_save_check.py: each AdamW state finite, forecast_query moves from 0):"
sed 's/^/  /' "$L/first_save_check_$RUN.txt"
echo "The plan: a save each 5k, each to S3 through elisa (s3://model.artifacts/manual/cf_runs/cf-513/$RUN/), with the optimizer files of 10k,"
echo "  20k, 40k, 80k and 130k and of the newest save. On GPU 1, one job at a time (an [L9] head peaks near 29.5 GB of 32 GB): for 10k,"
echo "  20k and 40k, the head (train_head.py of 756450d0, D2Z 15k, --covariates --schedule linear --steps 15000, the Hub stream), then 3"
echo "  scores (the Timestral decode, contexts 32,768, 8,192 and 1,024). No score fits on GPU 0 beside the trainer (31,601 MiB of 32,607 at"
echo "  step 1). The trainer does not wait at 40k. 80k and 130k heads only on the word of the orchestrator."
} > "$D/start_record.txt"
echo "$D/start_record.txt: $(wc -l < "$D/start_record.txt") lines"
