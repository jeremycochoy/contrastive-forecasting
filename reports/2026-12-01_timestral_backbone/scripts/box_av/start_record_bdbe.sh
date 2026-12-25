#!/bin/bash
# cf#513, 2026-12-23 (the order of the orchestrator of about 00:20 UTC): results/<run>/start_record.txt of [L9] (cf-513bd) and [C0 seed 2]
# (cf-513be): the order, the FLAGS, the checks (the resolved args; [L9]: the parameters and the muP scales), the code, the box, the first
# lines of train.log, the first steps (the rate, the data wait, the peak), the Hub reads and the 1k check.
#   bash start_record_bdbe.sh <bd|be|bh> > <results/run>/start_record.txt
# 2026-12-23 14:3x UTC: also bh (blue seed 3 on cf-513bh, its checks: args_check_c0s3_av.py).
set -euo pipefail
X=${1:?}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_av; L=$W/logs
case $X in
  bd) RUN=timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z130k; SHA=df669ea0; NAME="[L9]"
      BOX="cf-513bd (vast 67422842, 1x RTX PRO 6000 Blackwell Server Edition, 97,887 MiB, disk 60 GB, a CPU quota of 15)"
      WHAT="the 9 + 9 layer run of the scaling report (PR #524): the FLAGS of [E+Lrep] with --steps 130000 (D2Z to 130k), --encoder-layers 9 --forecaster-layers 9 and muP based on [E] (--mup true --mup-base-width 256 --mup-base-layers 6 --mup-init-input 1 --mup-init-output 1)"
      STOPSX="10k, 20k, 40k, 80k and 130k" ;;
  be) RUN=timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC0_seed2; SHA=f2c21236; NAME="[C0 seed 2]"
      BOX="cf-513be (vast 67422879, 1x RTX 5090, 32,607 MiB, disk 60 GB, 12 CPUs, 31 GB RAM)"
      WHAT="row C0 of the contrastive ablation with the seed 2 (the seed band): the FLAGS of blue with the sphere with --seed 2 (in place of 1)"
      STOPSX="10k, 20k, 40k and 80k" ;;
  bh) RUN=timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC0_seed3; SHA=f2c21236; NAME="[C0 seed 3]"
      BOX="cf-513bh (vast 67534072, 1x RTX 5090, 32,607 MiB, disk 1,100 GB, 128 CPUs, 503 GB RAM)"
      WHAT="a third seed of blue with the sphere (the seed band, the order of about 13:35 UTC): the FLAGS of blue with the sphere with --seed 3 (in place of 1), the second token"
      STOPSX="10k, 20k, 40k and 80k (10k, 20k and 40k on cf-513bg from its local copy, 80k on this box)" ;;
  *) echo "bd, be or bh"; exit 2 ;;
esac
FL=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$CF/box_train/$RUN/run.env")
echo "The start of $NAME = $RUN (cf#513), 2026-12-23"
echo
echo "The order: the orchestrator (about 00:20 UTC, the orders of the user): $WHAT. On a new box, the Hub stream (a disk of 60 GB holds no local copy), code $SHA." | fold -s -w 118 | sed '2,$s/^/  /'
echo "run_folder/run.env (no --data-root: the Hub stream. TRAIN_LOOKAHEAD=4: 4 more Hub reads in flight, the batches stay the same):"
echo "  $FL" | fold -s -w 116 | sed '2,$s/^/  /'
if [ "$X" = bh ]; then
  echo "The checks (args_check_c0s3_av.py, on the CPU of elisa, before the start):"
  sed 's/^/  /' "$L/args_check_c0s3_av.txt" | cut -c1-250
else
echo "The checks (args_check_bdbe_av.py, on the CPU of elisa, before the start):"
grep -F -e "$NAME" "$L/args_check_bdbe_av.txt" | sed 's/^/  /' | cut -c1-250
fi
if [ "$X" = bh ]; then :
elif [ "$X" = bd ]; then
  echo "  The result of args_check_bdbe_av.py is FAIL only for the parameter count. The order gave 17.14M parameters. train.py counts"
  echo "    16,980,299 trained parameters for these FLAGS (also its first log line). The FLAGS are those of the order."
  echo "  The muP scales: no attention scale (the head size 32 is the base head size 256/8), the branch scale 6/9 in each layer: as expected."
else
  echo "  The result of args_check_bdbe_av.py is FAIL only for the parameter count of [L9] (its start record). The checks of [C0 seed 2] PASS."
fi
echo "The code: $(git -C "$W/code_$SHA" rev-parse HEAD) (runner/box_av/code_$SHA on elisa, /workspace/cf513/code_$SHA on the box, md5 of the tree"
echo "  $(cd "$W/code_$SHA" && find . -path ./.git -prune -o -type f ! -path '*/__pycache__/*' -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32) on both sides). The trainer, the heads and the scores use it."
echo "The box: $BOX, GPU 0. The data: the Hub stream of GiftEvalPretrain at the revision 6830b624 (the agent token, then the second token from the 5k save: resume_record.txt)."
TL=$L/first_steps_$RUN/train.log
[ -s "$TL" ] && echo "  The Hub reads to step $(grep -E '^\[ *[0-9]+\]' "$TL" | tail -n 1 | sed -E 's/^\[ *([0-9]+)\].*/\1/'): $(grep -c -E 'range read .* failed' "$TL" || true) failed range reads (each read again with the same bytes: 4 trainers of 4 boxes read with one token), $(grep -c 'a chunk failed, retry' "$TL" || true) replaced chunks."
grep -E '^information: the first batch' "$L/start_checks_$RUN.txt" | sed 's/^/  /'
[ "$X" = be ] && echo "  The first batch differs from that of [E] and blue: the seed 2 draws other rows (the expected result)."
echo "The first lines of train.log:"
sed 's/^/  /' "$L/start_checks_$RUN.txt" | grep -v '^  information' | cut -c1-240
echo "The first steps (train_sampler.sh, first_steps.py. The data wait: 100 % minus the mean GPU use from step ~100 to step 600):"
grep -E '^(rate|GPU use|CPU use|peak|data wait)' "$L/first_steps_$RUN/first_steps.txt" | sed -e 's/^/  /' -e 's/; /, /g'
echo "The 1k check (first_save_check.py: each AdamW state finite, forecast_query moves from 0):"
sed 's/^/  /' "$L/first_save_check_$RUN.txt"
echo "The saves: each 5k, to S3 through elisa with the optimizer files of the stops. Heads and 3 scores at $STOPSX."
