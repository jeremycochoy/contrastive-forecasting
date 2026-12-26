#!/bin/bash
# cf#513, 2026-12-22: results/<row>/start_record.txt of rows 6 and 10 of the L_align ablation (the orders of the orchestrator of about 20:25,
# 20:40, 21:00 and 21:15 UTC): the orders, the FLAGS, the checks (the resolved args; row 6: the GRU), the smoke test, the code, the box, the
# first lines of train.log, the first steps (the rate, the data wait, the peak), the Hub reads and the 1k check.
#   bash start_record_ab_av.sh <6|10> > <results/row>/start_record.txt
set -euo pipefail
WHICH=${1:?}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_av; L=$W/logs
EL=timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
case $WHICH in
  6) RUN=${EL}_ab06_gru; BOX="cf-513bb (vast 67392850, 1x RTX PRO 6000 Blackwell Workstation Edition, 97,887 MiB, disk 60 GB, 1.35 USD/h)"; SHA=3f352926; CH="--patch-embedding gru" ;;
  10) RUN=${EL}_ab10_dropout01; BOX="cf-513bc (vast 67396476, 1x RTX PRO 6000 Blackwell Server Edition, 97,887 MiB, disk 60 GB, 1.33 USD/h)"; SHA=df669ea0; CH="--dropout 0.1" ;;
  *) echo "6 or 10"; exit 2 ;;
esac
FL=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$CF/box_train/$RUN/run.env")
echo "The start of row $WHICH of the L_align ablation = $RUN (cf#513), 2026-12-22"
echo
echo "The orders (the orchestrator, from the order of the user to run every row; run_ablation_brief.md): rows 6 and 10 do not fit a 32 GB RTX"
echo "  5090 (OOM in the smoke tests of cf-513ax and cf-513az). 20:25 UTC: they train on the 96 GB GPUs of cf-513av. 20:40 UTC (money): row 6 on"
echo "  a new box cf-513bb, on the Hub stream; row 10 deferred. 21:00 UTC (the user, 20:57-20:58): row 10 now on a new box cf-513bc on the slow"
echo "  path (no torch.compile with dropout), then a resume on a fused attention kernel with dropout (an implementer writes it)."
[ "$WHICH" = 6 ] && { echo "  21:15 UTC (the user: «OK»): the GRU of --patch-embedding gru in the Timestral backbone read only the 16 values of a patch, with no"
  echo "  missing-value flags. The fix: commit 3f352926 = f2c21236 + only this fix (model.py and a test). The first start (f2c21236, from 20:45:48"
  echo "  to step 1,800 at 21:14:51) is kept as ${RUN}_noflags (box, elisa, S3). This run starts again from step 0 with 3f352926."; }
[ "$WHICH" = 10 ] && { echo "  22:40 UTC: the fused attention kernel with dropout is ready (commit df669ea0, code commit ac52aff0; torch.compile on with dropout)."
  echo "  The slow start (f2c21236, no torch.compile, from 21:05:11 to step 3,800 at 22:36:33, 0.709 steps/s) is kept as ${RUN}_slowpath"
  echo "  (box, elisa, S3). This run starts again from step 0 with df669ea0."; }
echo "The run: the FLAGS of [E+Lrep] ($EL, the run.env of box_archive/cf-513as_2026-12-21) with $CH after"
echo "  --latent-sphere true (the place of the other rows), the run name of the row, and no --data-root (the Hub stream: the disk of the box"
echo "  holds no local copy). run_folder/run.env:"
echo "  $FL" | fold -s -w 116 | sed '2,$s/^/  /'
echo "  TRAIN_LOOKAHEAD=4 (4 more Hub reads in flight; the batches stay the same), the allocator expandable_segments:True (as [E+Lrep])."
echo "The checks:"
if [ "$WHICH" = 6 ]; then grep -E "^(  |check|gru_check)" "$L/gru_check_bb.txt" | sed 's/^/  /' | cut -c1-250
else grep -E "^(  |args_check)" "$L/args_check_ab10_df.txt" | sed 's/^/  /' | cut -c1-250
  echo "  The GPU tests of the review (comment 7970579400) in the df669ea0 snapshot on cf-513bc, beside the trainer: pytest tests/test_kernels.py"
  echo "  tests/test_speed.py -k \"dropout or seed_gives\": $(grep -E '[0-9]+ passed' "$L/review_tests_df669ea0_cf-513bc.log" | tail -n 1 | sed -E 's/=+//g; s/^ +//')."; fi
echo "The smoke test (20 steps, batch 64, on GPU 2 of cf-513av beside a score, code f2c21236$([ "$WHICH" = 6 ] && echo ': the GRU before the fix' || echo ': the slow path')):"
grep -E "^(rc|smoke|\[)" "$L/smoke_ab$(printf %02d "$WHICH").txt" | sed 's/^/  /' | cut -c1-200
echo "The code: $(git -C "$W/code_$SHA" rev-parse HEAD) (runner/box_av/code_$SHA on elisa, /workspace/cf513/code_$SHA on the box, md5 of the tree"
echo "  $(cd "$W/code_$SHA" && find . -path ./.git -prune -o -type f ! -path '*/__pycache__/*' -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32) on both sides). The trainer, the heads and the scores of the row use it."
echo "The box: $BOX, GPU 0. The data: the Hub stream of GiftEvalPretrain at the revision 6830b624 (the token of the box)."
TL=$L/first_steps_$RUN/train.log
[ -s "$TL" ] && echo "  The Hub reads to step $(grep -E '^\[ *[0-9]+\]' "$TL" | tail -n 1 | sed -E 's/^\[ *([0-9]+)\].*/\1/'): $(grep -c -E 'range read .* failed' "$TL" || true) failed range reads (each read again), $(grep -c 'a chunk failed, retry' "$TL" || true) replaced chunks."
grep -E '^information: the first batch' "$L/start_checks_$RUN.txt" | sed 's/^/  /'
echo "The start: $(grep -m 1 -E 'supervise: start 1 of' "$CF/$RUN/logs_box/supervise.log" 2> /dev/null | cut -c1-80 || echo 'see logs_box/supervise.log')."
echo "The first lines of train.log:"
sed 's/^/  /' "$L/start_checks_$RUN.txt" | grep -v '^  information' | cut -c1-240
echo "The first steps (train_sampler.sh, first_steps.py; the data wait: 100 % minus the mean GPU use from step ~100 to step 600):"
grep -E '^(rate|GPU use|CPU use|peak|data wait)' "$L/first_steps_$RUN/first_steps.txt" | sed 's/^/  /'
echo "The 1k check (first_save_check.py: each AdamW state finite, forecast_query moves from 0):"
sed 's/^/  /' "$L/first_save_check_$RUN.txt"
echo "The saves: each 5k, to S3 through elisa with the optimizer files of the stops. Heads and 3 scores at 10k, 40k and 80k$([ "$WHICH" = 6 ] && echo ' (and 20k: the orchestrator, 21:00 UTC)')."
