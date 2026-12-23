#!/bin/bash
# cf#513, 2026-12-23 (the order of the orchestrator of about 00:33 UTC: the second Hub token for cf-513bd and cf-513be):
# results/<run>/resume_record.txt of [L9] (cf-513bd) or [C0 seed 2] (cf-513be) after the token switch (switch_tok.sh at the 5k save):
# the order, the Hub reads of the first part, the steps and their times (logs/switch_<run>.txt), check_resume_av.py, the change of run.env,
# the token of the resumed trainer (an md5 test, no token printed), the 429 lines after the resume and the first steps of the resume.
#   bash resume_record_tok.sh <bd|be> > <results/run>/resume_record.txt
set -euo pipefail
X=${1:?}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_av; L=$W/logs
O="-o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR"
case $X in
  bd) RUN=timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z130k; CN="[L9]"; SHA=df669ea0
      B=root@66.109.25.92; BP=61153 ;;
  be) RUN=timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC0_seed2; CN="[C0 seed 2]"; SHA=f2c21236
      B=root@204.244.133.155; BP=33917 ;;
  *) echo "bd or be"; exit 2 ;;
esac
D=$CF/box_train/$RUN; S=$L/first_steps_${RUN}_resume; H=/workspace/cf513/$RUN
read -r K NFAIL N429 NCHUNK NFILE MAXTRY < "$L/hub_reads_part1_$RUN.txt"
xa() { timeout 60 ssh -n $O -p "$BP" "$B" "$@"; }
# The token test: the md5 of the HF_TOKEN value of the trainer process against the md5 of each token file. Only the result is printed.
TOK=$(xa 'P=$(pgrep -f "train.py" | head -n 1); a=$(tr "\0" "\n" < /proc/$P/environ | sed -n "s/^HF_TOKEN=//p" | tr -d "[:space:]" | md5sum | cut -c1-32)
t1=$(tr -d "[:space:]" < /root/.cf513_hf_token | md5sum | cut -c1-32); t2=$(tr -d "[:space:]" < /root/.cf513_hf_token2 | md5sum | cut -c1-32)
if [ "$a" = "$t2" ]; then echo "the second token"; elif [ "$a" = "$t1" ]; then echo "the agent token"; else echo "neither token file"; fi')
AFTER=$(xa "n=\$(grep -n 'resumed $H' $H/logs/train.log | head -n 1 | cut -d: -f1); tail -n +\$n $H/logs/train.log | grep -c ' 429' || true; tail -n 1 $H/logs/train.log | sed -E 's/^\[ *([0-9]+)\].*/\1/'" | tr '\n' ' ')
read -r N429B STEPB <<< "$AFTER"
echo "The resume of $CN = $RUN (cf#513) on cf-513$X, 2026-12-23"
echo
echo "The order (the orchestrator, about 00:33 UTC): give cf-513bd and cf-513be the second Hub token (the one of cf-513ax). If they run"
echo "  already, count their 429 retries. If the count grows, switch them at their first save (5k): stop right after the save and"
echo "  resume with the second token. The count grew (4 boxes read with the agent token), thus switch_tok.sh switched $CN at its 5k save."
echo "The first part (start_record.txt): code $SHA, the Hub stream with the agent token (TRAIN_LOOKAHEAD=4), from step 0 to the ${K}k save."
echo "  The Hub reads of the first part: $NFAIL failed range reads ($N429 lines with the HTTP code 429). data.py read each of them again with"
echo "  the same bytes (at most ${MAXTRY%%/*} tries of one read, of 20). Replaced chunks: $NCHUNK (a replaced chunk is the line 'a chunk failed, retry':"
echo "  after 20 failed reads of one range, the pool draws a new chunk). Small files read again: $NFILE (the same file)."
echo "The steps and their times (UTC, logs/switch_$RUN.txt of the runner):"
grep -E '^2026' "$L/switch_$RUN.txt" | sed -E 's/^2026-12-2[0-9]T([0-9:]+)Z /  \1 /' | fold -s -w 150 | sed -E '/^  [0-9]{2}:/!s/^/           /'
echo "The check of the resume (check_resume_av.py on the CPU of the box, with the code of the resume):"
sed 's/^/  /' "$L/check_resume_${RUN}_${K}k.txt" | cut -c1-260
echo "run.env of the resume against run.env of the first part (run.env.r1, no comment lines). The code and the FLAGS stay:"
diff <(grep -v '^#' "$D/run.env.r1") <(grep -v '^#' "$D/run.env") | grep '^[<>]' | sed 's/^/  /' | cut -c1-400 || true
echo "The token of the resumed trainer (the md5 of HF_TOKEN in the trainer process against the md5 of each token file): $TOK."
echo "  The 429 lines of train.log after the resume, to step $STEPB: $N429B."
if [ -s "$S/first_steps.txt" ]; then
  echo "The first steps of the resume (train_sampler.sh, first_steps.py. The data wait: 100 % minus the mean GPU use from step ~100 to"
  echo "  step 600 of the resume. The steps count from the resume):"
  grep -E '^(rate|GPU use|CPU use|peak|data wait)' "$S/first_steps.txt" | sed -e 's/^/  /' -e 's/; /, /g'
fi
echo "The data of the resume: the Hub stream with the second token. A resume starts a new stream position (train.seed_position from"
echo "  the rows of the save): from step $((K * 1000 + 1)), the chunk order differs from that of a run with no stop. The data mix, the rows of"
echo "  a step and the flags stay. The files of the resume: ${RUN}_r2_losses.csv and the saves."
