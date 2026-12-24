#!/bin/bash
# cf#513, 2026-12-22 (the orders of the orchestrator of about 12:25 and 12:35 UTC: "Write the switch steps and times in the records"):
# results/<run>/resume_record.txt of one trainer of cf-513av after its switch (switch_av.sh, then switch2_av.sh): the orders, the steps
# and their times (logs/switch_<run>.txt), the Hub reads of the first part, check_resume_av.py, the changes of run.env and score.env,
# the first steps of the resume, and the data note (a resume starts a new stream position).
#   bash resume_record_av.sh <f|frep|bn> > <results/run>/resume_record.txt
set -euo pipefail
WHICH=${1:?}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_av; L=$W/logs
case $WHICH in
  f) RUN=timestral_w32768_d512h8_align_cov_rep0_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k; CN="[F]"; NEW=1bf9dba2; REF="[E]" ;;
  frep) RUN=timestral_w32768_d512h8_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k; CN="[F+Lrep]"; NEW=1bf9dba2; REF="[E+Lrep]" ;;
  bn) RUN=timestral_w32768_d256h8_tau25_cw20_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k; CN="[BN]"; NEW=f2c21236; REF="blue with the sphere" ;;
  *) echo "f, frep or bn"; exit 2 ;;
esac
D=$CF/box_train/$RUN; S=$L/first_steps_${RUN}_resume
read -r K NFAIL N429 NCHUNK NFILE MAXTRY < "$L/hub_reads_part1_$RUN.txt"
echo "The resume of $CN = $RUN (cf#513) on cf-513av, 2026-12-22"
echo
echo 'The orders (the orchestrator): about 12:25 UTC, as the user asked: "deploy the new code now [...] For [F] and for [F+Lrep], each at its own next save: stop the trainer right after that save and resume it with the code 1bf9dba2 and the same FLAGS, plus the 5 muP flags. If the local copy is READY by then, resume with --data-root /workspace/gift (the same draws as the Hub stream); else stay on the stream. For [BN]: stay on f2c21236 [...] Write the switch steps and times in the records". About 12:35 UTC: "the shared Hub token gives 429 since about 12:20 UTC [...] Move all 3 trainers to the local copy at their next save, as soon as the copy is READY [...] and [BN] too (do not wait for the 20 % rule). Count for each run the chunks that a retry replaced while on the stream [...] Do not start a run from step 0: resume only." (The 429 lines came from 2 trainers of another box on the same token, 12:19:41 to 12:26 UTC: the message of the cf-513aw runner.)' | fold -s -w 118 | sed '2,$s/^/  /'
echo "The first part (start_record.txt): the code $([ "$WHICH" = bn ] && echo f2c21236 || echo 3f3945b4), the Hub stream (TRAIN_LOOKAHEAD=4), from step 0 to the ${K}k save."
echo "  The Hub reads of the first part: $NFAIL failed range reads ($N429 lines with the HTTP code 429). data.py read each of them again with"
echo "  the same bytes (at most ${MAXTRY%%/*} tries of one read, of 20). Replaced chunks: $NCHUNK (a replaced chunk is the line 'a chunk failed, retry':"
echo "  after 20 failed reads of one range, the pool draws a new chunk). Small files read again: $NFILE (the same file). Thus the stream of"
echo "  the first part (the chunks and the windows) is that of $REF to the ${K}k save (the same seed, the same position, no replaced chunk)."
echo "The steps and their times (UTC, logs/switch_$RUN.txt of the runner):"
grep -E '^2026' "$L/switch_$RUN.txt" | sed -E 's/^2026-12-22T([0-9:]+)Z /  \1 /' | fold -s -w 150 | sed -E '/^  [0-9]{2}:/!s/^/           /'
echo "The check of the resume (check_resume_av.py on the CPU of the box, with the code of the resume):"
sed 's/^/  /' "$L/check_resume_${RUN}_${K}k.txt" | cut -c1-260
echo "run.env of the resume against run.env of the first part (run.env.r1; no comment lines):"
diff <(grep -v '^#' "$D/run.env.r1") <(grep -v '^#' "$D/run.env") | grep '^[<>]' | sed 's/^/  /' | cut -c1-400 || true
echo "score.env: $(grep '^SCORE_CODE' "$D/score.env")"
if [ -s "$S/first_steps.txt" ]; then
  echo "The first steps of the resume (train_sampler.sh, first_steps.py; the data wait: 100 % minus the mean GPU use from step ~100 to step"
  echo "  600 of the resume; the steps count from the resume):"
  grep -E '^(rate|GPU use|CPU use|peak|data wait)' "$S/first_steps.txt" | sed 's/^/  /'
fi
echo "The data of the resume: the local copy /workspace/gift (READY at 12:43:01 UTC: the sha256 of each file = the Hub). A resume starts"
echo "  a new stream position (train.seed_position from the rows of the save): from step $((K * 1000 + 1)), the chunk order differs from that of"
echo "  $REF. The data mix, the rows of a step and the flags stay. The files of the resume: ${RUN}_r2_* (losses CSV and saves)."
