#!/bin/bash
# cf#513, 2026-12-21: results/<run>/resume_record.txt of [C] + L_rep: its resume from the 25k pair on GPU 2 of cf-513ar (the order of
# the user, about 13:0x UTC, through the orchestrator: "You can move the [C]+LRep on the box once the box is ready."). It holds the
# order, the FLAGS check, the 25k pair, check_resume, the data (the local copy; a resume starts a new stream position), the
# allocator, the code, the box, the first lines of train.log, the first steps of the resume and the 30k check.
#   bash resume_record_rep1c.sh > <results/run>/resume_record.txt
set -euo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_ar; L=$W/logs
RUN=timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k
FL=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$CF/box_train/$RUN/run.env")
D=$L/first_steps_${RUN}_resume
echo "The resume of $RUN (cf#513) on cf-513ar, 2026-12-21"
echo
echo 'The order: the user (2026-12-21, about 13:0x UTC, through the orchestrator): "You can move the [C]+LRep on the box once the box is ready." The orchestrator: resume the run from its 25k pair on one GPU of cf-513ar, with its FLAGS, --resume <the 25k save> and --data-root /workspace/gift, to 80k, with the same 5 stops; check first that check_resume accepts the save. Runner 2 stopped the elisa trainer (RTX 4090, the Hub stream) right after its 25k save.' | fold -s -w 118 | sed '2,$s/^/  /'
echo "The run: the FLAGS of the elisa run (elisa_train/<run>/run.env) with --data-root /workspace/gift (make_run_rep1c_ar.sh):"
echo "  $FL" | fold -s -w 116 | sed '2,$s/^/  /'
sed -n '/^== the FLAGS check/,/^== run.sh/p' "$L/make_run_rep1c_ar.log" | sed '$d' | sed 's/^== /  /; s/^\([^ ]\)/    \1/'
echo "  supervise.sh adds --resume <the newest whole save> (run.sh): the 25k pair. The resumed trainer writes <run>_r2_* (train.py"
echo "  run_name), next to the elisa files of 10k, 20k and 25k."
echo "The 25k pair (copy_saves_rep1c.sh: from elisa to the box, the md5 of each file = the md5 of the S3 record of runner 2):"
grep -E '25k: .*(on the box|before)' "$L/copy_saves_rep1c.log" | sed -E 's/^[^ ]+ copy_saves_rep1c: 25k: /  /'
echo "check_resume (check_resume_ar.py on the CPU of the box, before the start):"
sed 's/^/  /' "$L/check_resume_$RUN.txt"
echo "The data: the local copy /workspace/gift of GiftEvalPretrain at the revision 6830b624de7ed2b3d3e5b85bb6959d81dcc5d874, the"
echo "  revision of the Hub stream of the elisa part (check_local_copy.py --sha256 PASS; the first 3 batches of the head stream of"
echo "  the local copy have the md5 of the Hub stream). A resume starts a new stream position (train.py seed_position: the real"
echo "  windows that the run read before). Thus the chunk order changes again from 25k. The data mix and the flags stay the same."
echo "The allocator: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True for the trainer only (as the elisa trainer). The heads and"
echo "  the scores run as those of run C."
echo "The code: /workspace/cf513/code_e2c14843 on the box (md5 of the tree $(cd "$CF/code_e2c14843" && find . -path ./.git -prune -o -type f ! -path '*/__pycache__/*' -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32), the same as on elisa)."
echo "The box: cf-513ar (vast 67124392, 4x RTX 5090, 32,607 MiB each, Bulgaria), GPU 2 (CUDA_VISIBLE_DEVICES=2 in the environment"
echo "  of the trainer, nvidia-smi of GPU 2 lists its PID). See results/boxes_2026-12-21/box_record.txt."
echo "The first lines of train.log:"
sed 's/^/  /' "$L/resume_checks_$RUN.txt" | cut -c1-240
echo "The first steps of the resume (train_sampler.sh, first_steps.py; the data wait: 100 % minus the mean GPU use from about 100"
echo "  to 600 steps after the resume, the measure of the elisa start):"
grep -E '^(rate|GPU use|CPU use|peak|data wait)' "$D/first_steps.txt" | sed 's/^/  /'
echo "The continuity at the resume (the elisa losses CSV to 25,000, the box losses CSV <run>_r2_losses.csv from 25,001):"
python3 - "$CF/elisa_train/$RUN/checkpoints/${RUN}_losses.csv" "$D/${RUN}_r2_losses.csv" <<'PY' | sed 's/^/  /'
import csv, statistics, sys
o = {int(r["step"]): r for r in csv.DictReader(open(sys.argv[1]))}
n = {int(r["step"]): r for r in csv.DictReader(open(sys.argv[2]))}
a, b = max(o), min(n)
print(f"the last elisa step {a:,}, the first box step {b:,}; ema_tau {float(o[a]['ema_tau']):.12f} then {float(n[b]['ema_tau']):.12f}; "
      f"rep_w {o[a].get('rep_w')} then {n[b].get('rep_w')}")
lo = [float(o[s]["loss"]) for s in range(a - 999, a + 1)]
first = sorted(n)[:700]
print(f"the mean loss: {statistics.mean(lo):.3f} (elisa, steps {a - 999:,} to {a:,}), {statistics.mean(float(n[s]['loss']) for s in first):.3f} "
      f"(box, steps {first[0]:,} to {first[-1]:,})")
PY
if [ -s "$L/first_save_check_${RUN}_resume.txt" ]; then
  echo "The 30k check (first_save_check.py on the first save of the resume: each AdamW state finite, forecast_query not 0):"
  sed 's/^/  /' "$L/first_save_check_${RUN}_resume.txt"
fi
echo "The saves: each 5k. stop_at.sh ends the trainer after the 80k save. The elisa puller copies each save to S3, with the"
echo "  optimizer files of the stops 40, 60 and 80 and of the newest save (the 10k and 20k pairs are in S3 from elisa)."
