#!/bin/bash
# cf#513, 2026-12-22 (the order of the user via the orchestrator, about 12:00 UTC): results/<[BN]>/start_record.txt of the third trainer
# of cf-513av: the order, the FLAGS and their source, the FLAGS check, the check of the resolved args against blue with the sphere, the
# code, the box, the first lines of train.log, the first steps (the rate, the data wait, the peak memory), the Hub reads and the 1k
# check.
#   bash start_record_bn_av.sh > <results/[BN]>/start_record.txt
set -euo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_av; L=$W/logs
RUN=timestral_w32768_d256h8_tau25_cw20_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
BS=timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
FL=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$CF/box_train/$RUN/run.env")
FULL=$(git -C "$W/code_f2c21236" rev-parse HEAD)
echo "The start of [BN] = $RUN (cf#513) on cf-513av, 2026-12-22"
echo
echo 'The order: the user via the orchestrator (about 12:00 UTC): "add a third trainer on cf-513av now, on GPU 3, on the Hub stream like [F]. Run: blue with the sphere and no representation pair, name timestral_w32768_d256h8_tau25_cw20_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k. Code: f2c21236, the code of blue with the sphere [...] FLAGS: exactly those of blue with the sphere, plus --representation-pair false and the new --run-name. [...] Check that the resolved args differ from those of blue only in representation_pair and run_name. Saves to S3 as for [F]. Heads and 3 scores at 10k, 20k, 40k and 80k, on GPU 2. The [F] heads keep the first place, and a head may share a 95 GB GPU with a trainer if the sum of the peaks fits."' | fold -s -w 118 | sed '2,$s/^/  /'
echo "The run: [BN] (the name in the runner logs) = blue with the sphere ($BS, cf-513ar) with"
echo "  --representation-pair false (after --tau 2.5, the place of the flag in the FLAGS of orange with the sphere), the new run name, and"
echo "  no --data-root (the Hub stream, as [F]: the same draws as the local copy). The source of the FLAGS: the run.env of blue with the"
echo "  sphere in box_archive/cf-513ar_2026-12-21 (the elisa run folder of blue with the sphere has the same text). run_folder/run.env:"
echo "  $FL" | fold -s -w 116 | sed '2,$s/^/  /'
echo "  The other lines of run.env: those of blue with the sphere (the allocator expandable_segments:True, the HEAD_FLAGS, NUMPY_MADVISE_HUGEPAGE=0),"
echo "  with GPU 3, STOPS 10 20 40 80 and TRAIN_LOOKAHEAD=4 (4 more Hub reads in flight, as [F]: the batches stay the same)."
echo "The FLAGS check (flags_check.py of make_run_bn_av.sh; \"ref run\" in its text is blue with the sphere):"
sed -n '/^== the FLAGS check/,/^== make_run_bn_av: end/p' "$L/make_run_bn_av.log" | sed '1d;$d' | sed 's/^/    /'
echo "The check of the order (args_check_bn_av.py: vars(parse_args(...)) of f2c21236 for both FLAGS, on the CPU of elisa, before the start):"
grep -E '^(  |args_check_bn_av)' "$L/args_check_bn_av.txt" | sed 's/^  /    /; s/^\([^ ]\)/  \1/' | cut -c1-260
echo "  data_root differs because the order puts the run on the Hub stream (the same rows as the local copy of blue)."
echo "The code: $FULL (the code of blue with the sphere; runner/box_av/code_f2c21236 and \$CF/code_f2c21236 on elisa,"
echo "  /workspace/cf513/code_f2c21236 on the box: md5 of the tree 867b110165b564c0f8679e4cef118c78 on both sides). The trainer, the heads and"
echo "  the scores (the Timestral decode, score.env of blue with the sphere) of this run use it."
TL=$L/first_steps_$RUN/train.log   # the copy of train.log at the first steps (start_av.sh): the counts at the start
echo "The data: the Hub stream of GiftEvalPretrain at the revision 6830b624de7ed2b3d3e5b85bb6959d81dcc5d874 (the token of the box)."
grep -E '^information: the first batch' "$L/start_checks_$RUN.txt" | sed 's/^/  /'
if [ -s "$TL" ]; then
  echo "  The Hub reads of the trainer to step $(grep -E '^\[ *[0-9]+\]' "$TL" | tail -n 1 | sed -E 's/^\[ *([0-9]+)\].*/\1/'): $(grep -c -E 'range read .* failed' "$TL" || true) failed range reads" \
       "(data.py reads the same bytes again, up to 20 tries), $(grep -c 'a chunk failed, retry' "$TL" || true) replaced chunks (after 20 failed reads of one range," \
       "the pool draws a new chunk: the line 'a chunk failed, retry'), $(grep -c 'a source file failed, retry' "$TL" || true) small files read again (the same file)."
fi
echo "The box: cf-513av (vast 67307019, 4x RTX PRO 6000 Blackwell Workstation Edition, 97,887 MiB each), GPU 3 (CUDA_VISIBLE_DEVICES=3 and"
echo "  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True in the environment of the trainer, nvidia-smi of GPU 3 lists its PID). GPU 0: [F],"
echo "  GPU 1: [F+Lrep]. The heads and the scores of [BN]: GPU 2 (jobs_av.sh, the [F] stops first)."
echo "The start: $(grep -m 1 -E 'supervise: start 1 of' "$CF/$RUN/logs_box/supervise.log" 2> /dev/null | cut -c1-80 || echo 'see logs_box/supervise.log')."
echo "The first lines of train.log:"
sed 's/^/  /' "$L/start_checks_$RUN.txt" | grep -v '^  information' | cut -c1-240
echo "The first steps (train_sampler.sh, first_steps.py; the data wait: 100 % minus the mean GPU use from step ~100 to step 600):"
grep -E '^(rate|GPU use|CPU use|peak|data wait)' "$L/first_steps_$RUN/first_steps.txt" | sed 's/^/  /'
echo "  The data wait: 3 Hub streams (the 3 trainers of the box) and the copy of GiftEvalPretrain shared the network of the box."
echo "The 1k check (first_save_check.py: each AdamW state finite, forecast_query moves from 0):"
sed 's/^/  /' "$L/first_save_check_$RUN.txt"
echo "The saves: each 5k. stop_at.sh ends the trainer after the 80k save. The elisa puller copies each save to S3, with the"
echo "  optimizer files of the stops 10, 20, 40, 60 and 80 and of the newest save."
