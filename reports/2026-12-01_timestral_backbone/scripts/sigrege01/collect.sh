#!/bin/bash
# Copy the raw artefacts of one contrastive loss run of cf#513 at window 4,096 from elisa into the results folder of
# the report (results/<run>/), for a commit at a stop:
#   1. collect_results.sh of scripts/box (run.env, score.env, the box logs, the S3 record, the eval folders of each
#      score, the losses CSV of the trainer and of each head with gzip -n);
#   2. scores.csv of the run (score_table.py of scripts/box: each stop and context, with the per-term scores);
#   3. loss_parts*.txt: the weighted loss parts of the run and of a compared run over the same step ranges (for
#      timestral_w4096_tau03_cw1 also against timestral_w4096_tau03_sigrege01: a check of the same path)
#      (loss_parts.py; the reference timestral_w4096_tau03 from its committed losses CSVs in results/run6/);
#   4. stop_<k>k.md for each stop with a score: the tables of the PR comment of the stop (stop_table.py), and for
#      timestral_w4096_tau03_cw1 same_steps_vs_timestral_w4096_tau03_sigrege01.txt (same_steps.py);
#   5. score_code_check.txt and .diff: the score code of the run against the score codes of its compared runs (CODES;
#      default 76227923, 0ea3a758 and fc028619, score_code_check.sh);
#   6. the elisa logs of the run (the snapshot, the run folder, the setup, the start, the puller, the box checks) and
#      the runner scripts (waiters, box queries).
# No .pth file and no token.
#   bash collect.sh [timestral_w4096_tau03_sigrege01 | timestral_w4096_tau03_cw1 | timestral_w4096_tau25_cw1 |
#                    timestral_w4096_tau03_cw1_dk07 | timestral_w4096_tau25_cw20 | timestral_w4096_tau25_cw20_ema_const |
#                    timestral_w4096_tau25_cw20_ema0]
set -euo pipefail
CF="${CF:-/home/jupyter/cf_runs/cf-513}"
RUN="${1:-timestral_w4096_tau03_sigrege01}"
S1=timestral_w4096_tau03_sigrege01
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP="$(cd "$HERE/../.." && pwd)"
DEST="$EXP/results/$RUN"
REF_CSV=("$EXP/results/run6/timestral_w4096_tau03_losses.csv.gz" "$EXP/results/run6/timestral_w4096_tau03_r2_losses.csv.gz")
csvs() { ls "$CF/$1"/checkpoints/"$1"_losses.csv "$CF/$1"/checkpoints/"$1"_r[0-9]*_losses.csv 2> /dev/null || true; }
weights_of() {  # the weights of the contrastive loss, of SIGReg on e and of SIGReg on h of a run
  case "$1" in timestral_w4096_tau03) echo 4,1,1 ;; *_sigrege01) echo 4,0.1,1 ;; *_cw1 | *_cw1_dk07) echo 1,0.025,0.25 ;; *_cw20 | *_cw20_ema_const | *_cw20_ema0 | *_cw20_matched | *_cw20_matched_norep | *_cw20_matched_norep_dk025 | *_cw20_norep_dk025) echo 20,0.025,0.25 ;; *_sigregh0025_synth) echo 20,0.025,0.025 ;;
    *_cw100) echo 100,0.025,0.25 ;; esac
}
# SAME: a run on the same path (same seed, data and loss up to a scale): a check, not a second sample.
# ALSO: another run to compare, with the noise verdicts.
case "$RUN" in
  timestral_w4096_tau03_sigrege01) SAME=(); ALSO=(); LOGS=("$CF"/logs/*cf-513e*.log "$CF/logs/snapshot_fc028619.log") ;;
  timestral_w4096_tau03_cw1) SAME=("$S1"); ALSO=(); LOGS=("$CF/logs/snapshot_092c5df1.log") ;;
  timestral_w4096_tau25_cw1) SAME=(); ALSO=(timestral_w4096_tau03_cw1); LOGS=("$CF/logs/snapshot_731e47d3.log") ;;
  timestral_w4096_tau03_cw1_dk07) SAME=(); ALSO=(timestral_w4096_tau03_cw1); LOGS=("$CF/logs/snapshot_731e47d3.log") ;;
  timestral_w4096_tau25_cw20) SAME=(); ALSO=(timestral_w4096_tau25_cw1)
    # the move to cf-513f (2026-12-06): the logs of the new box and of the failed restart of cf-513e
    LOGS=("$CF/logs/snapshot_151f228f.log" "$CF"/logs/*cf-513f*.log "$CF/logs/restart_cf-513e.log" "$CF/logs/check_before_destroy_cf-513e.log"
          "$CF/logs/destroy_cf-513e.log") ;;
  timestral_w4096_tau25_cw20_ema_const) SAME=(); ALSO=(timestral_w4096_tau25_cw20); LOGS=("$CF/logs/snapshot_f12494bc.log") ;;
  timestral_w4096_tau25_cw20_ema0) SAME=(); ALSO=(timestral_w4096_tau25_cw20 timestral_w4096_tau25_cw20_ema_const)
    # the start with the old token, and the switch to the new token (2026-12-07 14:00 UTC)
    LOGS=("$CF/logs/snapshot_f12494bc.log" "$CF"/logs/*_"$RUN"_*token.log "$CF/logs/token_new_cf-513f.log") ;;
  timestral_w4096_tau25_cw100) SAME=(); ALSO=(timestral_w4096_tau25_cw20)  # the boxes cf-513g, cf-513h (gate failed) and cf-513i
    LOGS=("$CF"/logs/*cf-513[ghi]*.log "$CF"/logs/search_cw100_*.log "$CF/logs/snapshot_f12494bc.log") ;;
  timestral_w4096_tau25_cw20_matched) SAME=(); ALSO=(timestral_w4096_tau25_cw20)  # --forecast-negatives matched, cf-513i
    LOGS=("$CF/logs/snapshot_3ca9ebd8.log" "$CF/logs/seed_code_3ca9ebd8_cf-513i.log") ;;
  timestral_w4096_tau25_cw20_matched_norep) SAME=(); ALSO=(timestral_w4096_tau25_cw20_matched)  # --representation-pair false, cf-513j
    LOGS=("$CF"/logs/*cf-513j*.log "$CF"/logs/search_norep_*.log) ;;
  timestral_w4096_tau25_cw20_matched_norep_dk025) SAME=(); ALSO=(timestral_w4096_tau25_cw20_matched_norep)  # --dropkey 0.25, cf-513k
    # the resume from the 50k save on cf-513n (2026-12-11): its elisa logs, and its box logs in logs_cf-513n/
    LOGS=("$CF"/logs/*cf-513k*.log "$CF"/logs/search_dk025_*.log "$CF"/resume_dk025/logs/*.log "$CF"/resume_dk025_110k/logs/*.log)
    # the resume from the 110k save on cf-513x (2026-12-14): its box logs in logs_cf-513x/. logs_cf-513n/ holds the
    # box logs of cf-513n as committed (the puller of cf-513x writes the same file names to $CF/<run>/logs_box/)
    export LOGS_DIR=logs_cf-513x ;;
  timestral_w4096_tau25_cw20_norep_dk025) SAME=(); ALSO=(timestral_w4096_tau25_cw20_matched_norep_dk025)  # default negatives, cf-513o
    LOGS=("$CF"/norep_dk025/logs/*.log) ;;
  timestral_w8192_tau25_cw20_matched_norep_sigregh0025_synth) SAME=(); ALSO=(); STOP_TABLE=0  # synthetic rows only, cf-513s
    # the head box cf-513t from 2026-12-13 (head_box_record.txt); its box logs go to logs_cf-513t_<k>k/
    # the resume from the 75k save on cf-513v (2026-12-14, resume_record_75k.txt): its elisa logs, and its box logs in
    # logs_cf-513v/ (the box logs of cf-513s stay in logs/)
    LOGS=("$CF"/contrastive_synth/logs/*.log "$CF"/head_box/logs/*.log "$CF"/cs_to170/logs/*.log)
    export LOGS_DIR=logs_cf-513v ;;
  timestral_w8192_align_rep1c_synth) SAME=(); ALSO=(); PARTS=0; STOP_TABLE=0  # synthetic rows only, window 8,192, cf-513q
    # the test start on cf-513p and its destroy by the orchestrator; no stop table of window 4,096 (stop_table.py)
    LOGS=("$CF"/synth_w8192/logs/*.log "$CF"/orchestrator/logs/*_cf-513p_65306648.log) ;;
  timestral_w4096_align_cov_rep1c) SAME=(); ALSO=(timestral_w4096_align); PARTS=0  # L_align, --covariates, cf-513m
    # the start of cf-513l (forecast_query exp_avg_sq inf) is results/timestral_w4096_align_cov_rep1c_fqinf/
    # the resume from the 80k save on cf-513r (2026-12-12): its elisa logs, and its box logs in logs_cf-513r/
    LOGS=("$CF"/logs/*cf-513m*.log "$CF"/logs/search_rep1c_5090_*.log "$CF/logs/snapshot_8b6a790b.log" "$CF"/align_cov_resume/logs/*.log)
    export LOGS_DIR=logs_cf-513r ;;
  timestral_w8192_align_rep1c_cov_d2z80k) SAME=(); ALSO=(); PARTS=0; STOP_TABLE=0  # the second stage, cf-513u
    # the trainer on cf-513u, the heads and the scores on the head box cf-513t (logs_cf-513t_<k>k/); stage2_stop_table.py
    LOGS=("$CF"/stage2_box/logs/*.log "$CF"/logs/snapshot_fa01ce5e.log) ;;
  timestral_w8192_align_cov_rep0_d2z80k) SAME=(); ALSO=(); PARTS=0; STOP_TABLE=0  # the second stage with no L_rep, cf-513y
    # the box record and the box logs of cf-513y are in results/stage2_box_cf-513y/; the heads and the scores of the stops
    # run on cf-513t or cf-513u (logs_<label>_<k>k/)
    LOGS=("$CF"/stage2_rep0/logs/start_*.log "$CF"/stage2_rep0/logs/first_steps_*.log "$CF"/stage2_rep0/logs/waiter_*.log) ;;
  *) echo "unknown run $RUN"; exit 2 ;;
esac
# CODES: the score code of the run, then the score codes of its compared runs (score_code_check.sh; none: its default).
case "$RUN" in
  timestral_w4096_tau25_cw20_matched) CODES=(3ca9ebd8 f12494bc 151f228f) ;;
  timestral_w4096_align_cov_rep1c) CODES=(8b6a790b 76227923 0ea3a758) ;;   # its scores, the scores of timestral_w4096_align
  timestral_w4096_tau25_cw20_matched_norep | timestral_w4096_tau25_cw20_matched_norep_dk025 | timestral_w4096_tau25_cw20_norep_dk025)
    CODES=(3ca9ebd8 3ca9ebd8) ;;
  timestral_w8192_align_rep1c_synth | timestral_w8192_tau25_cw20_matched_norep_sigregh0025_synth) CODES=(5642826f 3ca9ebd8) ;;
  timestral_w8192_align_rep1c_cov_d2z80k | timestral_w8192_align_cov_rep0_d2z80k) CODES=(fa01ce5e 5642826f) ;;   # its score code, and that of its first stage
    # the run and its control: the same score code
  timestral_w4096_tau25_cw20_ema_const | timestral_w4096_tau25_cw20_ema0 | timestral_w4096_tau25_cw100) CODES=(f12494bc 151f228f) ;;
  *) CODES=() ;;
esac
W=$(weights_of "$RUN")
bash "$EXP/scripts/box/collect_results.sh" "$RUN" "$DEST"
python3 "$EXP/scripts/box/score_table.py" "$CF/$RUN" "$EXP/../2026-11-28_reconstruction_head/results/step4_scores.csv" \
  "$DEST/scores.csv" > "$DEST/score_table.txt"
sed -i 's/\r$//' "$DEST/scores.csv"
mapfile -t new_csv < <(csvs "$RUN")
# PARTS=0: a run with no contrastive loss (no l_joint column): no loss_parts.py.
if [ "${#new_csv[@]}" -gt 0 ] && [ "${PARTS:-1}" = 1 ]; then  # a new run has no losses CSV on elisa before the first poll of its puller
  python3 "$HERE/loss_parts.py" "${new_csv[@]}" --new-weights "$W" --ref "${REF_CSV[@]}" --ref-weights 4,1,1 \
    --new-name "$RUN" --ref-name timestral_w4096_tau03 --out "$DEST/loss_parts.txt" > /dev/null
  for other in "${SAME[@]}" "${ALSO[@]}"; do
    mapfile -t other_csv < <(csvs "$other")
    python3 "$HERE/loss_parts.py" "${new_csv[@]}" --new-weights "$W" --ref "${other_csv[@]}" --ref-weights "$(weights_of "$other")" \
      --new-name "$RUN" --ref-name "$other" --out "$DEST/loss_parts_vs_$other.txt" > /dev/null
  done
fi
if [ "$RUN" = timestral_w4096_tau03_cw1 ]; then  # the same path as the stopped run, step by step (same_steps.py)
  python3 "$HERE/same_steps.py" "$CF/$RUN/checkpoints/${RUN}_losses.csv" "$CF/$S1/checkpoints/${S1}_losses.csv" \
    > "$DEST/same_steps_vs_$S1.txt"
fi
for k in 10 25 50 75 100 125 150 166; do
  [ "${STOP_TABLE:-1}" = 1 ] || break
  if ls "$CF/$RUN/eval/${k}k"/b4_*/gift_eval_results/summary.txt > /dev/null 2>&1; then
    python3 "$HERE/stop_table.py" "$k" --run "$RUN" ${SAME[@]+--same-path "${SAME[@]}"} ${ALSO[@]+--also "${ALSO[@]}"} \
      > "$DEST/stop_${k}k.md"
  fi
done
bash "$HERE/score_code_check.sh" "$(git -C "$HERE" rev-parse --show-toplevel)" "$DEST/score_code_check" ${CODES[@]+"${CODES[@]}"} > /dev/null
mkdir -p "$DEST/elisa_logs"
# The logs of the run: <name>_<run>.log and <name>_<run>_<sha8>.log (a longer run name with the same start does not match).
H8='[0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f]'
for f in "$CF"/logs/*_"$RUN".log "$CF"/logs/*_"$RUN"_$H8.log "${LOGS[@]}"; do [ -e "$f" ] && cp -p "$f" "$DEST/elisa_logs/"; done
cp -p "$CF"/runner/wait_sigrege01*.sh "$CF"/runner/query_sigrege01*.sh "$CF"/runner/wait_run.sh "$CF"/runner/query_run.sh \
  "$CF"/runner/wait_resume.sh "$CF"/runner/query_resume.sh "$CF"/runner/wait_box.sh "$CF"/runner/wait_pause.sh \
  "$CF"/runner/query_pause.sh "$CF"/runner/first_steps_box.sh "$CF"/runner/setup_new_box.sh \
  "$CF"/runner/start_pause_run.sh "$CF"/runner/key_heal.sh "$CF"/runner/end_box.sh "$CF"/runner/end_align_cov.sh \
  "$CF"/runner/stop_synth.sh "$CF"/runner/stop_align_cov.sh "$CF"/runner/stop_contrastive_synth.sh "$CF"/runner/stop_box.sh \
  "$CF"/runner/trainer_alone.sh "$CF"/runner/head_box_start.sh "$CF"/runner/pull_head_box.sh "$CF"/runner/wait_head_box.sh \
  "$CF"/runner/start_trainer_only.sh "$CF"/runner/stage2_save.sh "$CF"/runner/stop_stage2.sh "$CF"/runner/rent_disk.sh \
  "$CF"/runner/offers_disk.py "$CF"/runner/head_queue.sh "$HERE/"
if grep -r -l -E 'hf_[A-Za-z0-9]{20,}' "$DEST" "$HERE"; then echo "ABORT: a token in the files above"; exit 2; fi
echo "$(date -u +%FT%TZ) $DEST: $(find "$DEST" -type f | wc -l) files, $(du -sh "$DEST" | cut -f1)"
