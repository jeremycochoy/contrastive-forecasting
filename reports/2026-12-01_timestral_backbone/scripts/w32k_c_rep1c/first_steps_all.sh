#!/bin/bash
# cf#513, 2026-12-20: the first steps of start 2 of the elisa trainer into logs/first_steps.txt: first_steps.py (the rate, the
# GPU use from step ~100 to step 600, the peak GPU memory, the CPU use), the data wait (100 % minus the mean GPU use: with no
# data wait, the GPU use of run C was 98 %), and read_rate.py (the Hub read rate of the trainer, the MB of a step).
#   bash first_steps_all.sh
W=/home/jupyter/cf_runs/cf-513/w32k_c_rep1c
D=/home/jupyter/cf_runs/cf-513/elisa_train/timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k
L=$D/logs
python3 "$W/first_steps.py" "$L/first_rows.tsv" "$L/first_gpu.csv" "$L/first_cpu.tsv" "$L/train.log" > "$W/logs/first_steps.txt" 2>&1
use=$(grep -o -E "^GPU use from step [0-9]+ to step [0-9]+: mean [0-9.]+" "$W/logs/first_steps.txt" | awk '{print $NF}')
[ -n "$use" ] && echo "data wait from the GPU use: about $(python3 -c "print(f'{100 - $use:.0f}')") % of the step time (100 % minus the mean GPU use $use %)" >> "$W/logs/first_steps.txt"
python3 "$W/read_rate.py" "$L/net.tsv" 100 600 >> "$W/logs/first_steps.txt" 2>&1
cat "$W/logs/first_steps.txt"
