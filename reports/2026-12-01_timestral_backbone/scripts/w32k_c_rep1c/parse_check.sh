#!/bin/bash
# cf#513, 2026-12-20: check 3 of run_w32k_c_rep1c_elisa_brief.md. parse_args of code_e2c14843 (the system python3 of elisa, on
# the CPU) on the FLAGS of run C and of the new run: the layers, the width, the heads, the head size, the patch, the forecast
# block, the window, the batch and the L_rep flags.
#   bash parse_check.sh > logs/parse_check.txt 2>&1
set -euo pipefail
CF=/home/jupyter/cf_runs/cf-513
RUN=timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k
OLD=timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k
for env in "$CF/box_train/$OLD/run.env" "$CF/elisa_train/$RUN/run.env"; do
  fl=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$env")
  (cd "$CF/code_e2c14843" && CUDA_VISIBLE_DEVICES= python3 -c "
import sys
import train
a = train.parse_args(sys.argv[1:])
print(f'{a.run_name}: encoder {a.encoder_layers} + forecaster {a.forecaster_layers} layers, width {a.width}, heads {a.heads} '
      f'(head size {a.width // a.heads}), patch {a.patch}, forecast block {a.forecast_block} patches = '
      f'{a.forecast_block * a.patch} values, window {a.window}, batch {a.batch_size}, rep_weight {a.rep_weight}, '
      f'rep_positive {a.rep_positive}, data_root {a.data_root}')
ok = (a.encoder_layers, a.forecaster_layers, a.width, a.heads, a.width // a.heads, a.patch, a.forecast_block) == (6, 6, 256, 8, 32, 16, 64)
print('  PASS: 6 + 6 layers, width 256, 8 heads of 32, patch 16, forecast block 64' if ok else '  FAIL')
sys.exit(0 if ok else 1)" $fl)
done
