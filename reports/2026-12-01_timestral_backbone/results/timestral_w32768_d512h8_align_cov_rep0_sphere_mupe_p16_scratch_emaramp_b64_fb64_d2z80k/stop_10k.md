**10k stop** of `timestral_w32768_d512h8_align_cov_rep0_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k` ([F] = [E] at width 512 with muP based on [E]: `--mup true --mup-base-width 256 --mup-base-layers 6 --mup-init-input 1 --mup-init-output 1` (the attention scale sqrt(32) / 64, the rate 5e-4 and the weight decay 0.2 for most hidden weights): window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 512 (8 heads of 64), forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, the latent sphere, L_rep weight 0; the flags of [E] `timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with `--width 512` and the 5 muP flags; the trainer, the head and the scores on cf-513av). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode with score.py of 1bf9dba2 (the code of its trainer at this stop); [E], the Timestral decode with score.py of f2c21236; the Timestral runs, their own scores (score_runs_box of Timestral #25, the 3 contexts at each stop). n/a: no score at this step.

| Context | This run at 10k | [E] (width 256) at 10k | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 10k | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 10k |
|---|---|---|---|---|
| 32,768 | 0.8482 / 0.5755 | 0.8365 / 0.5872 | 0.8394 / 0.5758 | 0.8301 / 0.5692 |
| 8,192 | 0.8510 / 0.5754 | 0.8373 / 0.5871 | 0.8408 / 0.5761 | 0.8387 / 0.5746 |
| 1,024 | 0.9161 / 0.6175 | 0.9026 / 0.6297 | 0.9254 / 0.6241 | 0.9205 / 0.6219 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [E] (width 256) at 10k | GM-MASE | 0.8482 | 0.8365 | +0.0117 | within noise |
| 32,768 | [E] (width 256) at 10k | GM-CRPS | 0.5755 | 0.5872 | -0.0117 | better |
| 32,768 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 10k | GM-MASE | 0.8482 | 0.8394 | +0.0088 | within noise |
| 32,768 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 10k | GM-CRPS | 0.5755 | 0.5758 | -0.0003 | within noise |
| 32,768 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 10k | GM-MASE | 0.8482 | 0.8301 | +0.0181 | within noise |
| 32,768 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 10k | GM-CRPS | 0.5755 | 0.5692 | +0.0063 | within noise |
| 8,192 | [E] (width 256) at 10k | GM-MASE | 0.8510 | 0.8373 | +0.0137 | within noise |
| 8,192 | [E] (width 256) at 10k | GM-CRPS | 0.5754 | 0.5871 | -0.0117 | better |
| 8,192 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 10k | GM-MASE | 0.8510 | 0.8408 | +0.0102 | within noise |
| 8,192 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 10k | GM-CRPS | 0.5754 | 0.5761 | -0.0007 | within noise |
| 8,192 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 10k | GM-MASE | 0.8510 | 0.8387 | +0.0123 | within noise |
| 8,192 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 10k | GM-CRPS | 0.5754 | 0.5746 | +0.0008 | within noise |
| 1,024 | [E] (width 256) at 10k | GM-MASE | 0.9161 | 0.9026 | +0.0135 | within noise |
| 1,024 | [E] (width 256) at 10k | GM-CRPS | 0.6175 | 0.6297 | -0.0122 | better |
| 1,024 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 10k | GM-MASE | 0.9161 | 0.9254 | -0.0093 | within noise |
| 1,024 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 10k | GM-CRPS | 0.6175 | 0.6241 | -0.0066 | within noise |
| 1,024 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 10k | GM-MASE | 0.9161 | 0.9205 | -0.0044 | within noise |
| 1,024 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 10k | GM-CRPS | 0.6175 | 0.6219 | -0.0044 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 10k, 32,768 | 0.8692 / 0.6299 | 0.8134 / 0.5185 | 0.8296 / 0.5042 |
| This run at 10k, 8,192 | 0.8657 / 0.6268 | 0.8216 / 0.5202 | 0.8427 / 0.5089 |
| This run at 10k, 1,024 | 0.8943 / 0.6440 | 0.9348 / 0.5923 | 0.9562 / 0.5768 |
| [E] (width 256) at 10k, 32,768 | 0.8588 / 0.6568 | 0.8007 / 0.5120 | 0.8157 / 0.5024 |
| [E] (width 256) at 10k, 8,192 | 0.8548 / 0.6546 | 0.8060 / 0.5131 | 0.8238 / 0.5052 |
| [E] (width 256) at 10k, 1,024 | 0.8750 / 0.6683 | 0.9309 / 0.5903 | 0.9496 / 0.5745 |
| Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 10k, 32,768 | 0.8678 / 0.6346 | 0.7944 / 0.5134 | 0.8128 / 0.5006 |
| Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 10k, 8,192 | 0.8635 / 0.6317 | 0.7994 / 0.5152 | 0.8247 / 0.5060 |
| Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 10k, 1,024 | 0.8872 / 0.6464 | 0.9584 / 0.6000 | 0.9975 / 0.5919 |
| Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 10k, 32,768 | 0.8710 / 0.6364 | 0.7728 / 0.5007 | 0.7860 / 0.4831 |
| Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 10k, 8,192 | 0.8703 / 0.6366 | 0.7866 / 0.5077 | 0.8118 / 0.4972 |
| Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 10k, 1,024 | 0.9048 / 0.6606 | 0.9310 / 0.5828 | 0.9524 / 0.5666 |
