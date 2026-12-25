**10k stop** of `timestral_w32768_d512h8_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k` ([F+Lrep] = [E+Lrep] at width 512 with muP based on [E]: `--mup true --mup-base-width 256 --mup-base-layers 6 --mup-init-input 1 --mup-init-output 1` (the attention scale sqrt(32) / 64, the rate 5e-4 and the weight decay 0.2 for most hidden weights): window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 512 (8 heads of 64), forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, the latent sphere, L_rep weight 1 with the positive pair removed; the flags of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with `--width 512` and the 5 muP flags; the trainer, the head and the scores on cf-513av). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode with score.py of 1bf9dba2 (the code of its trainer at this stop); [E+Lrep], the Timestral decode with score.py of f2c21236; the Timestral runs, their own scores (score_runs_box of Timestral #25, the 3 contexts at each stop). n/a: no score at this step.

| Context | This run at 10k | [E+Lrep] (width 256) at 10k | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 10k | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 10k |
|---|---|---|---|---|
| 32,768 | 0.8319 / 0.5676 | 0.8531 / 0.5836 | 0.8394 / 0.5758 | 0.8301 / 0.5692 |
| 8,192 | 0.8371 / 0.5700 | 0.8543 / 0.5841 | 0.8408 / 0.5761 | 0.8387 / 0.5746 |
| 1,024 | 0.8994 / 0.6083 | 0.9068 / 0.6173 | 0.9254 / 0.6241 | 0.9205 / 0.6219 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [E+Lrep] (width 256) at 10k | GM-MASE | 0.8319 | 0.8531 | -0.0212 | better |
| 32,768 | [E+Lrep] (width 256) at 10k | GM-CRPS | 0.5676 | 0.5836 | -0.0160 | better |
| 32,768 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 10k | GM-MASE | 0.8319 | 0.8394 | -0.0075 | within noise |
| 32,768 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 10k | GM-CRPS | 0.5676 | 0.5758 | -0.0082 | within noise |
| 32,768 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 10k | GM-MASE | 0.8319 | 0.8301 | +0.0018 | within noise |
| 32,768 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 10k | GM-CRPS | 0.5676 | 0.5692 | -0.0016 | within noise |
| 8,192 | [E+Lrep] (width 256) at 10k | GM-MASE | 0.8371 | 0.8543 | -0.0172 | within noise |
| 8,192 | [E+Lrep] (width 256) at 10k | GM-CRPS | 0.5700 | 0.5841 | -0.0141 | better |
| 8,192 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 10k | GM-MASE | 0.8371 | 0.8408 | -0.0037 | within noise |
| 8,192 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 10k | GM-CRPS | 0.5700 | 0.5761 | -0.0061 | within noise |
| 8,192 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 10k | GM-MASE | 0.8371 | 0.8387 | -0.0016 | within noise |
| 8,192 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 10k | GM-CRPS | 0.5700 | 0.5746 | -0.0046 | within noise |
| 1,024 | [E+Lrep] (width 256) at 10k | GM-MASE | 0.8994 | 0.9068 | -0.0074 | within noise |
| 1,024 | [E+Lrep] (width 256) at 10k | GM-CRPS | 0.6083 | 0.6173 | -0.0090 | within noise |
| 1,024 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 10k | GM-MASE | 0.8994 | 0.9254 | -0.0260 | better |
| 1,024 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 10k | GM-CRPS | 0.6083 | 0.6241 | -0.0158 | better |
| 1,024 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 10k | GM-MASE | 0.8994 | 0.9205 | -0.0211 | better |
| 1,024 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 10k | GM-CRPS | 0.6083 | 0.6219 | -0.0136 | better |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 10k, 32,768 | 0.8543 / 0.6158 | 0.7961 / 0.5156 | 0.8108 / 0.5049 |
| This run at 10k, 8,192 | 0.8509 / 0.6147 | 0.8102 / 0.5208 | 0.8286 / 0.5117 |
| This run at 10k, 1,024 | 0.8723 / 0.6298 | 0.9225 / 0.5838 | 0.9502 / 0.5788 |
| [E+Lrep] (width 256) at 10k, 32,768 | 0.8737 / 0.6392 | 0.8207 / 0.5256 | 0.8331 / 0.5104 |
| [E+Lrep] (width 256) at 10k, 8,192 | 0.8696 / 0.6374 | 0.8279 / 0.5281 | 0.8416 / 0.5140 |
| [E+Lrep] (width 256) at 10k, 1,024 | 0.8818 / 0.6462 | 0.9311 / 0.5898 | 0.9503 / 0.5731 |
| Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 10k, 32,768 | 0.8678 / 0.6346 | 0.7944 / 0.5134 | 0.8128 / 0.5006 |
| Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 10k, 8,192 | 0.8635 / 0.6317 | 0.7994 / 0.5152 | 0.8247 / 0.5060 |
| Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 10k, 1,024 | 0.8872 / 0.6464 | 0.9584 / 0.6000 | 0.9975 / 0.5919 |
| Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 10k, 32,768 | 0.8710 / 0.6364 | 0.7728 / 0.5007 | 0.7860 / 0.4831 |
| Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 10k, 8,192 | 0.8703 / 0.6366 | 0.7866 / 0.5077 | 0.8118 / 0.4972 |
| Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 10k, 1,024 | 0.9048 / 0.6606 | 0.9310 / 0.5828 | 0.9524 / 0.5666 |
