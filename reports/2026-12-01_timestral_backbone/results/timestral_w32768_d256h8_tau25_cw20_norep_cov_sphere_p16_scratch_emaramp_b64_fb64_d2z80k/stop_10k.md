**10k stop** of `timestral_w32768_d256h8_tau25_cw20_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` ([BN] = blue with the sphere and no representation pair: window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 256 (8 heads of 32), forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, the latent sphere; the loss of the blue contrastive run (tau 2.5, contrastive weight 20) with `--representation-pair false`; the flags of blue with the sphere `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with `--representation-pair false` (and the Hub stream); code f2c21236; the trainer, the head and the scores on cf-513av). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode with score.py of f2c21236 (the code of its trainer at this stop); blue with the sphere, the Timestral decode with score.py of f2c21236; the Timestral runs, their own scores (score_runs_box of Timestral #25, the 3 contexts at each stop). n/a: no score at this step.

| Context | This run at 10k | blue with the sphere at 10k | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 10k | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 10k |
|---|---|---|---|---|
| 32,768 | 0.8580 / 0.5922 | 0.8299 / 0.5770 | 0.8394 / 0.5758 | 0.8301 / 0.5692 |
| 8,192 | 0.8596 / 0.5911 | 0.8299 / 0.5765 | 0.8408 / 0.5761 | 0.8387 / 0.5746 |
| 1,024 | 0.9022 / 0.6250 | 0.9117 / 0.6300 | 0.9254 / 0.6241 | 0.9205 / 0.6219 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | blue with the sphere at 10k | GM-MASE | 0.8580 | 0.8299 | +0.0281 | worse |
| 32,768 | blue with the sphere at 10k | GM-CRPS | 0.5922 | 0.5770 | +0.0152 | worse |
| 32,768 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 10k | GM-MASE | 0.8580 | 0.8394 | +0.0186 | worse |
| 32,768 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 10k | GM-CRPS | 0.5922 | 0.5758 | +0.0164 | worse |
| 32,768 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 10k | GM-MASE | 0.8580 | 0.8301 | +0.0279 | worse |
| 32,768 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 10k | GM-CRPS | 0.5922 | 0.5692 | +0.0230 | worse |
| 8,192 | blue with the sphere at 10k | GM-MASE | 0.8596 | 0.8299 | +0.0297 | worse |
| 8,192 | blue with the sphere at 10k | GM-CRPS | 0.5911 | 0.5765 | +0.0146 | worse |
| 8,192 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 10k | GM-MASE | 0.8596 | 0.8408 | +0.0188 | worse |
| 8,192 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 10k | GM-CRPS | 0.5911 | 0.5761 | +0.0150 | worse |
| 8,192 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 10k | GM-MASE | 0.8596 | 0.8387 | +0.0209 | worse |
| 8,192 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 10k | GM-CRPS | 0.5911 | 0.5746 | +0.0165 | worse |
| 1,024 | blue with the sphere at 10k | GM-MASE | 0.9022 | 0.9117 | -0.0095 | within noise |
| 1,024 | blue with the sphere at 10k | GM-CRPS | 0.6250 | 0.6300 | -0.0050 | within noise |
| 1,024 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 10k | GM-MASE | 0.9022 | 0.9254 | -0.0232 | better |
| 1,024 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 10k | GM-CRPS | 0.6250 | 0.6241 | +0.0009 | within noise |
| 1,024 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 10k | GM-MASE | 0.9022 | 0.9205 | -0.0183 | within noise |
| 1,024 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 10k | GM-CRPS | 0.6250 | 0.6219 | +0.0031 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 10k, 32,768 | 0.8617 / 0.6495 | 0.8522 / 0.5351 | 0.8541 / 0.5147 |
| This run at 10k, 8,192 | 0.8578 / 0.6465 | 0.8550 / 0.5327 | 0.8686 / 0.5187 |
| This run at 10k, 1,024 | 0.8717 / 0.6595 | 0.9346 / 0.5888 | 0.9532 / 0.5761 |
| blue with the sphere at 10k, 32,768 | 0.8550 / 0.6410 | 0.7918 / 0.5089 | 0.8044 / 0.4965 |
| blue with the sphere at 10k, 8,192 | 0.8499 / 0.6378 | 0.7954 / 0.5100 | 0.8138 / 0.5002 |
| blue with the sphere at 10k, 1,024 | 0.8797 / 0.6600 | 0.9491 / 0.6017 | 0.9614 / 0.5841 |
| Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 10k, 32,768 | 0.8678 / 0.6346 | 0.7944 / 0.5134 | 0.8128 / 0.5006 |
| Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 10k, 8,192 | 0.8635 / 0.6317 | 0.7994 / 0.5152 | 0.8247 / 0.5060 |
| Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 10k, 1,024 | 0.8872 / 0.6464 | 0.9584 / 0.6000 | 0.9975 / 0.5919 |
| Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 10k, 32,768 | 0.8710 / 0.6364 | 0.7728 / 0.5007 | 0.7860 / 0.4831 |
| Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 10k, 8,192 | 0.8703 / 0.6366 | 0.7866 / 0.5077 | 0.8118 / 0.4972 |
| Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 10k, 1,024 | 0.9048 / 0.6606 | 0.9310 / 0.5828 | 0.9524 / 0.5666 |
