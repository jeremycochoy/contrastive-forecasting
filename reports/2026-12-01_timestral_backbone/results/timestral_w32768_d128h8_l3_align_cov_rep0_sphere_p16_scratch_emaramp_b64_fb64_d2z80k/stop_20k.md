**20k stop** of `timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` ([S128] = the recipe of run C at width 128: window 32,768, batch 64, 3 encoder and 3 forecaster layers, patch 16, width 128 (8 heads of 16), forecast blocks of 1 to 64 patches, from scratch, the EMA ramp, no L_rep, the latent sphere (code f2c21236); the trainer on cf-513au, the head and the scores on cf-513ar (the shared head queue)). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: our runs, the Timestral decode (score.py of f2c21236; R32: 8090b8a0, the sphere runs: f2c21236, the same score.py for a backbone with no sphere); the Timestral runs, their own scores (score_runs_box of Timestral #25: the context 8,192 at each step, 32,768 and 1,024 at some steps). n/a: no score at this step.

| Context | This run at 20k | run C (no sphere) at 20k | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k |
|---|---|---|---|---|
| 32,768 | 0.8752 / 0.5851 | 0.8095 / 0.5507 | 0.8261 / 0.5619 | n/a |
| 8,192 | 0.8719 / 0.5827 | 0.8179 / 0.5556 | 0.8304 / 0.5648 | 0.8208 / 0.5613 |
| 1,024 | 0.9346 / 0.6329 | 0.8754 / 0.5962 | 0.9157 / 0.6181 | 0.8981 / 0.6085 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | run C (no sphere) at 20k | GM-MASE | 0.8752 | 0.8095 | +0.0657 | worse |
| 32,768 | run C (no sphere) at 20k | GM-CRPS | 0.5851 | 0.5507 | +0.0344 | worse |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | GM-MASE | 0.8752 | 0.8261 | +0.0491 | worse |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | GM-CRPS | 0.5851 | 0.5619 | +0.0232 | worse |
| 8,192 | run C (no sphere) at 20k | GM-MASE | 0.8719 | 0.8179 | +0.0540 | worse |
| 8,192 | run C (no sphere) at 20k | GM-CRPS | 0.5827 | 0.5556 | +0.0271 | worse |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | GM-MASE | 0.8719 | 0.8304 | +0.0415 | worse |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | GM-CRPS | 0.5827 | 0.5648 | +0.0179 | worse |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k | GM-MASE | 0.8719 | 0.8208 | +0.0511 | worse |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k | GM-CRPS | 0.5827 | 0.5613 | +0.0214 | worse |
| 1,024 | run C (no sphere) at 20k | GM-MASE | 0.9346 | 0.8754 | +0.0592 | worse |
| 1,024 | run C (no sphere) at 20k | GM-CRPS | 0.6329 | 0.5962 | +0.0367 | worse |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | GM-MASE | 0.9346 | 0.9157 | +0.0189 | worse |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | GM-CRPS | 0.6329 | 0.6181 | +0.0148 | worse |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k | GM-MASE | 0.9346 | 0.8981 | +0.0365 | worse |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k | GM-CRPS | 0.6329 | 0.6085 | +0.0244 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 20k, 32,768 | 0.8678 / 0.6259 | 0.8796 / 0.5424 | 0.8905 / 0.5290 |
| This run at 20k, 8,192 | 0.8647 / 0.6239 | 0.8739 / 0.5383 | 0.8889 / 0.5273 |
| This run at 20k, 1,024 | 0.8879 / 0.6437 | 0.9915 / 0.6301 | 1.0075 / 0.6080 |
| run C (no sphere) at 20k, 32,768 | 0.8145 / 0.5937 | 0.7967 / 0.5069 | 0.8093 / 0.4914 |
| run C (no sphere) at 20k, 8,192 | 0.8153 / 0.5945 | 0.8110 / 0.5135 | 0.8318 / 0.5035 |
| run C (no sphere) at 20k, 1,024 | 0.8306 / 0.6068 | 0.9252 / 0.5900 | 0.9505 / 0.5754 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 20k, 32,768 | 0.8292 / 0.6084 | 0.8185 / 0.5144 | 0.8258 / 0.4983 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 20k, 8,192 | 0.8275 / 0.6078 | 0.8260 / 0.5189 | 0.8426 / 0.5071 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 20k, 1,024 | 0.8601 / 0.6308 | 0.9856 / 0.6131 | 1.0023 / 0.5910 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k, 8,192 | 0.8322 / 0.6078 | 0.7976 / 0.5113 | 0.8147 / 0.5003 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k, 1,024 | 0.8604 / 0.6294 | 0.9405 / 0.5932 | 0.9595 / 0.5715 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 0.9332 / 0.6352.
