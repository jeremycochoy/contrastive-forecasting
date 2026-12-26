**20k stop** of `timestral_w32768_d512h8_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k` ([F+Lrep] = [E+Lrep] at width 512 with muP based on [E]: `--mup true --mup-base-width 256 --mup-base-layers 6 --mup-init-input 1 --mup-init-output 1` (the attention scale sqrt(32) / 64, the rate 5e-4 and the weight decay 0.2 for most hidden weights): window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 512 (8 heads of 64), forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, the latent sphere, L_rep weight 1 with the positive pair removed; the flags of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with `--width 512` and the 5 muP flags; the trainer, the head and the scores on cf-513av). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode with score.py of 1bf9dba2 (the code of its trainer at this stop); [E+Lrep], the Timestral decode with score.py of f2c21236; the Timestral runs, their own scores (score_runs_box of Timestral #25, the 3 contexts at each stop). n/a: no score at this step.

| Context | This run at 20k | [E+Lrep] (width 256) at 20k | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 20k | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 20k |
|---|---|---|---|---|
| 32,768 | 0.7960 / 0.5414 | 0.7982 / 0.5511 | 0.7986 / 0.5488 | 0.7837 / 0.5360 |
| 8,192 | 0.8028 / 0.5450 | 0.8055 / 0.5571 | 0.8053 / 0.5522 | 0.7917 / 0.5418 |
| 1,024 | 0.8673 / 0.5858 | 0.8768 / 0.5962 | 0.8908 / 0.6032 | 0.8689 / 0.5875 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [E+Lrep] (width 256) at 20k | GM-MASE | 0.7960 | 0.7982 | -0.0022 | within noise |
| 32,768 | [E+Lrep] (width 256) at 20k | GM-CRPS | 0.5414 | 0.5511 | -0.0097 | within noise |
| 32,768 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 20k | GM-MASE | 0.7960 | 0.7986 | -0.0026 | within noise |
| 32,768 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 20k | GM-CRPS | 0.5414 | 0.5488 | -0.0074 | within noise |
| 32,768 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 20k | GM-MASE | 0.7960 | 0.7837 | +0.0123 | within noise |
| 32,768 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 20k | GM-CRPS | 0.5414 | 0.5360 | +0.0054 | within noise |
| 8,192 | [E+Lrep] (width 256) at 20k | GM-MASE | 0.8028 | 0.8055 | -0.0027 | within noise |
| 8,192 | [E+Lrep] (width 256) at 20k | GM-CRPS | 0.5450 | 0.5571 | -0.0121 | better |
| 8,192 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 20k | GM-MASE | 0.8028 | 0.8053 | -0.0025 | within noise |
| 8,192 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 20k | GM-CRPS | 0.5450 | 0.5522 | -0.0072 | within noise |
| 8,192 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 20k | GM-MASE | 0.8028 | 0.7917 | +0.0111 | within noise |
| 8,192 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 20k | GM-CRPS | 0.5450 | 0.5418 | +0.0032 | within noise |
| 1,024 | [E+Lrep] (width 256) at 20k | GM-MASE | 0.8673 | 0.8768 | -0.0095 | within noise |
| 1,024 | [E+Lrep] (width 256) at 20k | GM-CRPS | 0.5858 | 0.5962 | -0.0104 | within noise |
| 1,024 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 20k | GM-MASE | 0.8673 | 0.8908 | -0.0235 | better |
| 1,024 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 20k | GM-CRPS | 0.5858 | 0.6032 | -0.0174 | better |
| 1,024 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 20k | GM-MASE | 0.8673 | 0.8689 | -0.0016 | within noise |
| 1,024 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 20k | GM-CRPS | 0.5858 | 0.5875 | -0.0017 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 20k, 32,768 | 0.8106 / 0.5878 | 0.7710 / 0.4940 | 0.7838 / 0.4781 |
| This run at 20k, 8,192 | 0.8087 / 0.5863 | 0.7838 / 0.4998 | 0.8064 / 0.4910 |
| This run at 20k, 1,024 | 0.8303 / 0.6008 | 0.9099 / 0.5770 | 0.9268 / 0.5565 |
| [E+Lrep] (width 256) at 20k, 32,768 | 0.8103 / 0.5937 | 0.7761 / 0.5063 | 0.7893 / 0.4937 |
| [E+Lrep] (width 256) at 20k, 8,192 | 0.8098 / 0.5942 | 0.7891 / 0.5161 | 0.8110 / 0.5081 |
| [E+Lrep] (width 256) at 20k, 1,024 | 0.8348 / 0.6105 | 0.9278 / 0.5862 | 0.9420 / 0.5696 |
| Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 20k, 32,768 | 0.8166 / 0.5987 | 0.7647 / 0.4947 | 0.7868 / 0.4849 |
| Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 20k, 8,192 | 0.8156 / 0.5981 | 0.7773 / 0.4998 | 0.8071 / 0.4952 |
| Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 20k, 1,024 | 0.8486 / 0.6240 | 0.9376 / 0.5853 | 0.9609 / 0.5687 |
| Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 20k, 32,768 | 0.7967 / 0.5803 | 0.7609 / 0.4912 | 0.7733 / 0.4753 |
| Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 20k, 8,192 | 0.7962 / 0.5810 | 0.7737 / 0.4994 | 0.7979 / 0.4896 |
| Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 20k, 1,024 | 0.8254 / 0.6028 | 0.9185 / 0.5777 | 0.9404 / 0.5585 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 0.8319 / 0.5676, 80k 0.7661 / 0.5280.
