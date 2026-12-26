**20k stop** of `timestral_w32768_d512h8_align_cov_rep0_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k` ([F] = [E] at width 512 with muP based on [E]: `--mup true --mup-base-width 256 --mup-base-layers 6 --mup-init-input 1 --mup-init-output 1` (the attention scale sqrt(32) / 64, the rate 5e-4 and the weight decay 0.2 for most hidden weights): window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 512 (8 heads of 64), forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, the latent sphere, L_rep weight 0; the flags of [E] `timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with `--width 512` and the 5 muP flags; the trainer, the head and the scores on cf-513av). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode with score.py of 1bf9dba2 (the code of its trainer at this stop); [E], the Timestral decode with score.py of f2c21236; the Timestral runs, their own scores (score_runs_box of Timestral #25, the 3 contexts at each stop). n/a: no score at this step.

| Context | This run at 20k | [E] (width 256) at 20k | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 20k | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 20k |
|---|---|---|---|---|
| 32,768 | 0.7965 / 0.5403 | 0.8017 / 0.5502 | 0.7986 / 0.5488 | 0.7837 / 0.5360 |
| 8,192 | 0.8026 / 0.5442 | 0.8065 / 0.5545 | 0.8053 / 0.5522 | 0.7917 / 0.5418 |
| 1,024 | 0.8698 / 0.5879 | 0.8855 / 0.5976 | 0.8908 / 0.6032 | 0.8689 / 0.5875 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [E] (width 256) at 20k | GM-MASE | 0.7965 | 0.8017 | -0.0052 | within noise |
| 32,768 | [E] (width 256) at 20k | GM-CRPS | 0.5403 | 0.5502 | -0.0099 | within noise |
| 32,768 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 20k | GM-MASE | 0.7965 | 0.7986 | -0.0021 | within noise |
| 32,768 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 20k | GM-CRPS | 0.5403 | 0.5488 | -0.0085 | within noise |
| 32,768 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 20k | GM-MASE | 0.7965 | 0.7837 | +0.0128 | within noise |
| 32,768 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 20k | GM-CRPS | 0.5403 | 0.5360 | +0.0043 | within noise |
| 8,192 | [E] (width 256) at 20k | GM-MASE | 0.8026 | 0.8065 | -0.0039 | within noise |
| 8,192 | [E] (width 256) at 20k | GM-CRPS | 0.5442 | 0.5545 | -0.0103 | within noise |
| 8,192 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 20k | GM-MASE | 0.8026 | 0.8053 | -0.0027 | within noise |
| 8,192 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 20k | GM-CRPS | 0.5442 | 0.5522 | -0.0080 | within noise |
| 8,192 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 20k | GM-MASE | 0.8026 | 0.7917 | +0.0109 | within noise |
| 8,192 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 20k | GM-CRPS | 0.5442 | 0.5418 | +0.0024 | within noise |
| 1,024 | [E] (width 256) at 20k | GM-MASE | 0.8698 | 0.8855 | -0.0157 | within noise |
| 1,024 | [E] (width 256) at 20k | GM-CRPS | 0.5879 | 0.5976 | -0.0097 | within noise |
| 1,024 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 20k | GM-MASE | 0.8698 | 0.8908 | -0.0210 | better |
| 1,024 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 20k | GM-CRPS | 0.5879 | 0.6032 | -0.0153 | better |
| 1,024 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 20k | GM-MASE | 0.8698 | 0.8689 | +0.0009 | within noise |
| 1,024 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 20k | GM-CRPS | 0.5879 | 0.5875 | +0.0004 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 20k, 32,768 | 0.8139 / 0.5879 | 0.7639 / 0.4879 | 0.7849 / 0.4798 |
| This run at 20k, 8,192 | 0.8123 / 0.5878 | 0.7750 / 0.4933 | 0.8053 / 0.4907 |
| This run at 20k, 1,024 | 0.8332 / 0.6012 | 0.9062 / 0.5779 | 0.9343 / 0.5642 |
| [E] (width 256) at 20k, 32,768 | 0.8177 / 0.5967 | 0.7745 / 0.5012 | 0.7880 / 0.4885 |
| [E] (width 256) at 20k, 8,192 | 0.8144 / 0.5957 | 0.7861 / 0.5086 | 0.8065 / 0.5012 |
| [E] (width 256) at 20k, 1,024 | 0.8487 / 0.6140 | 0.9236 / 0.5847 | 0.9487 / 0.5691 |
| Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 20k, 32,768 | 0.8166 / 0.5987 | 0.7647 / 0.4947 | 0.7868 / 0.4849 |
| Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 20k, 8,192 | 0.8156 / 0.5981 | 0.7773 / 0.4998 | 0.8071 / 0.4952 |
| Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 20k, 1,024 | 0.8486 / 0.6240 | 0.9376 / 0.5853 | 0.9609 / 0.5687 |
| Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 20k, 32,768 | 0.7967 / 0.5803 | 0.7609 / 0.4912 | 0.7733 / 0.4753 |
| Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 20k, 8,192 | 0.7962 / 0.5810 | 0.7737 / 0.4994 | 0.7979 / 0.4896 |
| Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 20k, 1,024 | 0.8254 / 0.6028 | 0.9185 / 0.5777 | 0.9404 / 0.5585 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 0.8482 / 0.5755, 80k 0.7653 / 0.5300.
