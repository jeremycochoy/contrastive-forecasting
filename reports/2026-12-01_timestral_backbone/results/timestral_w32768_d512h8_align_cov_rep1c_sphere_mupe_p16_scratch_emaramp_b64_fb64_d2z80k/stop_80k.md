**80k stop** of `timestral_w32768_d512h8_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k` ([F+Lrep] = [E+Lrep] at width 512 with muP based on [E]: `--mup true --mup-base-width 256 --mup-base-layers 6 --mup-init-input 1 --mup-init-output 1` (the attention scale sqrt(32) / 64, the rate 5e-4 and the weight decay 0.2 for most hidden weights): window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 512 (8 heads of 64), forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, the latent sphere, L_rep weight 1 with the positive pair removed; the flags of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with `--width 512` and the 5 muP flags; the trainer, the head and the scores on cf-513av). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode with score.py of 1bf9dba2 (the code of its trainer at this stop); [E+Lrep], the Timestral decode with score.py of f2c21236; the Timestral runs, their own scores (score_runs_box of Timestral #25, the 3 contexts at each stop). n/a: no score at this step.

| Context | This run at 80k | [E+Lrep] (width 256) at 80k | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 80k | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 80k |
|---|---|---|---|---|
| 32,768 | 0.7661 / 0.5280 | 0.7717 / 0.5336 | 0.7526 / 0.5148 | 0.7469 / 0.5111 |
| 8,192 | 0.7728 / 0.5336 | 0.7807 / 0.5396 | 0.7609 / 0.5202 | 0.7555 / 0.5175 |
| 1,024 | 0.8360 / 0.5747 | 0.8574 / 0.5850 | 0.8347 / 0.5634 | 0.8263 / 0.5615 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [E+Lrep] (width 256) at 80k | GM-MASE | 0.7661 | 0.7717 | -0.0056 | within noise |
| 32,768 | [E+Lrep] (width 256) at 80k | GM-CRPS | 0.5280 | 0.5336 | -0.0056 | within noise |
| 32,768 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 80k | GM-MASE | 0.7661 | 0.7526 | +0.0135 | within noise |
| 32,768 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 80k | GM-CRPS | 0.5280 | 0.5148 | +0.0132 | worse |
| 32,768 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 80k | GM-MASE | 0.7661 | 0.7469 | +0.0192 | worse |
| 32,768 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 80k | GM-CRPS | 0.5280 | 0.5111 | +0.0169 | worse |
| 8,192 | [E+Lrep] (width 256) at 80k | GM-MASE | 0.7728 | 0.7807 | -0.0079 | within noise |
| 8,192 | [E+Lrep] (width 256) at 80k | GM-CRPS | 0.5336 | 0.5396 | -0.0060 | within noise |
| 8,192 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 80k | GM-MASE | 0.7728 | 0.7609 | +0.0119 | within noise |
| 8,192 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 80k | GM-CRPS | 0.5336 | 0.5202 | +0.0134 | worse |
| 8,192 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 80k | GM-MASE | 0.7728 | 0.7555 | +0.0173 | within noise |
| 8,192 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 80k | GM-CRPS | 0.5336 | 0.5175 | +0.0161 | worse |
| 1,024 | [E+Lrep] (width 256) at 80k | GM-MASE | 0.8360 | 0.8574 | -0.0214 | better |
| 1,024 | [E+Lrep] (width 256) at 80k | GM-CRPS | 0.5747 | 0.5850 | -0.0103 | within noise |
| 1,024 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 80k | GM-MASE | 0.8360 | 0.8347 | +0.0013 | within noise |
| 1,024 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 80k | GM-CRPS | 0.5747 | 0.5634 | +0.0113 | worse |
| 1,024 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 80k | GM-MASE | 0.8360 | 0.8263 | +0.0097 | within noise |
| 1,024 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 80k | GM-CRPS | 0.5747 | 0.5615 | +0.0132 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 80k, 32,768 | 0.7639 / 0.5659 | 0.7605 / 0.4876 | 0.7776 / 0.4771 |
| This run at 80k, 8,192 | 0.7621 / 0.5650 | 0.7762 / 0.4990 | 0.7982 / 0.4913 |
| This run at 80k, 1,024 | 0.7847 / 0.5826 | 0.8973 / 0.5756 | 0.9196 / 0.5537 |
| [E+Lrep] (width 256) at 80k, 32,768 | 0.7785 / 0.5721 | 0.7574 / 0.4941 | 0.7686 / 0.4803 |
| [E+Lrep] (width 256) at 80k, 8,192 | 0.7792 / 0.5731 | 0.7732 / 0.5029 | 0.7920 / 0.4946 |
| [E+Lrep] (width 256) at 80k, 1,024 | 0.8068 / 0.5912 | 0.9173 / 0.5876 | 0.9400 / 0.5664 |
| Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 80k, 32,768 | 0.7497 / 0.5499 | 0.7456 / 0.4755 | 0.7673 / 0.4692 |
| Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 80k, 8,192 | 0.7504 / 0.5506 | 0.7600 / 0.4824 | 0.7902 / 0.4834 |
| Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 80k, 1,024 | 0.7810 / 0.5701 | 0.8992 / 0.5649 | 0.9226 / 0.5447 |
| Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 80k, 32,768 | 0.7422 / 0.5480 | 0.7425 / 0.4691 | 0.7641 / 0.4638 |
| Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 80k, 8,192 | 0.7431 / 0.5494 | 0.7598 / 0.4803 | 0.7846 / 0.4767 |
| Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 80k, 1,024 | 0.7697 / 0.5685 | 0.8973 / 0.5646 | 0.9163 / 0.5404 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 0.8319 / 0.5676.
