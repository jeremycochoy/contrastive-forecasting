**40k stop** of `timestral_w32768_d512h8_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k` ([F+Lrep] = [E+Lrep] at width 512 with muP based on [E]: `--mup true --mup-base-width 256 --mup-base-layers 6 --mup-init-input 1 --mup-init-output 1` (the attention scale sqrt(32) / 64, the rate 5e-4 and the weight decay 0.2 for most hidden weights): window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 512 (8 heads of 64), forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, the latent sphere, L_rep weight 1 with the positive pair removed; the flags of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with `--width 512` and the 5 muP flags; the trainer, the head and the scores on cf-513av). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode with score.py of 1bf9dba2 (the code of its trainer at this stop); [E+Lrep], the Timestral decode with score.py of f2c21236; the Timestral runs, their own scores (score_runs_box of Timestral #25, the 3 contexts at each stop). n/a: no score at this step.

| Context | This run at 40k | [E+Lrep] (width 256) at 40k | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 40k | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 40k |
|---|---|---|---|---|
| 32,768 | 0.7810 / 0.5373 | 0.7877 / 0.5478 | 0.8033 / 0.5464 | 0.7722 / 0.5260 |
| 8,192 | 0.7867 / 0.5414 | 0.7944 / 0.5522 | 0.8102 / 0.5509 | 0.7830 / 0.5330 |
| 1,024 | 0.8556 / 0.5873 | 0.8685 / 0.5960 | 0.8813 / 0.5947 | 0.8534 / 0.5781 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [E+Lrep] (width 256) at 40k | GM-MASE | 0.7810 | 0.7877 | -0.0067 | within noise |
| 32,768 | [E+Lrep] (width 256) at 40k | GM-CRPS | 0.5373 | 0.5478 | -0.0105 | within noise |
| 32,768 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 40k | GM-MASE | 0.7810 | 0.8033 | -0.0223 | better |
| 32,768 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 40k | GM-CRPS | 0.5373 | 0.5464 | -0.0091 | within noise |
| 32,768 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 40k | GM-MASE | 0.7810 | 0.7722 | +0.0088 | within noise |
| 32,768 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 40k | GM-CRPS | 0.5373 | 0.5260 | +0.0113 | worse |
| 8,192 | [E+Lrep] (width 256) at 40k | GM-MASE | 0.7867 | 0.7944 | -0.0077 | within noise |
| 8,192 | [E+Lrep] (width 256) at 40k | GM-CRPS | 0.5414 | 0.5522 | -0.0108 | better |
| 8,192 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 40k | GM-MASE | 0.7867 | 0.8102 | -0.0235 | better |
| 8,192 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 40k | GM-CRPS | 0.5414 | 0.5509 | -0.0095 | within noise |
| 8,192 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 40k | GM-MASE | 0.7867 | 0.7830 | +0.0037 | within noise |
| 8,192 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 40k | GM-CRPS | 0.5414 | 0.5330 | +0.0084 | within noise |
| 1,024 | [E+Lrep] (width 256) at 40k | GM-MASE | 0.8556 | 0.8685 | -0.0129 | within noise |
| 1,024 | [E+Lrep] (width 256) at 40k | GM-CRPS | 0.5873 | 0.5960 | -0.0087 | within noise |
| 1,024 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 40k | GM-MASE | 0.8556 | 0.8813 | -0.0257 | better |
| 1,024 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 40k | GM-CRPS | 0.5873 | 0.5947 | -0.0074 | within noise |
| 1,024 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 40k | GM-MASE | 0.8556 | 0.8534 | +0.0022 | within noise |
| 1,024 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 40k | GM-CRPS | 0.5873 | 0.5781 | +0.0092 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 40k, 32,768 | 0.7888 / 0.5787 | 0.7630 / 0.4929 | 0.7790 / 0.4822 |
| This run at 40k, 8,192 | 0.7865 / 0.5776 | 0.7755 / 0.5000 | 0.7985 / 0.4950 |
| This run at 40k, 1,024 | 0.8100 / 0.5974 | 0.9095 / 0.5860 | 0.9290 / 0.5629 |
| [E+Lrep] (width 256) at 40k, 32,768 | 0.7961 / 0.5899 | 0.7704 / 0.5036 | 0.7832 / 0.4907 |
| [E+Lrep] (width 256) at 40k, 8,192 | 0.7946 / 0.5888 | 0.7851 / 0.5127 | 0.8034 / 0.5027 |
| [E+Lrep] (width 256) at 40k, 1,024 | 0.8208 / 0.6041 | 0.9281 / 0.5989 | 0.9421 / 0.5723 |
| Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 40k, 32,768 | 0.8229 / 0.5978 | 0.7720 / 0.4927 | 0.7849 / 0.4788 |
| Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 40k, 8,192 | 0.8211 / 0.5963 | 0.7847 / 0.5003 | 0.8080 / 0.4929 |
| Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 40k, 1,024 | 0.8449 / 0.6164 | 0.9180 / 0.5772 | 0.9450 / 0.5578 |
| Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 40k, 32,768 | 0.7782 / 0.5665 | 0.7616 / 0.4872 | 0.7671 / 0.4677 |
| Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 40k, 8,192 | 0.7794 / 0.5678 | 0.7780 / 0.4971 | 0.7972 / 0.4843 |
| Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 40k, 1,024 | 0.8033 / 0.5891 | 0.9128 / 0.5725 | 0.9351 / 0.5555 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 0.8319 / 0.5676, 20k 0.7960 / 0.5414, 80k 0.7661 / 0.5280.
