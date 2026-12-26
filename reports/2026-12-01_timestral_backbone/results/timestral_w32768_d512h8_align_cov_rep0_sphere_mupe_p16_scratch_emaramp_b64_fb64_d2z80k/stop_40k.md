**40k stop** of `timestral_w32768_d512h8_align_cov_rep0_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k` ([F] = [E] at width 512 with muP based on [E]: `--mup true --mup-base-width 256 --mup-base-layers 6 --mup-init-input 1 --mup-init-output 1` (the attention scale sqrt(32) / 64, the rate 5e-4 and the weight decay 0.2 for most hidden weights): window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 512 (8 heads of 64), forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, the latent sphere, L_rep weight 0; the flags of [E] `timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with `--width 512` and the 5 muP flags; the trainer, the head and the scores on cf-513av). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode with score.py of 1bf9dba2 (the code of its trainer at this stop); [E], the Timestral decode with score.py of f2c21236; the Timestral runs, their own scores (score_runs_box of Timestral #25, the 3 contexts at each stop). n/a: no score at this step.

| Context | This run at 40k | [E] (width 256) at 40k | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 40k | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 40k |
|---|---|---|---|---|
| 32,768 | 0.7787 / 0.5370 | 0.7916 / 0.5501 | 0.8033 / 0.5464 | 0.7722 / 0.5260 |
| 8,192 | 0.7829 / 0.5408 | 0.7985 / 0.5559 | 0.8102 / 0.5509 | 0.7830 / 0.5330 |
| 1,024 | 0.8551 / 0.5856 | 0.8625 / 0.5894 | 0.8813 / 0.5947 | 0.8534 / 0.5781 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [E] (width 256) at 40k | GM-MASE | 0.7787 | 0.7916 | -0.0129 | within noise |
| 32,768 | [E] (width 256) at 40k | GM-CRPS | 0.5370 | 0.5501 | -0.0131 | better |
| 32,768 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 40k | GM-MASE | 0.7787 | 0.8033 | -0.0246 | better |
| 32,768 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 40k | GM-CRPS | 0.5370 | 0.5464 | -0.0094 | within noise |
| 32,768 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 40k | GM-MASE | 0.7787 | 0.7722 | +0.0065 | within noise |
| 32,768 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 40k | GM-CRPS | 0.5370 | 0.5260 | +0.0110 | worse |
| 8,192 | [E] (width 256) at 40k | GM-MASE | 0.7829 | 0.7985 | -0.0156 | within noise |
| 8,192 | [E] (width 256) at 40k | GM-CRPS | 0.5408 | 0.5559 | -0.0151 | better |
| 8,192 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 40k | GM-MASE | 0.7829 | 0.8102 | -0.0273 | better |
| 8,192 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 40k | GM-CRPS | 0.5408 | 0.5509 | -0.0101 | within noise |
| 8,192 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 40k | GM-MASE | 0.7829 | 0.7830 | -0.0001 | within noise |
| 8,192 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 40k | GM-CRPS | 0.5408 | 0.5330 | +0.0078 | within noise |
| 1,024 | [E] (width 256) at 40k | GM-MASE | 0.8551 | 0.8625 | -0.0074 | within noise |
| 1,024 | [E] (width 256) at 40k | GM-CRPS | 0.5856 | 0.5894 | -0.0038 | within noise |
| 1,024 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 40k | GM-MASE | 0.8551 | 0.8813 | -0.0262 | better |
| 1,024 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 40k | GM-CRPS | 0.5856 | 0.5947 | -0.0091 | within noise |
| 1,024 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 40k | GM-MASE | 0.8551 | 0.8534 | +0.0017 | within noise |
| 1,024 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 40k | GM-CRPS | 0.5856 | 0.5781 | +0.0075 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 40k, 32,768 | 0.7875 / 0.5780 | 0.7584 / 0.4912 | 0.7762 / 0.4840 |
| This run at 40k, 8,192 | 0.7853 / 0.5772 | 0.7671 / 0.4981 | 0.7927 / 0.4948 |
| This run at 40k, 1,024 | 0.8079 / 0.5937 | 0.9094 / 0.5855 | 0.9329 / 0.5651 |
| [E] (width 256) at 40k, 32,768 | 0.7982 / 0.5898 | 0.7773 / 0.5109 | 0.7886 / 0.4936 |
| [E] (width 256) at 40k, 8,192 | 0.7961 / 0.5891 | 0.7915 / 0.5200 | 0.8117 / 0.5103 |
| [E] (width 256) at 40k, 1,024 | 0.8173 / 0.6011 | 0.9172 / 0.5829 | 0.9339 / 0.5659 |
| Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 40k, 32,768 | 0.8229 / 0.5978 | 0.7720 / 0.4927 | 0.7849 / 0.4788 |
| Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 40k, 8,192 | 0.8211 / 0.5963 | 0.7847 / 0.5003 | 0.8080 / 0.4929 |
| Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 40k, 1,024 | 0.8449 / 0.6164 | 0.9180 / 0.5772 | 0.9450 / 0.5578 |
| Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 40k, 32,768 | 0.7782 / 0.5665 | 0.7616 / 0.4872 | 0.7671 / 0.4677 |
| Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 40k, 8,192 | 0.7794 / 0.5678 | 0.7780 / 0.4971 | 0.7972 / 0.4843 |
| Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 40k, 1,024 | 0.8033 / 0.5891 | 0.9128 / 0.5725 | 0.9351 / 0.5555 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 0.8482 / 0.5755, 20k 0.7965 / 0.5403, 80k 0.7653 / 0.5300.
