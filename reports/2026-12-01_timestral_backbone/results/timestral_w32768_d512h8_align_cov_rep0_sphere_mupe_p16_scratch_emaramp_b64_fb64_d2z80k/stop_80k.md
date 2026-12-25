**80k stop** of `timestral_w32768_d512h8_align_cov_rep0_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k` ([F] = [E] at width 512 with muP based on [E]: `--mup true --mup-base-width 256 --mup-base-layers 6 --mup-init-input 1 --mup-init-output 1` (the attention scale sqrt(32) / 64, the rate 5e-4 and the weight decay 0.2 for most hidden weights): window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 512 (8 heads of 64), forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, the latent sphere, L_rep weight 0; the flags of [E] `timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with `--width 512` and the 5 muP flags; the trainer, the head and the scores on cf-513av). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode with score.py of 1bf9dba2 (the code of its trainer at this stop); [E], the Timestral decode with score.py of f2c21236; the Timestral runs, their own scores (score_runs_box of Timestral #25, the 3 contexts at each stop). n/a: no score at this step.

| Context | This run at 80k | [E] (width 256) at 80k | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 80k | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 80k |
|---|---|---|---|---|
| 32,768 | 0.7653 / 0.5300 | 0.7773 / 0.5364 | 0.7526 / 0.5148 | 0.7469 / 0.5111 |
| 8,192 | 0.7748 / 0.5377 | 0.7857 / 0.5432 | 0.7609 / 0.5202 | 0.7555 / 0.5175 |
| 1,024 | 0.8429 / 0.5839 | 0.8515 / 0.5823 | 0.8347 / 0.5634 | 0.8263 / 0.5615 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [E] (width 256) at 80k | GM-MASE | 0.7653 | 0.7773 | -0.0120 | within noise |
| 32,768 | [E] (width 256) at 80k | GM-CRPS | 0.5300 | 0.5364 | -0.0064 | within noise |
| 32,768 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 80k | GM-MASE | 0.7653 | 0.7526 | +0.0127 | within noise |
| 32,768 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 80k | GM-CRPS | 0.5300 | 0.5148 | +0.0152 | worse |
| 32,768 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 80k | GM-MASE | 0.7653 | 0.7469 | +0.0184 | within noise |
| 32,768 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 80k | GM-CRPS | 0.5300 | 0.5111 | +0.0189 | worse |
| 8,192 | [E] (width 256) at 80k | GM-MASE | 0.7748 | 0.7857 | -0.0109 | within noise |
| 8,192 | [E] (width 256) at 80k | GM-CRPS | 0.5377 | 0.5432 | -0.0055 | within noise |
| 8,192 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 80k | GM-MASE | 0.7748 | 0.7609 | +0.0139 | within noise |
| 8,192 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 80k | GM-CRPS | 0.5377 | 0.5202 | +0.0175 | worse |
| 8,192 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 80k | GM-MASE | 0.7748 | 0.7555 | +0.0193 | worse |
| 8,192 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 80k | GM-CRPS | 0.5377 | 0.5175 | +0.0202 | worse |
| 1,024 | [E] (width 256) at 80k | GM-MASE | 0.8429 | 0.8515 | -0.0086 | within noise |
| 1,024 | [E] (width 256) at 80k | GM-CRPS | 0.5839 | 0.5823 | +0.0016 | within noise |
| 1,024 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 80k | GM-MASE | 0.8429 | 0.8347 | +0.0082 | within noise |
| 1,024 | Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 80k | GM-CRPS | 0.5839 | 0.5634 | +0.0205 | worse |
| 1,024 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 80k | GM-MASE | 0.8429 | 0.8263 | +0.0166 | within noise |
| 1,024 | Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 80k | GM-CRPS | 0.5839 | 0.5615 | +0.0224 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 80k, 32,768 | 0.7659 / 0.5687 | 0.7574 / 0.4887 | 0.7716 / 0.4779 |
| This run at 80k, 8,192 | 0.7661 / 0.5695 | 0.7763 / 0.5021 | 0.7966 / 0.4955 |
| This run at 80k, 1,024 | 0.7862 / 0.5855 | 0.9150 / 0.5951 | 0.9319 / 0.5688 |
| [E] (width 256) at 80k, 32,768 | 0.7829 / 0.5764 | 0.7643 / 0.4949 | 0.7758 / 0.4814 |
| [E] (width 256) at 80k, 8,192 | 0.7805 / 0.5756 | 0.7830 / 0.5077 | 0.8024 / 0.4995 |
| [E] (width 256) at 80k, 1,024 | 0.8022 / 0.5896 | 0.9124 / 0.5841 | 0.9290 / 0.5620 |
| Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 80k, 32,768 | 0.7497 / 0.5499 | 0.7456 / 0.4755 | 0.7673 / 0.4692 |
| Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 80k, 8,192 | 0.7504 / 0.5506 | 0.7600 / 0.4824 | 0.7902 / 0.4834 |
| Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l) at 80k, 1,024 | 0.7810 / 0.5701 | 0.8992 / 0.5649 | 0.9226 / 0.5447 |
| Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 80k, 32,768 | 0.7422 / 0.5480 | 0.7425 / 0.4691 | 0.7641 / 0.4638 |
| Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 80k, 8,192 | 0.7431 / 0.5494 | 0.7598 / 0.4803 | 0.7846 / 0.4767 |
| Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l) at 80k, 1,024 | 0.7697 / 0.5685 | 0.8973 / 0.5646 | 0.9163 / 0.5404 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 0.8482 / 0.5755.
