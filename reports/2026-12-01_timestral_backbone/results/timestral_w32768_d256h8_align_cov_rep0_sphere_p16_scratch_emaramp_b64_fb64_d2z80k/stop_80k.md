**80k stop** of `timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` ([E] = [C] + the latent sphere: window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 256 (8 heads of 32), forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 0; the latent sphere: the context latents that the forecaster reads and its output f at the norm 16, after SIGReg; e and the query tokens not on the sphere; the flags of [C] `timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k` with `--latent-sphere true`; the trainer, the head and the scores on cf-513as). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode with score.py of the sphere commit f2c21236; its twin, the Timestral decode with score.py of e2c14843; the Timestral runs, their own scores (score_runs_box of Timestral #25: the context 8,192 at each step, 32,768 at 80k only, 1,024 at 10k only). n/a: no score at this step.

| Context | This run at 80k | [C] (no sphere) at 80k | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k |
|---|---|---|---|---|
| 32,768 | 0.7773 / 0.5364 | 0.7849 / 0.5464 | 0.7712 / 0.5310 | 0.7659 / 0.5283 |
| 8,192 | 0.7857 / 0.5432 | 0.7915 / 0.5512 | 0.7801 / 0.5379 | 0.7725 / 0.5318 |
| 1,024 | 0.8515 / 0.5823 | 0.8540 / 0.5916 | 0.8653 / 0.5887 | 0.8439 / 0.5740 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [C] (no sphere) at 80k | GM-MASE | 0.7773 | 0.7849 | -0.0076 | within noise |
| 32,768 | [C] (no sphere) at 80k | GM-CRPS | 0.5364 | 0.5464 | -0.0100 | within noise |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-MASE | 0.7773 | 0.7712 | +0.0061 | within noise |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-CRPS | 0.5364 | 0.5310 | +0.0054 | within noise |
| 32,768 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | GM-MASE | 0.7773 | 0.7659 | +0.0114 | within noise |
| 32,768 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | GM-CRPS | 0.5364 | 0.5283 | +0.0081 | within noise |
| 8,192 | [C] (no sphere) at 80k | GM-MASE | 0.7857 | 0.7915 | -0.0058 | within noise |
| 8,192 | [C] (no sphere) at 80k | GM-CRPS | 0.5432 | 0.5512 | -0.0080 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-MASE | 0.7857 | 0.7801 | +0.0056 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-CRPS | 0.5432 | 0.5379 | +0.0053 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | GM-MASE | 0.7857 | 0.7725 | +0.0132 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | GM-CRPS | 0.5432 | 0.5318 | +0.0114 | worse |
| 1,024 | [C] (no sphere) at 80k | GM-MASE | 0.8515 | 0.8540 | -0.0025 | within noise |
| 1,024 | [C] (no sphere) at 80k | GM-CRPS | 0.5823 | 0.5916 | -0.0093 | within noise |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-MASE | 0.8515 | 0.8653 | -0.0138 | within noise |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-CRPS | 0.5823 | 0.5887 | -0.0064 | within noise |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | GM-MASE | 0.8515 | 0.8439 | +0.0076 | within noise |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | GM-CRPS | 0.5823 | 0.5740 | +0.0083 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 80k, 32,768 | 0.7829 / 0.5764 | 0.7643 / 0.4949 | 0.7758 / 0.4814 |
| This run at 80k, 8,192 | 0.7805 / 0.5756 | 0.7830 / 0.5077 | 0.8024 / 0.4995 |
| This run at 80k, 1,024 | 0.8022 / 0.5896 | 0.9124 / 0.5841 | 0.9290 / 0.5620 |
| [C] (no sphere) at 80k, 32,768 | 0.7915 / 0.5944 | 0.7685 / 0.4951 | 0.7846 / 0.4836 |
| [C] (no sphere) at 80k, 8,192 | 0.7915 / 0.5943 | 0.7802 / 0.5033 | 0.8027 / 0.4957 |
| [C] (no sphere) at 80k, 1,024 | 0.8067 / 0.6079 | 0.9116 / 0.5823 | 0.9291 / 0.5597 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 80k, 32,768 | 0.7735 / 0.5710 | 0.7555 / 0.4830 | 0.7811 / 0.4826 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 80k, 8,192 | 0.7744 / 0.5723 | 0.7728 / 0.4946 | 0.8027 / 0.4971 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 80k, 1,024 | 0.8049 / 0.5957 | 0.9438 / 0.5920 | 0.9588 / 0.5677 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k, 32,768 | 0.7608 / 0.5630 | 0.7671 / 0.4914 | 0.7782 / 0.4808 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k, 8,192 | 0.7623 / 0.5636 | 0.7749 / 0.4941 | 0.7976 / 0.4914 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k, 1,024 | 0.7896 / 0.5849 | 0.9130 / 0.5700 | 0.9286 / 0.5501 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 0.8365 / 0.5872, 20k 0.8017 / 0.5502.
