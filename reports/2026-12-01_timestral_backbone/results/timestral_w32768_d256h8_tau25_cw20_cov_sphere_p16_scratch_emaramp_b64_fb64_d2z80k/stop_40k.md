**40k stop** of `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` (blue with the latent sphere: window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 256 (8 heads of 32), forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp; the flags of blue `timestral_w32768_d256h8_tau25_cw20_cov_p16_scratch_emaramp_b64_fb64_d2z80k` with `--latent-sphere true` (code f2c21236: the forecaster reads h at the norm 16 and gives f at this norm); the local copy, the trainer, the head and the scores on cf-513ar). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: our runs, the Timestral decode (score.py of f2c21236; R32: 8090b8a0, the sphere runs: f2c21236, the same score.py for a backbone with no sphere); the Timestral runs, their own scores (score_runs_box of Timestral #25: the context 8,192 at each step, 32,768 and 1,024 at some steps). n/a: no score at this step.

| Context | This run at 40k | run C (no L_rep) at 40k | [C] + L_rep at 40k | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k |
|---|---|---|---|---|---|
| 32,768 | 0.7766 / 0.5417 | 0.7988 / 0.5645 | 0.7837 / 0.5396 | 0.7960 / 0.5483 | 0.7994 / 0.5380 |
| 8,192 | 0.7833 / 0.5465 | 0.8052 / 0.5694 | 0.7883 / 0.5440 | 0.8039 / 0.5543 | 0.8106 / 0.5454 |
| 1,024 | 0.8619 / 0.5924 | 0.8643 / 0.6060 | 0.8624 / 0.5879 | 0.8857 / 0.6020 | 0.8745 / 0.5896 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | run C (no L_rep) at 40k | GM-MASE | 0.7766 | 0.7988 | -0.0222 | better |
| 32,768 | run C (no L_rep) at 40k | GM-CRPS | 0.5417 | 0.5645 | -0.0228 | better |
| 32,768 | [C] + L_rep at 40k | GM-MASE | 0.7766 | 0.7837 | -0.0071 | within noise |
| 32,768 | [C] + L_rep at 40k | GM-CRPS | 0.5417 | 0.5396 | +0.0021 | within noise |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | GM-MASE | 0.7766 | 0.7960 | -0.0194 | better |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | GM-CRPS | 0.5417 | 0.5483 | -0.0066 | within noise |
| 32,768 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k | GM-MASE | 0.7766 | 0.7994 | -0.0228 | better |
| 32,768 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k | GM-CRPS | 0.5417 | 0.5380 | +0.0037 | within noise |
| 8,192 | run C (no L_rep) at 40k | GM-MASE | 0.7833 | 0.8052 | -0.0219 | better |
| 8,192 | run C (no L_rep) at 40k | GM-CRPS | 0.5465 | 0.5694 | -0.0229 | better |
| 8,192 | [C] + L_rep at 40k | GM-MASE | 0.7833 | 0.7883 | -0.0050 | within noise |
| 8,192 | [C] + L_rep at 40k | GM-CRPS | 0.5465 | 0.5440 | +0.0025 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | GM-MASE | 0.7833 | 0.8039 | -0.0206 | better |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | GM-CRPS | 0.5465 | 0.5543 | -0.0078 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k | GM-MASE | 0.7833 | 0.8106 | -0.0273 | better |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k | GM-CRPS | 0.5465 | 0.5454 | +0.0011 | within noise |
| 1,024 | run C (no L_rep) at 40k | GM-MASE | 0.8619 | 0.8643 | -0.0024 | within noise |
| 1,024 | run C (no L_rep) at 40k | GM-CRPS | 0.5924 | 0.6060 | -0.0136 | better |
| 1,024 | [C] + L_rep at 40k | GM-MASE | 0.8619 | 0.8624 | -0.0005 | within noise |
| 1,024 | [C] + L_rep at 40k | GM-CRPS | 0.5924 | 0.5879 | +0.0045 | within noise |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | GM-MASE | 0.8619 | 0.8857 | -0.0238 | better |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | GM-CRPS | 0.5924 | 0.6020 | -0.0096 | within noise |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k | GM-MASE | 0.8619 | 0.8745 | -0.0126 | within noise |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k | GM-CRPS | 0.5924 | 0.5896 | +0.0028 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 40k, 32,768 | 0.7923 / 0.5904 | 0.7491 / 0.4898 | 0.7638 / 0.4780 |
| This run at 40k, 8,192 | 0.7909 / 0.5902 | 0.7611 / 0.4968 | 0.7861 / 0.4915 |
| This run at 40k, 1,024 | 0.8196 / 0.6096 | 0.9179 / 0.5829 | 0.9233 / 0.5587 |
| run C (no L_rep) at 40k, 32,768 | 0.8110 / 0.6216 | 0.7765 / 0.5052 | 0.7895 / 0.4903 |
| run C (no L_rep) at 40k, 8,192 | 0.8113 / 0.6218 | 0.7860 / 0.5117 | 0.8088 / 0.5029 |
| run C (no L_rep) at 40k, 1,024 | 0.8235 / 0.6316 | 0.9121 / 0.5852 | 0.9294 / 0.5632 |
| [C] + L_rep at 40k, 32,768 | 0.7983 / 0.5815 | 0.7596 / 0.4984 | 0.7702 / 0.4804 |
| [C] + L_rep at 40k, 8,192 | 0.7947 / 0.5804 | 0.7695 / 0.5058 | 0.7905 / 0.4938 |
| [C] + L_rep at 40k, 1,024 | 0.8155 / 0.5964 | 0.9165 / 0.5849 | 0.9397 / 0.5689 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 40k, 32,768 | 0.8049 / 0.5965 | 0.7762 / 0.4973 | 0.7927 / 0.4850 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 40k, 8,192 | 0.8044 / 0.5970 | 0.7906 / 0.5064 | 0.8163 / 0.4995 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 40k, 1,024 | 0.8364 / 0.6206 | 0.9500 / 0.5915 | 0.9594 / 0.5656 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k, 32,768 | 0.8069 / 0.5814 | 0.7834 / 0.4909 | 0.7959 / 0.4811 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k, 8,192 | 0.8080 / 0.5825 | 0.8030 / 0.5023 | 0.8255 / 0.4985 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k, 1,024 | 0.8304 / 0.6045 | 0.9263 / 0.5818 | 0.9454 / 0.5598 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 0.8299 / 0.5770, 20k 0.7925 / 0.5469, 80k 0.7728 / 0.5368.
