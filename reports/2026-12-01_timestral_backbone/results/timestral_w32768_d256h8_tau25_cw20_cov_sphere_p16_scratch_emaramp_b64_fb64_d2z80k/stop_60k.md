**60k stop** of `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` (blue with the latent sphere: window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 256 (8 heads of 32), forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp; the flags of blue `timestral_w32768_d256h8_tau25_cw20_cov_p16_scratch_emaramp_b64_fb64_d2z80k` with `--latent-sphere true` (code f2c21236: the forecaster reads h at the norm 16 and gives f at this norm); the local copy, the trainer, the head and the scores on cf-513ar). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: our runs, the Timestral decode (score.py of f2c21236; R32: 8090b8a0, the sphere runs: f2c21236, the same score.py for a backbone with no sphere); the Timestral runs, their own scores (score_runs_box of Timestral #25: the context 8,192 at each step, 32,768 and 1,024 at some steps). n/a: no score at this step.

| Context | This run at 60k | run C (no L_rep) at 60k | [C] + L_rep at 60k | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k |
|---|---|---|---|---|---|
| 32,768 | 0.7711 / 0.5341 | 0.7889 / 0.5536 | 0.7804 / 0.5377 | 0.7775 / 0.5354 | 0.7665 / 0.5260 |
| 8,192 | 0.7764 / 0.5382 | 0.7973 / 0.5591 | 0.7854 / 0.5416 | 0.7875 / 0.5424 | 0.7758 / 0.5316 |
| 1,024 | 0.8626 / 0.5895 | 0.8613 / 0.6022 | 0.8536 / 0.5861 | 0.8669 / 0.5915 | 0.8528 / 0.5790 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | run C (no L_rep) at 60k | GM-MASE | 0.7711 | 0.7889 | -0.0178 | within noise |
| 32,768 | run C (no L_rep) at 60k | GM-CRPS | 0.5341 | 0.5536 | -0.0195 | better |
| 32,768 | [C] + L_rep at 60k | GM-MASE | 0.7711 | 0.7804 | -0.0093 | within noise |
| 32,768 | [C] + L_rep at 60k | GM-CRPS | 0.5341 | 0.5377 | -0.0036 | within noise |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | GM-MASE | 0.7711 | 0.7775 | -0.0064 | within noise |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | GM-CRPS | 0.5341 | 0.5354 | -0.0013 | within noise |
| 32,768 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k | GM-MASE | 0.7711 | 0.7665 | +0.0046 | within noise |
| 32,768 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k | GM-CRPS | 0.5341 | 0.5260 | +0.0081 | within noise |
| 8,192 | run C (no L_rep) at 60k | GM-MASE | 0.7764 | 0.7973 | -0.0209 | better |
| 8,192 | run C (no L_rep) at 60k | GM-CRPS | 0.5382 | 0.5591 | -0.0209 | better |
| 8,192 | [C] + L_rep at 60k | GM-MASE | 0.7764 | 0.7854 | -0.0090 | within noise |
| 8,192 | [C] + L_rep at 60k | GM-CRPS | 0.5382 | 0.5416 | -0.0034 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | GM-MASE | 0.7764 | 0.7875 | -0.0111 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | GM-CRPS | 0.5382 | 0.5424 | -0.0042 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k | GM-MASE | 0.7764 | 0.7758 | +0.0006 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k | GM-CRPS | 0.5382 | 0.5316 | +0.0066 | within noise |
| 1,024 | run C (no L_rep) at 60k | GM-MASE | 0.8626 | 0.8613 | +0.0013 | within noise |
| 1,024 | run C (no L_rep) at 60k | GM-CRPS | 0.5895 | 0.6022 | -0.0127 | better |
| 1,024 | [C] + L_rep at 60k | GM-MASE | 0.8626 | 0.8536 | +0.0090 | within noise |
| 1,024 | [C] + L_rep at 60k | GM-CRPS | 0.5895 | 0.5861 | +0.0034 | within noise |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | GM-MASE | 0.8626 | 0.8669 | -0.0043 | within noise |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | GM-CRPS | 0.5895 | 0.5915 | -0.0020 | within noise |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k | GM-MASE | 0.8626 | 0.8528 | +0.0098 | within noise |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k | GM-CRPS | 0.5895 | 0.5790 | +0.0105 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 60k, 32,768 | 0.7869 / 0.5818 | 0.7468 / 0.4860 | 0.7548 / 0.4691 |
| This run at 60k, 8,192 | 0.7857 / 0.5816 | 0.7552 / 0.4913 | 0.7737 / 0.4810 |
| This run at 60k, 1,024 | 0.8163 / 0.6034 | 0.9224 / 0.5840 | 0.9319 / 0.5600 |
| run C (no L_rep) at 60k, 32,768 | 0.7974 / 0.6082 | 0.7700 / 0.4951 | 0.7860 / 0.4838 |
| run C (no L_rep) at 60k, 8,192 | 0.7983 / 0.6083 | 0.7830 / 0.5032 | 0.8091 / 0.4981 |
| run C (no L_rep) at 60k, 1,024 | 0.8131 / 0.6237 | 0.9189 / 0.5869 | 0.9388 / 0.5639 |
| [C] + L_rep at 60k, 32,768 | 0.7908 / 0.5824 | 0.7637 / 0.4939 | 0.7704 / 0.4747 |
| [C] + L_rep at 60k, 8,192 | 0.7874 / 0.5811 | 0.7733 / 0.4997 | 0.7922 / 0.4881 |
| [C] + L_rep at 60k, 1,024 | 0.8075 / 0.5990 | 0.9116 / 0.5811 | 0.9243 / 0.5583 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 60k, 32,768 | 0.7841 / 0.5782 | 0.7595 / 0.4875 | 0.7784 / 0.4806 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 60k, 8,192 | 0.7848 / 0.5793 | 0.7782 / 0.4988 | 0.8042 / 0.4966 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 60k, 1,024 | 0.8140 / 0.6029 | 0.9324 / 0.5902 | 0.9505 / 0.5642 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k, 32,768 | 0.7705 / 0.5644 | 0.7538 / 0.4844 | 0.7688 / 0.4749 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k, 8,192 | 0.7710 / 0.5646 | 0.7691 / 0.4916 | 0.7955 / 0.4908 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k, 1,024 | 0.8048 / 0.5921 | 0.9123 / 0.5730 | 0.9277 / 0.5515 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 0.8299 / 0.5770, 20k 0.7925 / 0.5469, 40k 0.7766 / 0.5417, 80k 0.7728 / 0.5368.
