**80k stop** of `timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` (orange with the latent sphere: window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 256 (8 heads of 32), forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp; the flags of orange `timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_p16_scratch_emaramp_b64_fb64_d2z80k` with `--latent-sphere true` (code f2c21236); the local copy, the trainer, the head and the scores on cf-513ar). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: our runs, the Timestral decode (score.py of f2c21236; R32: 8090b8a0, the sphere runs: f2c21236, the same score.py for a backbone with no sphere); the Timestral runs, their own scores (score_runs_box of Timestral #25: the context 8,192 at each step, 32,768 and 1,024 at some steps). n/a: no score at this step.

| Context | This run at 80k | run C (no L_rep) at 80k | [C] + L_rep at 80k | blue with the sphere at 80k | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k |
|---|---|---|---|---|---|---|
| 32,768 | 0.7737 / 0.5344 | 0.7849 / 0.5464 | 0.7747 / 0.5361 | 0.7728 / 0.5368 | 0.7712 / 0.5310 | 0.7659 / 0.5283 |
| 8,192 | 0.7817 / 0.5401 | 0.7915 / 0.5512 | 0.7805 / 0.5400 | 0.7793 / 0.5419 | 0.7801 / 0.5379 | 0.7725 / 0.5318 |
| 1,024 | 0.8399 / 0.5756 | 0.8540 / 0.5916 | 0.8487 / 0.5817 | 0.8579 / 0.5916 | 0.8653 / 0.5887 | 0.8439 / 0.5740 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | run C (no L_rep) at 80k | GM-MASE | 0.7737 | 0.7849 | -0.0112 | within noise |
| 32,768 | run C (no L_rep) at 80k | GM-CRPS | 0.5344 | 0.5464 | -0.0120 | better |
| 32,768 | [C] + L_rep at 80k | GM-MASE | 0.7737 | 0.7747 | -0.0010 | within noise |
| 32,768 | [C] + L_rep at 80k | GM-CRPS | 0.5344 | 0.5361 | -0.0017 | within noise |
| 32,768 | blue with the sphere at 80k | GM-MASE | 0.7737 | 0.7728 | +0.0009 | within noise |
| 32,768 | blue with the sphere at 80k | GM-CRPS | 0.5344 | 0.5368 | -0.0024 | within noise |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-MASE | 0.7737 | 0.7712 | +0.0025 | within noise |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-CRPS | 0.5344 | 0.5310 | +0.0034 | within noise |
| 32,768 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | GM-MASE | 0.7737 | 0.7659 | +0.0078 | within noise |
| 32,768 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | GM-CRPS | 0.5344 | 0.5283 | +0.0061 | within noise |
| 8,192 | run C (no L_rep) at 80k | GM-MASE | 0.7817 | 0.7915 | -0.0098 | within noise |
| 8,192 | run C (no L_rep) at 80k | GM-CRPS | 0.5401 | 0.5512 | -0.0111 | better |
| 8,192 | [C] + L_rep at 80k | GM-MASE | 0.7817 | 0.7805 | +0.0012 | within noise |
| 8,192 | [C] + L_rep at 80k | GM-CRPS | 0.5401 | 0.5400 | +0.0001 | within noise |
| 8,192 | blue with the sphere at 80k | GM-MASE | 0.7817 | 0.7793 | +0.0024 | within noise |
| 8,192 | blue with the sphere at 80k | GM-CRPS | 0.5401 | 0.5419 | -0.0018 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-MASE | 0.7817 | 0.7801 | +0.0016 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-CRPS | 0.5401 | 0.5379 | +0.0022 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | GM-MASE | 0.7817 | 0.7725 | +0.0092 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | GM-CRPS | 0.5401 | 0.5318 | +0.0083 | within noise |
| 1,024 | run C (no L_rep) at 80k | GM-MASE | 0.8399 | 0.8540 | -0.0141 | within noise |
| 1,024 | run C (no L_rep) at 80k | GM-CRPS | 0.5756 | 0.5916 | -0.0160 | better |
| 1,024 | [C] + L_rep at 80k | GM-MASE | 0.8399 | 0.8487 | -0.0088 | within noise |
| 1,024 | [C] + L_rep at 80k | GM-CRPS | 0.5756 | 0.5817 | -0.0061 | within noise |
| 1,024 | blue with the sphere at 80k | GM-MASE | 0.8399 | 0.8579 | -0.0180 | within noise |
| 1,024 | blue with the sphere at 80k | GM-CRPS | 0.5756 | 0.5916 | -0.0160 | better |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-MASE | 0.8399 | 0.8653 | -0.0254 | better |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-CRPS | 0.5756 | 0.5887 | -0.0131 | better |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | GM-MASE | 0.8399 | 0.8439 | -0.0040 | within noise |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | GM-CRPS | 0.5756 | 0.5740 | +0.0016 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 80k, 32,768 | 0.7763 / 0.5744 | 0.7624 / 0.4914 | 0.7786 / 0.4809 |
| This run at 80k, 8,192 | 0.7761 / 0.5750 | 0.7778 / 0.5011 | 0.8005 / 0.4940 |
| This run at 80k, 1,024 | 0.7943 / 0.5899 | 0.8967 / 0.5700 | 0.9108 / 0.5451 |
| run C (no L_rep) at 80k, 32,768 | 0.7915 / 0.5944 | 0.7685 / 0.4951 | 0.7846 / 0.4836 |
| run C (no L_rep) at 80k, 8,192 | 0.7915 / 0.5943 | 0.7802 / 0.5033 | 0.8027 / 0.4957 |
| run C (no L_rep) at 80k, 1,024 | 0.8067 / 0.6079 | 0.9116 / 0.5823 | 0.9291 / 0.5597 |
| [C] + L_rep at 80k, 32,768 | 0.7791 / 0.5782 | 0.7660 / 0.4944 | 0.7722 / 0.4767 |
| [C] + L_rep at 80k, 8,192 | 0.7761 / 0.5765 | 0.7778 / 0.5013 | 0.7950 / 0.4901 |
| [C] + L_rep at 80k, 1,024 | 0.8002 / 0.5949 | 0.9101 / 0.5755 | 0.9233 / 0.5545 |
| blue with the sphere at 80k, 32,768 | 0.7835 / 0.5790 | 0.7545 / 0.4921 | 0.7638 / 0.4802 |
| blue with the sphere at 80k, 8,192 | 0.7828 / 0.5793 | 0.7641 / 0.4991 | 0.7856 / 0.4939 |
| blue with the sphere at 80k, 1,024 | 0.8125 / 0.6004 | 0.9128 / 0.5805 | 0.9298 / 0.5801 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 80k, 32,768 | 0.7735 / 0.5710 | 0.7555 / 0.4830 | 0.7811 / 0.4826 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 80k, 8,192 | 0.7744 / 0.5723 | 0.7728 / 0.4946 | 0.8027 / 0.4971 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 80k, 1,024 | 0.8049 / 0.5957 | 0.9438 / 0.5920 | 0.9588 / 0.5677 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k, 32,768 | 0.7608 / 0.5630 | 0.7671 / 0.4914 | 0.7782 / 0.4808 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k, 8,192 | 0.7623 / 0.5636 | 0.7749 / 0.4941 | 0.7976 / 0.4914 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k, 1,024 | 0.7896 / 0.5849 | 0.9130 / 0.5700 | 0.9286 / 0.5501 |
