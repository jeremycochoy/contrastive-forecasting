**60k stop** of `timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k` ([C] + L_rep: window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 256 (8 heads of 32), forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 1 with the positive pair removed; the flags of run C `timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k` with `--rep-weight 1 --rep-positive constant`; the trainer on elisa GPU 0 (the Hub stream), the head and the scores on cf-513ar). 97 configs, GM-MASE / GM-CRPS. Lower is better.

During the elisa outage (08:23 to 11:38 UTC, 2026-12-21), the stream of [C] + L_rep drew 33 chunks again between steps 10,400 and 10,600 (after the 10k save). Thus its chunk order differs from run C from there. The data mix and the flags stay the same.

The decodes: our runs, the Timestral decode (score.py of e2c14843; R32: 8090b8a0, the sphere runs: f2c21236, the same score.py for a backbone with no sphere); the Timestral runs, their own scores (score_runs_box of Timestral #25: the context 8,192 at each step, 32,768 and 1,024 at some steps). n/a: no score at this step.

| Context | This run at 60k | run C (no L_rep) at 60k | R32 (L_rep 1, width 192, 8 + 8 layers) at 60k | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k |
|---|---|---|---|---|---|
| 32,768 | 0.7804 / 0.5377 | 0.7889 / 0.5536 | 0.8086 / 0.5489 | 0.7775 / 0.5354 | n/a |
| 8,192 | 0.7854 / 0.5416 | 0.7973 / 0.5591 | 0.8170 / 0.5550 | 0.7875 / 0.5424 | 0.7758 / 0.5316 |
| 1,024 | 0.8536 / 0.5861 | 0.8613 / 0.6022 | 0.8627 / 0.5966 | 0.8669 / 0.5915 | 0.8528 / 0.5790 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | run C (no L_rep) at 60k | GM-MASE | 0.7804 | 0.7889 | -0.0085 | within noise |
| 32,768 | run C (no L_rep) at 60k | GM-CRPS | 0.5377 | 0.5536 | -0.0159 | better |
| 32,768 | R32 (L_rep 1, width 192, 8 + 8 layers) at 60k | GM-MASE | 0.7804 | 0.8086 | -0.0282 | better |
| 32,768 | R32 (L_rep 1, width 192, 8 + 8 layers) at 60k | GM-CRPS | 0.5377 | 0.5489 | -0.0112 | better |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | GM-MASE | 0.7804 | 0.7775 | +0.0029 | within noise |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | GM-CRPS | 0.5377 | 0.5354 | +0.0023 | within noise |
| 8,192 | run C (no L_rep) at 60k | GM-MASE | 0.7854 | 0.7973 | -0.0119 | within noise |
| 8,192 | run C (no L_rep) at 60k | GM-CRPS | 0.5416 | 0.5591 | -0.0175 | better |
| 8,192 | R32 (L_rep 1, width 192, 8 + 8 layers) at 60k | GM-MASE | 0.7854 | 0.8170 | -0.0316 | better |
| 8,192 | R32 (L_rep 1, width 192, 8 + 8 layers) at 60k | GM-CRPS | 0.5416 | 0.5550 | -0.0134 | better |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | GM-MASE | 0.7854 | 0.7875 | -0.0021 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | GM-CRPS | 0.5416 | 0.5424 | -0.0008 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k | GM-MASE | 0.7854 | 0.7758 | +0.0096 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k | GM-CRPS | 0.5416 | 0.5316 | +0.0100 | within noise |
| 1,024 | run C (no L_rep) at 60k | GM-MASE | 0.8536 | 0.8613 | -0.0077 | within noise |
| 1,024 | run C (no L_rep) at 60k | GM-CRPS | 0.5861 | 0.6022 | -0.0161 | better |
| 1,024 | R32 (L_rep 1, width 192, 8 + 8 layers) at 60k | GM-MASE | 0.8536 | 0.8627 | -0.0091 | within noise |
| 1,024 | R32 (L_rep 1, width 192, 8 + 8 layers) at 60k | GM-CRPS | 0.5861 | 0.5966 | -0.0105 | better |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | GM-MASE | 0.8536 | 0.8669 | -0.0133 | within noise |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | GM-CRPS | 0.5861 | 0.5915 | -0.0054 | within noise |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k | GM-MASE | 0.8536 | 0.8528 | +0.0008 | within noise |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k | GM-CRPS | 0.5861 | 0.5790 | +0.0071 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 60k, 32,768 | 0.7908 / 0.5824 | 0.7637 / 0.4939 | 0.7704 / 0.4747 |
| This run at 60k, 8,192 | 0.7874 / 0.5811 | 0.7733 / 0.4997 | 0.7922 / 0.4881 |
| This run at 60k, 1,024 | 0.8075 / 0.5990 | 0.9116 / 0.5811 | 0.9243 / 0.5583 |
| run C (no L_rep) at 60k, 32,768 | 0.7974 / 0.6082 | 0.7700 / 0.4951 | 0.7860 / 0.4838 |
| run C (no L_rep) at 60k, 8,192 | 0.7983 / 0.6083 | 0.7830 / 0.5032 | 0.8091 / 0.4981 |
| run C (no L_rep) at 60k, 1,024 | 0.8131 / 0.6237 | 0.9189 / 0.5869 | 0.9388 / 0.5639 |
| R32 (L_rep 1, width 192, 8 + 8 layers) at 60k, 32,768 | 0.7977 / 0.5866 | 0.8171 / 0.5100 | 0.8290 / 0.4965 |
| R32 (L_rep 1, width 192, 8 + 8 layers) at 60k, 8,192 | 0.7983 / 0.5875 | 0.8368 / 0.5225 | 0.8475 / 0.5080 |
| R32 (L_rep 1, width 192, 8 + 8 layers) at 60k, 1,024 | 0.8113 / 0.6050 | 0.9236 / 0.5952 | 0.9466 / 0.5766 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 60k, 32,768 | 0.7841 / 0.5782 | 0.7595 / 0.4875 | 0.7784 / 0.4806 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 60k, 8,192 | 0.7848 / 0.5793 | 0.7782 / 0.4988 | 0.8042 / 0.4966 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 60k, 1,024 | 0.8140 / 0.6029 | 0.9324 / 0.5902 | 0.9505 / 0.5642 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k, 8,192 | 0.7710 / 0.5646 | 0.7691 / 0.4916 | 0.7955 / 0.4908 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k, 1,024 | 0.8048 / 0.5921 | 0.9123 / 0.5730 | 0.9277 / 0.5515 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 0.8372 / 0.5768, 20k 0.8022 / 0.5471, 40k 0.7837 / 0.5396, 80k 0.7747 / 0.5361.
