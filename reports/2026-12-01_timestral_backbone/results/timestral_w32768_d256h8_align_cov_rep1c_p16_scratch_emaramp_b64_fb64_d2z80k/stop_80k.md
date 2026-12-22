**80k stop** of `timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k` ([C] + L_rep: window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 256 (8 heads of 32), forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 1 with the positive pair removed; the flags of run C `timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k` with `--rep-weight 1 --rep-positive constant`; the trainer on elisa GPU 0 (the Hub stream), the head and the scores on cf-513ar). 97 configs, GM-MASE / GM-CRPS. Lower is better.

During the elisa outage (08:23 to 11:38 UTC, 2026-12-21), the stream of [C] + L_rep drew 33 chunks again between steps 10,400 and 10,600 (after the 10k save). Thus its chunk order differs from run C from there. The data mix and the flags stay the same.

The decodes: our runs, the Timestral decode (score.py of e2c14843; R32: 8090b8a0, the sphere runs: f2c21236, the same score.py for a backbone with no sphere); the Timestral runs, their own scores (score_runs_box of Timestral #25: the context 8,192 at each step, 32,768 and 1,024 at some steps). n/a: no score at this step.

| Context | This run at 80k | run C (no L_rep) at 80k | R32 (L_rep 1, width 192, 8 + 8 layers) at 80k | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k |
|---|---|---|---|---|---|
| 32,768 | 0.7747 / 0.5361 | 0.7849 / 0.5464 | 0.8025 / 0.5479 | 0.7712 / 0.5310 | 0.7659 / 0.5283 |
| 8,192 | 0.7805 / 0.5400 | 0.7915 / 0.5512 | 0.8111 / 0.5547 | 0.7801 / 0.5379 | 0.7725 / 0.5318 |
| 1,024 | 0.8487 / 0.5817 | 0.8540 / 0.5916 | 0.8515 / 0.5871 | 0.8653 / 0.5887 | n/a |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | run C (no L_rep) at 80k | GM-MASE | 0.7747 | 0.7849 | -0.0102 | within noise |
| 32,768 | run C (no L_rep) at 80k | GM-CRPS | 0.5361 | 0.5464 | -0.0103 | within noise |
| 32,768 | R32 (L_rep 1, width 192, 8 + 8 layers) at 80k | GM-MASE | 0.7747 | 0.8025 | -0.0278 | better |
| 32,768 | R32 (L_rep 1, width 192, 8 + 8 layers) at 80k | GM-CRPS | 0.5361 | 0.5479 | -0.0118 | better |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-MASE | 0.7747 | 0.7712 | +0.0035 | within noise |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-CRPS | 0.5361 | 0.5310 | +0.0051 | within noise |
| 32,768 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | GM-MASE | 0.7747 | 0.7659 | +0.0088 | within noise |
| 32,768 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | GM-CRPS | 0.5361 | 0.5283 | +0.0078 | within noise |
| 8,192 | run C (no L_rep) at 80k | GM-MASE | 0.7805 | 0.7915 | -0.0110 | within noise |
| 8,192 | run C (no L_rep) at 80k | GM-CRPS | 0.5400 | 0.5512 | -0.0112 | better |
| 8,192 | R32 (L_rep 1, width 192, 8 + 8 layers) at 80k | GM-MASE | 0.7805 | 0.8111 | -0.0306 | better |
| 8,192 | R32 (L_rep 1, width 192, 8 + 8 layers) at 80k | GM-CRPS | 0.5400 | 0.5547 | -0.0147 | better |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-MASE | 0.7805 | 0.7801 | +0.0004 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-CRPS | 0.5400 | 0.5379 | +0.0021 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | GM-MASE | 0.7805 | 0.7725 | +0.0080 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | GM-CRPS | 0.5400 | 0.5318 | +0.0082 | within noise |
| 1,024 | run C (no L_rep) at 80k | GM-MASE | 0.8487 | 0.8540 | -0.0053 | within noise |
| 1,024 | run C (no L_rep) at 80k | GM-CRPS | 0.5817 | 0.5916 | -0.0099 | within noise |
| 1,024 | R32 (L_rep 1, width 192, 8 + 8 layers) at 80k | GM-MASE | 0.8487 | 0.8515 | -0.0028 | within noise |
| 1,024 | R32 (L_rep 1, width 192, 8 + 8 layers) at 80k | GM-CRPS | 0.5817 | 0.5871 | -0.0054 | within noise |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-MASE | 0.8487 | 0.8653 | -0.0166 | within noise |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-CRPS | 0.5817 | 0.5887 | -0.0070 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 80k, 32,768 | 0.7791 / 0.5782 | 0.7660 / 0.4944 | 0.7722 / 0.4767 |
| This run at 80k, 8,192 | 0.7761 / 0.5765 | 0.7778 / 0.5013 | 0.7950 / 0.4901 |
| This run at 80k, 1,024 | 0.8002 / 0.5949 | 0.9101 / 0.5755 | 0.9233 / 0.5545 |
| run C (no L_rep) at 80k, 32,768 | 0.7915 / 0.5944 | 0.7685 / 0.4951 | 0.7846 / 0.4836 |
| run C (no L_rep) at 80k, 8,192 | 0.7915 / 0.5943 | 0.7802 / 0.5033 | 0.8027 / 0.4957 |
| run C (no L_rep) at 80k, 1,024 | 0.8067 / 0.6079 | 0.9116 / 0.5823 | 0.9291 / 0.5597 |
| R32 (L_rep 1, width 192, 8 + 8 layers) at 80k, 32,768 | 0.7899 / 0.5856 | 0.8102 / 0.5074 | 0.8283 / 0.4969 |
| R32 (L_rep 1, width 192, 8 + 8 layers) at 80k, 8,192 | 0.7906 / 0.5873 | 0.8320 / 0.5211 | 0.8456 / 0.5084 |
| R32 (L_rep 1, width 192, 8 + 8 layers) at 80k, 1,024 | 0.8000 / 0.5976 | 0.9108 / 0.5828 | 0.9372 / 0.5648 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 80k, 32,768 | 0.7735 / 0.5710 | 0.7555 / 0.4830 | 0.7811 / 0.4826 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 80k, 8,192 | 0.7744 / 0.5723 | 0.7728 / 0.4946 | 0.8027 / 0.4971 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 80k, 1,024 | 0.8049 / 0.5957 | 0.9438 / 0.5920 | 0.9588 / 0.5677 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k, 32,768 | 0.7608 / 0.5630 | 0.7671 / 0.4914 | 0.7782 / 0.4808 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k, 8,192 | 0.7623 / 0.5636 | 0.7749 / 0.4941 | 0.7976 / 0.4914 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 0.8372 / 0.5768, 20k 0.8022 / 0.5471, 40k 0.7837 / 0.5396.
