**40k stop** of `timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` ([E] = [C] + the latent sphere: window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 256 (8 heads of 32), forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 0, the latent sphere (code f2c21236); the trainer on cf-513as, the head and the scores on cf-513ar (the shared head queue)). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: our runs, the Timestral decode (score.py of f2c21236; R32: 8090b8a0, the sphere runs: f2c21236, the same score.py for a backbone with no sphere); the Timestral runs, their own scores (score_runs_box of Timestral #25: the context 8,192 at each step, 32,768 and 1,024 at some steps). n/a: no score at this step.

| Context | This run at 40k | [C] (no sphere) at 40k | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k |
|---|---|---|---|---|
| 32,768 | 0.7916 / 0.5501 | 0.7988 / 0.5645 | 0.7960 / 0.5483 | n/a |
| 8,192 | 0.7985 / 0.5559 | 0.8052 / 0.5694 | 0.8039 / 0.5543 | 0.8106 / 0.5454 |
| 1,024 | 0.8625 / 0.5894 | 0.8643 / 0.6060 | 0.8857 / 0.6020 | 0.8745 / 0.5896 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [C] (no sphere) at 40k | GM-MASE | 0.7916 | 0.7988 | -0.0072 | within noise |
| 32,768 | [C] (no sphere) at 40k | GM-CRPS | 0.5501 | 0.5645 | -0.0144 | better |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | GM-MASE | 0.7916 | 0.7960 | -0.0044 | within noise |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | GM-CRPS | 0.5501 | 0.5483 | +0.0018 | within noise |
| 8,192 | [C] (no sphere) at 40k | GM-MASE | 0.7985 | 0.8052 | -0.0067 | within noise |
| 8,192 | [C] (no sphere) at 40k | GM-CRPS | 0.5559 | 0.5694 | -0.0135 | better |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | GM-MASE | 0.7985 | 0.8039 | -0.0054 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | GM-CRPS | 0.5559 | 0.5543 | +0.0016 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k | GM-MASE | 0.7985 | 0.8106 | -0.0121 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k | GM-CRPS | 0.5559 | 0.5454 | +0.0105 | worse |
| 1,024 | [C] (no sphere) at 40k | GM-MASE | 0.8625 | 0.8643 | -0.0018 | within noise |
| 1,024 | [C] (no sphere) at 40k | GM-CRPS | 0.5894 | 0.6060 | -0.0166 | better |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | GM-MASE | 0.8625 | 0.8857 | -0.0232 | better |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | GM-CRPS | 0.5894 | 0.6020 | -0.0126 | better |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k | GM-MASE | 0.8625 | 0.8745 | -0.0120 | within noise |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k | GM-CRPS | 0.5894 | 0.5896 | -0.0002 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 40k, 32,768 | 0.7982 / 0.5898 | 0.7773 / 0.5109 | 0.7886 / 0.4936 |
| This run at 40k, 8,192 | 0.7961 / 0.5891 | 0.7915 / 0.5200 | 0.8117 / 0.5103 |
| This run at 40k, 1,024 | 0.8173 / 0.6011 | 0.9172 / 0.5829 | 0.9339 / 0.5659 |
| [C] (no sphere) at 40k, 32,768 | 0.8110 / 0.6216 | 0.7765 / 0.5052 | 0.7895 / 0.4903 |
| [C] (no sphere) at 40k, 8,192 | 0.8113 / 0.6218 | 0.7860 / 0.5117 | 0.8088 / 0.5029 |
| [C] (no sphere) at 40k, 1,024 | 0.8235 / 0.6316 | 0.9121 / 0.5852 | 0.9294 / 0.5632 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 40k, 32,768 | 0.8049 / 0.5965 | 0.7762 / 0.4973 | 0.7927 / 0.4850 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 40k, 8,192 | 0.8044 / 0.5970 | 0.7906 / 0.5064 | 0.8163 / 0.4995 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 40k, 1,024 | 0.8364 / 0.6206 | 0.9500 / 0.5915 | 0.9594 / 0.5656 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k, 8,192 | 0.8080 / 0.5825 | 0.8030 / 0.5023 | 0.8255 / 0.4985 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k, 1,024 | 0.8304 / 0.6045 | 0.9263 / 0.5818 | 0.9454 / 0.5598 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 0.8365 / 0.5872, 20k 0.8017 / 0.5502, 80k 0.7773 / 0.5364.
