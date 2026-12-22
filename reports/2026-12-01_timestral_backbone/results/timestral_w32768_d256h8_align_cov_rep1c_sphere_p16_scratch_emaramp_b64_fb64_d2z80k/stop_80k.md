**80k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` ([E+Lrep] = [C] + L_rep + the latent sphere: window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 256 (8 heads of 32), forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 1 with the positive pair removed; the latent sphere: the context latents that the forecaster reads and its output f at the norm 16, after SIGReg; e and the query tokens not on the sphere; the flags of [C] + L_rep `timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k` with `--data-root /workspace/gift --latent-sphere true`; the trainer, the head and the scores on cf-513as). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The twin [C] + L_rep read the Hub stream on elisa to its 25k save, then the local copy of cf-513ar. Its chunk order differs from [C] (and from this run) from step 10,400 on (the elisa outage drew 33 chunks again) and from its resume at 25k. The data mix and the flags stay the same.

The decodes: this run, the Timestral decode with score.py of the sphere commit f2c21236; its twin, the Timestral decode with score.py of e2c14843; the Timestral runs, their own scores (score_runs_box of Timestral #25: the context 8,192 at each step, 32,768 at 80k only, 1,024 at 10k only). n/a: no score at this step.

| Context | This run at 80k | [C] + L_rep (no sphere) at 80k | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k |
|---|---|---|---|---|
| 32,768 | 0.7717 / 0.5336 | 0.7747 / 0.5361 | 0.7712 / 0.5310 | 0.7659 / 0.5283 |
| 8,192 | 0.7807 / 0.5396 | 0.7805 / 0.5400 | 0.7801 / 0.5379 | 0.7725 / 0.5318 |
| 1,024 | 0.8574 / 0.5850 | 0.8487 / 0.5817 | 0.8653 / 0.5887 | 0.8439 / 0.5740 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [C] + L_rep (no sphere) at 80k | GM-MASE | 0.7717 | 0.7747 | -0.0030 | within noise |
| 32,768 | [C] + L_rep (no sphere) at 80k | GM-CRPS | 0.5336 | 0.5361 | -0.0025 | within noise |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-MASE | 0.7717 | 0.7712 | +0.0005 | within noise |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-CRPS | 0.5336 | 0.5310 | +0.0026 | within noise |
| 32,768 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | GM-MASE | 0.7717 | 0.7659 | +0.0058 | within noise |
| 32,768 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | GM-CRPS | 0.5336 | 0.5283 | +0.0053 | within noise |
| 8,192 | [C] + L_rep (no sphere) at 80k | GM-MASE | 0.7807 | 0.7805 | +0.0002 | within noise |
| 8,192 | [C] + L_rep (no sphere) at 80k | GM-CRPS | 0.5396 | 0.5400 | -0.0004 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-MASE | 0.7807 | 0.7801 | +0.0006 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-CRPS | 0.5396 | 0.5379 | +0.0017 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | GM-MASE | 0.7807 | 0.7725 | +0.0082 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | GM-CRPS | 0.5396 | 0.5318 | +0.0078 | within noise |
| 1,024 | [C] + L_rep (no sphere) at 80k | GM-MASE | 0.8574 | 0.8487 | +0.0087 | within noise |
| 1,024 | [C] + L_rep (no sphere) at 80k | GM-CRPS | 0.5850 | 0.5817 | +0.0033 | within noise |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-MASE | 0.8574 | 0.8653 | -0.0079 | within noise |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-CRPS | 0.5850 | 0.5887 | -0.0037 | within noise |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | GM-MASE | 0.8574 | 0.8439 | +0.0135 | within noise |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | GM-CRPS | 0.5850 | 0.5740 | +0.0110 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 80k, 32,768 | 0.7785 / 0.5721 | 0.7574 / 0.4941 | 0.7686 / 0.4803 |
| This run at 80k, 8,192 | 0.7792 / 0.5731 | 0.7732 / 0.5029 | 0.7920 / 0.4946 |
| This run at 80k, 1,024 | 0.8068 / 0.5912 | 0.9173 / 0.5876 | 0.9400 / 0.5664 |
| [C] + L_rep (no sphere) at 80k, 32,768 | 0.7791 / 0.5782 | 0.7660 / 0.4944 | 0.7722 / 0.4767 |
| [C] + L_rep (no sphere) at 80k, 8,192 | 0.7761 / 0.5765 | 0.7778 / 0.5013 | 0.7950 / 0.4901 |
| [C] + L_rep (no sphere) at 80k, 1,024 | 0.8002 / 0.5949 | 0.9101 / 0.5755 | 0.9233 / 0.5545 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 80k, 32,768 | 0.7735 / 0.5710 | 0.7555 / 0.4830 | 0.7811 / 0.4826 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 80k, 8,192 | 0.7744 / 0.5723 | 0.7728 / 0.4946 | 0.8027 / 0.4971 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 80k, 1,024 | 0.8049 / 0.5957 | 0.9438 / 0.5920 | 0.9588 / 0.5677 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k, 32,768 | 0.7608 / 0.5630 | 0.7671 / 0.4914 | 0.7782 / 0.4808 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k, 8,192 | 0.7623 / 0.5636 | 0.7749 / 0.4941 | 0.7976 / 0.4914 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k, 1,024 | 0.7896 / 0.5849 | 0.9130 / 0.5700 | 0.9286 / 0.5501 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 0.8531 / 0.5836, 20k 0.7982 / 0.5511, 40k 0.7877 / 0.5478.
