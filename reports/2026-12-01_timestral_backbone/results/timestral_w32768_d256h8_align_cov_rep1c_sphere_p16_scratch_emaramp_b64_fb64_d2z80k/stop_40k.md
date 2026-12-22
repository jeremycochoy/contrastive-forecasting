**40k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` ([E+Lrep] = [C] + L_rep + the latent sphere: window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 256 (8 heads of 32), forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 1 with the positive pair removed; the latent sphere: the context latents that the forecaster reads and its output f at the norm 16, after SIGReg; e and the query tokens not on the sphere; the flags of [C] + L_rep `timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k` with `--data-root /workspace/gift --latent-sphere true`; the trainer on cf-513as; the head and the scores on cf-513at, the head on the local copy of GiftEvalPretrain (`--data-root /workspace/gift`)). 97 configs, GM-MASE / GM-CRPS. Lower is better.

[C] + L_rep read the Hub stream on elisa to its 25k save, then the local copy of cf-513ar. Its chunk order differs from [C] from step 10,400 on (the elisa outage drew 33 chunks again) and from its resume at 25k. The data mix and the flags stay the same.

The decodes: this run, the Timestral decode with score.py of f2c21236 (train_head.py of f2c21236, D2Z 15k); [C] + L_rep: score.py of e2c14843, the Timestral decode; the Timestral runs, their own scores (score_runs_box of Timestral #25: the context 8,192 at each step, 32,768 at 80k only, 1,024 at 10k only). n/a: no score at this step.

| Context | This run at 40k | [C] + L_rep (no sphere) at 40k | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k |
|---|---|---|---|---|
| 32,768 | 0.7877 / 0.5478 | 0.7837 / 0.5396 | 0.7960 / 0.5483 | n/a |
| 8,192 | 0.7944 / 0.5522 | 0.7883 / 0.5440 | 0.8039 / 0.5543 | 0.8106 / 0.5454 |
| 1,024 | 0.8685 / 0.5960 | 0.8624 / 0.5879 | 0.8857 / 0.6020 | 0.8745 / 0.5896 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [C] + L_rep (no sphere) at 40k | GM-MASE | 0.7877 | 0.7837 | +0.0040 | within noise |
| 32,768 | [C] + L_rep (no sphere) at 40k | GM-CRPS | 0.5478 | 0.5396 | +0.0082 | within noise |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | GM-MASE | 0.7877 | 0.7960 | -0.0083 | within noise |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | GM-CRPS | 0.5478 | 0.5483 | -0.0005 | within noise |
| 8,192 | [C] + L_rep (no sphere) at 40k | GM-MASE | 0.7944 | 0.7883 | +0.0061 | within noise |
| 8,192 | [C] + L_rep (no sphere) at 40k | GM-CRPS | 0.5522 | 0.5440 | +0.0082 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | GM-MASE | 0.7944 | 0.8039 | -0.0095 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | GM-CRPS | 0.5522 | 0.5543 | -0.0021 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k | GM-MASE | 0.7944 | 0.8106 | -0.0162 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k | GM-CRPS | 0.5522 | 0.5454 | +0.0068 | within noise |
| 1,024 | [C] + L_rep (no sphere) at 40k | GM-MASE | 0.8685 | 0.8624 | +0.0061 | within noise |
| 1,024 | [C] + L_rep (no sphere) at 40k | GM-CRPS | 0.5960 | 0.5879 | +0.0081 | within noise |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | GM-MASE | 0.8685 | 0.8857 | -0.0172 | within noise |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | GM-CRPS | 0.5960 | 0.6020 | -0.0060 | within noise |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k | GM-MASE | 0.8685 | 0.8745 | -0.0060 | within noise |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k | GM-CRPS | 0.5960 | 0.5896 | +0.0064 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 40k, 32,768 | 0.7961 / 0.5899 | 0.7704 / 0.5036 | 0.7832 / 0.4907 |
| This run at 40k, 8,192 | 0.7946 / 0.5888 | 0.7851 / 0.5127 | 0.8034 / 0.5027 |
| This run at 40k, 1,024 | 0.8208 / 0.6041 | 0.9281 / 0.5989 | 0.9421 / 0.5723 |
| [C] + L_rep (no sphere) at 40k, 32,768 | 0.7983 / 0.5815 | 0.7596 / 0.4984 | 0.7702 / 0.4804 |
| [C] + L_rep (no sphere) at 40k, 8,192 | 0.7947 / 0.5804 | 0.7695 / 0.5058 | 0.7905 / 0.4938 |
| [C] + L_rep (no sphere) at 40k, 1,024 | 0.8155 / 0.5964 | 0.9165 / 0.5849 | 0.9397 / 0.5689 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 40k, 32,768 | 0.8049 / 0.5965 | 0.7762 / 0.4973 | 0.7927 / 0.4850 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 40k, 8,192 | 0.8044 / 0.5970 | 0.7906 / 0.5064 | 0.8163 / 0.4995 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 40k, 1,024 | 0.8364 / 0.6206 | 0.9500 / 0.5915 | 0.9594 / 0.5656 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k, 8,192 | 0.8080 / 0.5825 | 0.8030 / 0.5023 | 0.8255 / 0.4985 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k, 1,024 | 0.8304 / 0.6045 | 0.9263 / 0.5818 | 0.9454 / 0.5598 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 0.8531 / 0.5836, 20k 0.7982 / 0.5511, 80k 0.7717 / 0.5336.
