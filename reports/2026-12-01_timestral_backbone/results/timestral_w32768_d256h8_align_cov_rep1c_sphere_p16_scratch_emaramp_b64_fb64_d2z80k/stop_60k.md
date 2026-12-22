**60k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` ([E+Lrep] = [C] + L_rep + the latent sphere: window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 256 (8 heads of 32), forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 1 with the positive pair removed; the latent sphere: the context latents that the forecaster reads and its output f at the norm 16, after SIGReg; e and the query tokens not on the sphere; the flags of [C] + L_rep `timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k` with `--data-root /workspace/gift --latent-sphere true`; the trainer on cf-513as; the head and the scores on cf-513au, the head on the local copy of GiftEvalPretrain (`--data-root /workspace/gift`)). 97 configs, GM-MASE / GM-CRPS. Lower is better.

[C] + L_rep read the Hub stream on elisa to its 25k save, then the local copy of cf-513ar. Its chunk order differs from [C] from step 10,400 on (the elisa outage drew 33 chunks again) and from its resume at 25k. The data mix and the flags stay the same.

The decodes: this run, the Timestral decode with score.py of f2c21236 (train_head.py of f2c21236, D2Z 15k); [C] + L_rep: score.py of e2c14843, the Timestral decode; the Timestral runs, their own scores (score_runs_box of Timestral #25: the context 8,192 at each step, 32,768 at 80k only, 1,024 at 10k only). n/a: no score at this step.

| Context | This run at 60k | [C] + L_rep (no sphere) at 60k | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k |
|---|---|---|---|---|
| 32,768 | 0.7738 / 0.5377 | 0.7804 / 0.5377 | 0.7775 / 0.5354 | n/a |
| 8,192 | 0.7820 / 0.5435 | 0.7854 / 0.5416 | 0.7875 / 0.5424 | 0.7758 / 0.5316 |
| 1,024 | 0.8638 / 0.5891 | 0.8536 / 0.5861 | 0.8669 / 0.5915 | 0.8528 / 0.5790 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [C] + L_rep (no sphere) at 60k | GM-MASE | 0.7738 | 0.7804 | -0.0066 | within noise |
| 32,768 | [C] + L_rep (no sphere) at 60k | GM-CRPS | 0.5377 | 0.5377 | +0.0000 | within noise |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | GM-MASE | 0.7738 | 0.7775 | -0.0037 | within noise |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | GM-CRPS | 0.5377 | 0.5354 | +0.0023 | within noise |
| 8,192 | [C] + L_rep (no sphere) at 60k | GM-MASE | 0.7820 | 0.7854 | -0.0034 | within noise |
| 8,192 | [C] + L_rep (no sphere) at 60k | GM-CRPS | 0.5435 | 0.5416 | +0.0019 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | GM-MASE | 0.7820 | 0.7875 | -0.0055 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | GM-CRPS | 0.5435 | 0.5424 | +0.0011 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k | GM-MASE | 0.7820 | 0.7758 | +0.0062 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k | GM-CRPS | 0.5435 | 0.5316 | +0.0119 | worse |
| 1,024 | [C] + L_rep (no sphere) at 60k | GM-MASE | 0.8638 | 0.8536 | +0.0102 | within noise |
| 1,024 | [C] + L_rep (no sphere) at 60k | GM-CRPS | 0.5891 | 0.5861 | +0.0030 | within noise |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | GM-MASE | 0.8638 | 0.8669 | -0.0031 | within noise |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | GM-CRPS | 0.5891 | 0.5915 | -0.0024 | within noise |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k | GM-MASE | 0.8638 | 0.8528 | +0.0110 | within noise |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k | GM-CRPS | 0.5891 | 0.5790 | +0.0101 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 60k, 32,768 | 0.7883 / 0.5803 | 0.7500 / 0.4945 | 0.7604 / 0.4788 |
| This run at 60k, 8,192 | 0.7887 / 0.5807 | 0.7641 / 0.5033 | 0.7825 / 0.4934 |
| This run at 60k, 1,024 | 0.8204 / 0.5997 | 0.9126 / 0.5864 | 0.9356 / 0.5649 |
| [C] + L_rep (no sphere) at 60k, 32,768 | 0.7908 / 0.5824 | 0.7637 / 0.4939 | 0.7704 / 0.4747 |
| [C] + L_rep (no sphere) at 60k, 8,192 | 0.7874 / 0.5811 | 0.7733 / 0.4997 | 0.7922 / 0.4881 |
| [C] + L_rep (no sphere) at 60k, 1,024 | 0.8075 / 0.5990 | 0.9116 / 0.5811 | 0.9243 / 0.5583 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 60k, 32,768 | 0.7841 / 0.5782 | 0.7595 / 0.4875 | 0.7784 / 0.4806 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 60k, 8,192 | 0.7848 / 0.5793 | 0.7782 / 0.4988 | 0.8042 / 0.4966 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 60k, 1,024 | 0.8140 / 0.6029 | 0.9324 / 0.5902 | 0.9505 / 0.5642 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k, 8,192 | 0.7710 / 0.5646 | 0.7691 / 0.4916 | 0.7955 / 0.4908 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k, 1,024 | 0.8048 / 0.5921 | 0.9123 / 0.5730 | 0.9277 / 0.5515 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 0.8531 / 0.5836, 20k 0.7982 / 0.5511, 40k 0.7877 / 0.5478, 80k 0.7717 / 0.5336.
