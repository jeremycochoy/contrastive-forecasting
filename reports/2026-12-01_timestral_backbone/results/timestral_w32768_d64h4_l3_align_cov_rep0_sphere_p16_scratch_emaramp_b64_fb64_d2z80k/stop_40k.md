**40k stop** of `timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` ([S64]: window 32,768, batch 64, 3 encoder and 3 forecaster layers, patch 16, forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 0, the latent sphere, width 64 (4 heads of 16); the trainer on elisa, the head and the scores of this stop on cf-513as (the shared head queue)). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode with score.py of the sphere commit f2c21236; its twin, the Timestral decode with score.py of e2c14843; the Timestral runs, their own scores (score_runs_box of Timestral #25: the context 8,192 at each step, 32,768 at 80k only, 1,024 at 10k only). n/a: no score at this step.

| Context | This run at 40k | [C] (width 256, 6 + 6 layers, no sphere) at 40k | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k |
|---|---|---|---|---|
| 32,768 | 0.8899 / 0.6049 | 0.7988 / 0.5645 | 0.7960 / 0.5483 | n/a |
| 8,192 | 0.8888 / 0.6037 | 0.8052 / 0.5694 | 0.8039 / 0.5543 | 0.8106 / 0.5454 |
| 1,024 | 0.9584 / 0.6574 | 0.8643 / 0.6060 | 0.8857 / 0.6020 | 0.8745 / 0.5896 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [C] (width 256, 6 + 6 layers, no sphere) at 40k | GM-MASE | 0.8899 | 0.7988 | +0.0911 | worse |
| 32,768 | [C] (width 256, 6 + 6 layers, no sphere) at 40k | GM-CRPS | 0.6049 | 0.5645 | +0.0404 | worse |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | GM-MASE | 0.8899 | 0.7960 | +0.0939 | worse |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | GM-CRPS | 0.6049 | 0.5483 | +0.0566 | worse |
| 8,192 | [C] (width 256, 6 + 6 layers, no sphere) at 40k | GM-MASE | 0.8888 | 0.8052 | +0.0836 | worse |
| 8,192 | [C] (width 256, 6 + 6 layers, no sphere) at 40k | GM-CRPS | 0.6037 | 0.5694 | +0.0343 | worse |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | GM-MASE | 0.8888 | 0.8039 | +0.0849 | worse |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | GM-CRPS | 0.6037 | 0.5543 | +0.0494 | worse |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k | GM-MASE | 0.8888 | 0.8106 | +0.0782 | worse |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k | GM-CRPS | 0.6037 | 0.5454 | +0.0583 | worse |
| 1,024 | [C] (width 256, 6 + 6 layers, no sphere) at 40k | GM-MASE | 0.9584 | 0.8643 | +0.0941 | worse |
| 1,024 | [C] (width 256, 6 + 6 layers, no sphere) at 40k | GM-CRPS | 0.6574 | 0.6060 | +0.0514 | worse |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | GM-MASE | 0.9584 | 0.8857 | +0.0727 | worse |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | GM-CRPS | 0.6574 | 0.6020 | +0.0554 | worse |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k | GM-MASE | 0.9584 | 0.8745 | +0.0839 | worse |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k | GM-CRPS | 0.6574 | 0.5896 | +0.0678 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 40k, 32,768 | 0.9039 / 0.6624 | 0.8650 / 0.5450 | 0.8785 / 0.5291 |
| This run at 40k, 8,192 | 0.8972 / 0.6581 | 0.8672 / 0.5453 | 0.8890 / 0.5330 |
| This run at 40k, 1,024 | 0.9214 / 0.6796 | 1.0081 / 0.6436 | 1.0100 / 0.6158 |
| [C] (width 256, 6 + 6 layers, no sphere) at 40k, 32,768 | 0.8110 / 0.6216 | 0.7765 / 0.5052 | 0.7895 / 0.4903 |
| [C] (width 256, 6 + 6 layers, no sphere) at 40k, 8,192 | 0.8113 / 0.6218 | 0.7860 / 0.5117 | 0.8088 / 0.5029 |
| [C] (width 256, 6 + 6 layers, no sphere) at 40k, 1,024 | 0.8235 / 0.6316 | 0.9121 / 0.5852 | 0.9294 / 0.5632 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 40k, 32,768 | 0.8049 / 0.5965 | 0.7762 / 0.4973 | 0.7927 / 0.4850 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 40k, 8,192 | 0.8044 / 0.5970 | 0.7906 / 0.5064 | 0.8163 / 0.4995 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 40k, 1,024 | 0.8364 / 0.6206 | 0.9500 / 0.5915 | 0.9594 / 0.5656 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k, 8,192 | 0.8080 / 0.5825 | 0.8030 / 0.5023 | 0.8255 / 0.4985 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k, 1,024 | 0.8304 / 0.6045 | 0.9263 / 0.5818 | 0.9454 / 0.5598 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 1.0282 / 0.7015, 20k 0.9436 / 0.6499, 80k 0.8909 / 0.6024.
