# Ablations of [E+Lrep] and of the contrastive loss at 80,000 steps

Student targets, EWMA normalisation and the GRU patch embedding are worse than [E+Lrep] beyond the seed gap in both metrics at the context 32,768. The 3 runs are worse in both metrics at the contexts 8,192 and 1,024. In the ablation of the contrastive loss, only student targets are worse beyond the seed gap.

Each value is the GM of the ratio to the seasonal naive over the 97 GIFT-Eval configurations (lower is better). The scores use the D2Z 15k head and the Timestral decode (the mean of the forecasts of the context and of the negated context, with a cap, and with a floor at 0 when the context has no negative value). The reference row of each table is the mean of the reference seeds at 80k, plus or minus half the seed gap (the highest score of the seeds minus the lowest score). Bold marks a score above the reference mean by more than the full seed gap (2 times the ± value), at the context 32,768 only. At the context 1,024, the 2 L_align seeds give the same GM-CRPS, so 2 seeds do not measure the noise there.

## Ablation of L_align ([E+Lrep])

![](plots/dots_ablation_lalign_mase.png)

GM-MASE of each L_align ablation at 80k. Grey band: the reference mean ± the seed gap. Right column: the certainty that the run is worse.

| Part | Our recipe | Replaced by | GM-MASE 32,768 | GM-CRPS 32,768 |
|---|---|---|---|---|
| | Reference: [E+Lrep], seeds 1 and 2 | | 0.7837 ± 0.0120 | 0.5423 ± 0.0086 |
| Data | Forked ARMA series | No forked ARMA series | 0.7768 | 0.5394 |
| Data | Crossfade series | No crossfade series | 0.7863 | 0.5419 |
| Data | Mixup, p = 0.3 | No mixup | **0.8090** | 0.5585 |
| Input | Timestral normalisation | EWMA normalisation | **0.8831** | **0.6241** |
| Input | Timestral patch embedding | GRU patch embedding | **0.9036** | **0.6372** |
| Model | Latent sphere after each stage | No sphere ([C+Lrep]) | 0.7747 | 0.5361 |
| Model | Depthwise causal convolution | No convolution | 0.7859 | 0.5469 |
| Model | No DropKey | DropKey, p = 0.1 | 0.7917 | 0.5407 |
| Model | No dropout | Dropout, p = 0.1, in the blocks | **0.8123** | 0.5505 |
| Loss | EMA teacher | Student targets | **1.7475** | **1.1749** |
| Loss | SIGReg on e | No SIGReg on e | 0.7967 | 0.5434 |
| Loss | SIGReg on h | No SIGReg on h | 0.7737 | 0.5466 |
| Loss | L_rep | No L_rep ([E]) | 0.7773 | 0.5364 |
| Loss | EMA teacher and L_rep | Student targets and no L_rep | **1.6897** | **1.1488** |
| Loss | SIGReg on e and on h | No SIGReg at all | 0.7695 | 0.5440 |
| Loss | EMA ramp 0.99995 to 1 | Constant momentum 0.99995 | 0.7758 | 0.5420 |

![](plots/dots_ablation_lalign_crps.png)

GM-CRPS of each L_align ablation at 80k.

![](plots/curves_ablation_lalign_mase.png)

GM-MASE of each L_align ablation at the stops 10k to 80k, against the range of the 2 reference seeds.

![](plots/curves_ablation_lalign_crps.png)

The same in GM-CRPS.

### Contexts 8,192 and 1,024

| Part | Our recipe | Replaced by | GM-MASE 8,192 | GM-CRPS 8,192 | GM-MASE 1,024 | GM-CRPS 1,024 |
|---|---|---|---|---|---|---|
| | Reference: [E+Lrep], seeds 1 and 2 | | 0.7920 ± 0.0114 | 0.5483 ± 0.0087 | 0.8537 ± 0.0037 | 0.5850 ± 0.0000 |
| Data | Forked ARMA series | No forked ARMA series | 0.7848 | 0.5452 | 0.8486 | 0.5856 |
| Data | Crossfade series | No crossfade series | 0.7936 | 0.5472 | 0.8559 | 0.5863 |
| Data | Mixup, p = 0.3 | No mixup | 0.8169 | 0.5640 | 0.8643 | 0.5933 |
| Input | Timestral normalisation | EWMA normalisation | 0.8853 | 0.6265 | 0.9132 | 0.6397 |
| Input | Timestral patch embedding | GRU patch embedding | 0.9036 | 0.6343 | 0.9285 | 0.6493 |
| Model | Latent sphere after each stage | No sphere ([C+Lrep]) | 0.7805 | 0.5400 | 0.8487 | 0.5817 |
| Model | Depthwise causal convolution | No convolution | 0.7951 | 0.5550 | 0.8693 | 0.6003 |
| Model | No DropKey | DropKey, p = 0.1 | 0.8008 | 0.5477 | 0.8573 | 0.5859 |
| Model | No dropout | Dropout, p = 0.1, in the blocks | 0.8161 | 0.5549 | 0.8652 | 0.5896 |
| Loss | EMA teacher | Student targets | 1.6737 | 1.1337 | 1.5641 | 1.0555 |
| Loss | SIGReg on e | No SIGReg on e | 0.7997 | 0.5454 | 0.8423 | 0.5788 |
| Loss | SIGReg on h | No SIGReg on h | 0.7832 | 0.5539 | 0.8538 | 0.5954 |
| Loss | L_rep | No L_rep ([E]) | 0.7857 | 0.5432 | 0.8515 | 0.5823 |
| Loss | EMA teacher and L_rep | Student targets and no L_rep | 1.6220 | 1.1017 | 1.5575 | 1.0555 |
| Loss | SIGReg on e and on h | No SIGReg at all | 0.7786 | 0.5512 | 0.8421 | 0.5898 |
| Loss | EMA ramp 0.99995 to 1 | Constant momentum 0.99995 | 0.7822 | 0.5465 | 0.8545 | 0.5848 |

## Ablation of the contrastive loss

The reference: the contrastive loss with the sphere on the backbone of [E] (weight 20, tau 2.5), seeds 1, 2 and 3. At the context 32,768, seed 3 is near seed 2 at the stops 10k to 40k. At the contexts 32,768 and 8,192, seed 3 is between seeds 1 and 2 at 80k. Thus at these contexts, seed 3 does not change the seed gap at 80k. At the context 1,024, seed 3 has the highest GM-CRPS at 80k. Thus seed 3 makes the seed gap of GM-CRPS at 1,024 larger.

![](plots/dots_ablation_contrastive_mase.png)

GM-MASE of each contrastive ablation at 80k. Grey band: the reference mean ± the seed gap. Right column: the certainty that the run is worse.

| Part | Our recipe | Replaced by | GM-MASE 32,768 | GM-CRPS 32,768 |
|---|---|---|---|---|
| | Reference: the contrastive loss with the sphere, seeds 1, 2 and 3 | | 0.7908 ± 0.0218 | 0.5539 ± 0.0161 |
| Model | Latent sphere after each stage | No sphere | 0.7767 | 0.5453 |
| Loss | Representation positive | No representation positive | 0.7714 | 0.5359 |
| Loss | Default negatives, representation positive | Matched negatives, no representation positive | 0.7737 | 0.5344 |
| Loss | EMA teacher | Student targets | **1.6978** | **1.1660** |
| Loss | SIGReg on e and on h | No SIGReg at all | 0.7873 | 0.5449 |
| Loss | EMA ramp 0.99995 to 1 | Constant momentum 0.99995 | 0.7831 | 0.5470 |

![](plots/dots_ablation_contrastive_crps.png)

GM-CRPS of each contrastive ablation at 80k.

![](plots/curves_ablation_contrastive_mase.png)

GM-MASE of each contrastive ablation at the stops 10k to 80k, against the range of the 3 reference seeds.

![](plots/curves_ablation_contrastive_crps.png)

The same in GM-CRPS.

### Contexts 8,192 and 1,024

| Part | Our recipe | Replaced by | GM-MASE 8,192 | GM-CRPS 8,192 | GM-MASE 1,024 | GM-CRPS 1,024 |
|---|---|---|---|---|---|---|
| | Reference: the contrastive loss with the sphere, seeds 1, 2 and 3 | | 0.7981 ± 0.0219 | 0.5581 ± 0.0154 | 0.8647 ± 0.0067 | 0.6015 ± 0.0077 |
| Model | Latent sphere after each stage | No sphere | 0.7820 | 0.5500 | 0.8614 | 0.5971 |
| Loss | Representation positive | No representation positive | 0.7796 | 0.5433 | 0.8418 | 0.5796 |
| Loss | Default negatives, representation positive | Matched negatives, no representation positive | 0.7817 | 0.5401 | 0.8399 | 0.5756 |
| Loss | EMA teacher | Student targets | 1.6094 | 1.1175 | 1.5246 | 1.0456 |
| Loss | SIGReg on e and on h | No SIGReg at all | 0.7936 | 0.5484 | 0.8533 | 0.5844 |
| Loss | EMA ramp 0.99995 to 1 | Constant momentum 0.99995 | 0.7884 | 0.5512 | 0.8639 | 0.5930 |

## All runs

Each cell: GM-MASE / GM-CRPS at the context 32,768.

| Run | What it is | Code | Steps | 10k | 20k | 40k | 60k | 80k |
|---|---|---|---|---|---|---|---|---|
| [C] `timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k` | L_align, no L_rep, no sphere. 6 + 6 layers, width 256, 8 attention heads of 32, patch 16, conv3 | e2c14843 | 80,000 | 0.8472 / 0.5968 | 0.8095 / 0.5507 | 0.7988 / 0.5645 | 0.7889 / 0.5536 | 0.7849 / 0.5464 |
| [C+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k` | [C] + L_rep (weight 1, no trivial positive) | e2c14843 | 80,000 | 0.8372 / 0.5768 | 0.8022 / 0.5471 | 0.7837 / 0.5396 | 0.7804 / 0.5377 | 0.7747 / 0.5361 |
| [E] `timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` | [C] + the latent sphere | f2c21236 | 80,000 | 0.8365 / 0.5872 | 0.8017 / 0.5502 | 0.7916 / 0.5501 | 0.7825 / 0.5382 | 0.7773 / 0.5364 |
| [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` | [E] + L_rep. The reference of the L_align ablation, seed 1 | f2c21236 | 80,000 | 0.8531 / 0.5836 | 0.7982 / 0.5511 | 0.7877 / 0.5478 | 0.7738 / 0.5377 | 0.7717 / 0.5336 |
| [E+Lrep] seed 2 `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab00_seed2` | [E+Lrep] with seed 2 | f2c21236 | 80,000 | 0.8597 / 0.5797 | 0.8142 / 0.5530 | 0.8037 / 0.5617 | not planned | 0.7956 / 0.5509 |
| [F] `timestral_w32768_d512h8_align_cov_rep0_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k` | [E] at width 512 (8 attention heads of 64), muP based on [E] | 1bf9dba2 | 80,000 | 0.8482 / 0.5755 | 0.7965 / 0.5403 | 0.7787 / 0.5370 | not planned | 0.7653 / 0.5300 |
| [F+Lrep] `timestral_w32768_d512h8_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k` | [E+Lrep] at width 512 (8 attention heads of 64), muP based on [E] | 1bf9dba2 | 80,000 | 0.8319 / 0.5676 | 0.7960 / 0.5414 | 0.7810 / 0.5373 | not planned | 0.7661 / 0.5280 |
| [L9-Fixed] `timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k` | [E+Lrep] at 9 + 9 layers, Depth-muP based on [E+Lrep], D2Z 130k. At 130k: 0.7744 / 0.5353 | 756450d0 | 130,000 | 0.8370 / 0.5746 | 0.7976 / 0.5428 | 0.7863 / 0.5429 | not planned | 0.7738 / 0.5442 |
| [S64] `timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` | [E] at 3 + 3 layers, width 64, 4 attention heads of 16 | f2c21236 | 80,000 | 1.0282 / 0.7015 | 0.9436 / 0.6499 | 0.8899 / 0.6049 | 0.8981 / 0.6054 | 0.8909 / 0.6024 |
| [S128] `timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` | [E] at 3 + 3 layers, width 128, 8 attention heads of 16 | f2c21236 | 80,000 | 0.9332 / 0.6352 | 0.8752 / 0.5851 | 0.8615 / 0.5809 | 0.8545 / 0.5802 | 0.8443 / 0.5784 |
| [S64+Lrep] `timestral_w32768_d64h4_l3_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` | [S64] + L_rep (weight 1, no trivial positive) | 4f5f4dc7 | 80,000 | 0.9989 / 0.6885 | 0.9344 / 0.6386 | 0.9042 / 0.6126 | not planned | 0.8896 / 0.6052 |
| [S64-muP-1.45M] `timestral_w32768_d128h4_l3_align_cov_rep0_sphere_mups64_p16_scratch_emaramp_b64_fb64_d2z80k` | [S64] at width 128 (4 attention heads of 32), muP based on [S64] | 4f5f4dc7 | 80,000 | 0.9441 / 0.6381 | 0.8776 / 0.6001 | 0.8617 / 0.5888 | not planned | 0.8637 / 0.5916 |
| [SC64] `timestral_w32768_d64h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` | the contrastive loss with the sphere at 3 + 3 layers, width 64, 4 attention heads of 16 | f2c21236 | 80,000 | 1.0153 / 0.7022 | 1.0157 / 0.6919 | 0.9502 / 0.6468 | 0.9307 / 0.6327 | 0.9269 / 0.6316 |
| [SC128b] `timestral_w32768_d128h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` | the contrastive loss with the sphere at 3 + 3 layers, width 128, 4 attention heads of 32 | f2c21236 | 80,000 | 0.9644 / 0.6579 | 0.9366 / 0.6426 | 0.9101 / 0.6163 | 0.9036 / 0.6150 | 0.8941 / 0.6072 |
| No forked ARMA series `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab01_noarma` | [E+Lrep] with no forked ARMA series | f2c21236 | 80,000 | 0.8333 / 0.5674 | 0.8156 / 0.5517 | 0.7857 / 0.5398 | not planned | 0.7768 / 0.5394 |
| No crossfade series `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab02_nocrossfade` | [E+Lrep] with no crossfade series | f2c21236 | 80,000 | 0.8461 / 0.5770 | 0.8021 / 0.5509 | 0.8098 / 0.5539 | not planned | 0.7863 / 0.5419 |
| No mixup `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab03_nomixup` | [E+Lrep] with no mixup | f2c21236 | 80,000 | 0.8513 / 0.5756 | 0.8123 / 0.5468 | 0.7972 / 0.5516 | not planned | 0.8090 / 0.5585 |
| EWMA normalisation `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab04_ewma` | [E+Lrep] with EWMA normalisation | f2c21236 | 80,000 | 0.9071 / 0.6375 | 0.8982 / 0.6326 | 0.8885 / 0.6283 | not planned | 0.8831 / 0.6241 |
| GRU patch embedding `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab06_gru` | [E+Lrep] with the GRU patch embedding (with the missing-value flags) | 3f352926 | 80,000 | 0.8894 / 0.6114 | 0.8592 / 0.5911 | 0.9222 / 0.6566 | not planned | 0.9036 / 0.6372 |
| No convolution `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab08_noconv` | [E+Lrep] with no convolution | f2c21236 | 80,000 | 0.8413 / 0.5699 | 0.8191 / 0.5580 | 0.8017 / 0.5542 | not planned | 0.7859 / 0.5469 |
| DropKey, p = 0.1 `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab09_dropkey01` | [E+Lrep] with DropKey 0.1 | f2c21236 | 80,000 | 0.8338 / 0.5707 | 0.7981 / 0.5459 | 0.8010 / 0.5502 | not planned | 0.7917 / 0.5407 |
| Dropout, p = 0.1, in the blocks `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab10_dropout01` | [E+Lrep] with dropout 0.1 in the blocks | df669ea0 | 80,000 | 0.8338 / 0.5675 | 0.8227 / 0.5612 | 0.8188 / 0.5526 | not planned | 0.8123 / 0.5505 |
| Student targets `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab11_noema` | [E+Lrep] with student targets (no EMA teacher) | f2c21236 | 80,000 | 1.2694 / 0.8600 | 1.8004 / 1.2143 | 1.7928 / 1.2083 | not planned | 1.7475 / 1.1749 |
| No SIGReg on e `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab12_nosigrege` | [E+Lrep] with no SIGReg on e | f2c21236 | 80,000 | 0.8255 / 0.5665 | 0.8193 / 0.5645 | 0.7967 / 0.5478 | not planned | 0.7967 / 0.5434 |
| No SIGReg on h `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab13_nosigregh` | [E+Lrep] with no SIGReg on h | f2c21236 | 80,000 | 0.8291 / 0.5743 | 0.8025 / 0.5468 | 0.7906 / 0.5446 | not planned | 0.7737 / 0.5466 |
| Student targets and no L_rep `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab16_noema_norep` | [E+Lrep] with no EMA teacher and no L_rep | f2c21236 | 80,000 | 1.2704 / 0.8798 | 1.6030 / 1.1045 | 1.7496 / 1.1828 | not planned | 1.6897 / 1.1488 |
| No SIGReg at all `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab17_nosigreg` | [E+Lrep] with no SIGReg at all | f2c21236 | 80,000 | 0.8076 / 0.5672 | 0.7830 / 0.5387 | 0.7781 / 0.5356 | not planned | 0.7695 / 0.5440 |
| Constant momentum 0.99995 `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab18_emaconst` | [E+Lrep] with the constant EMA momentum 0.99995 | f2c21236 | 80,000 | 0.8513 / 0.5930 | 0.8026 / 0.5467 | 0.7922 / 0.5468 | not planned | 0.7758 / 0.5420 |
| Contrastive `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` | the contrastive loss with the sphere on the backbone of [E] (weight 20, tau 2.5). The reference of the contrastive ablation, seed 1 | f2c21236 | 80,000 | 0.8299 / 0.5770 | 0.7925 / 0.5469 | 0.7766 / 0.5417 | 0.7711 / 0.5341 | 0.7728 / 0.5368 |
| Contrastive seed 2 `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC0_seed2` | the contrastive reference with seed 2 | f2c21236 | 80,000 | 0.8724 / 0.5880 | 0.8244 / 0.5621 | 0.8180 / 0.5618 | not planned | 0.8164 / 0.5691 |
| Contrastive seed 3 `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC0_seed3` | the contrastive reference with seed 3 | f2c21236 | 80,000 | 0.8768 / 0.5974 | 0.8225 / 0.5623 | 0.8050 / 0.5635 | not planned | 0.7832 / 0.5559 |
| No representation positive `timestral_w32768_d256h8_tau25_cw20_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` | the contrastive reference with no representation positive | f2c21236 | 80,000 | 0.8580 / 0.5922 | 0.8074 / 0.5536 | 0.7834 / 0.5466 | not planned | 0.7714 / 0.5359 |
| Matched negatives, no representation positive `timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` | the contrastive reference with matched negatives and no representation positive | f2c21236 | 80,000 | 0.8562 / 0.5848 | 0.8115 / 0.5535 | 0.7822 / 0.5526 | 0.7784 / 0.5334 | 0.7737 / 0.5344 |
| No sphere `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC4_nosphere` | the contrastive reference with no sphere | f2c21236 | 80,000 | 0.8387 / 0.5714 | 0.7915 / 0.5595 | 0.7844 / 0.5482 | not planned | 0.7767 / 0.5453 |
| Student targets `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC5_noema` | the contrastive reference with student targets (no EMA teacher) | f2c21236 | 80,000 | 1.3521 / 0.9250 | 1.8011 / 1.2163 | 1.7908 / 1.2057 | not planned | 1.6978 / 1.1660 |
| No SIGReg at all `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC6_nosigreg` | the contrastive reference with no SIGReg at all | f2c21236 | 80,000 | 0.8637 / 0.6030 | 0.8301 / 0.5778 | 0.8014 / 0.5540 | not planned | 0.7873 / 0.5449 |
| Constant momentum 0.99995 `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC7_emaconst` | the contrastive reference with the constant EMA momentum 0.99995 | f2c21236 | 80,000 | 0.8388 / 0.5773 | 0.7953 / 0.5486 | 0.7861 / 0.5465 | not planned | 0.7831 / 0.5470 |
| resblock 30k head `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_80k_resblock30k` | the resblock head of 30,000 steps on [E+Lrep] at 80k | f2c21236 | head 30,000 | not planned | not planned | not planned | not planned | 0.7717 / 0.5315 |
| linear 15k head `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_80k_linear15k` | the linear head of 15,000 steps on [E+Lrep] at 80k | f2c21236 | head 15,000 | not planned | not planned | not planned | not planned | 0.9791 / 0.6811 |

## Other figures

![](plots/seed_pairs.png)

The seeds of each reference at each stop ([E+Lrep]: seeds 1 and 2, the contrastive reference: seeds 1, 2 and 3). The number at each stop is the seed gap.

![](plots/base_models_by_term.png)

[C], [C+Lrep], [E], [E+Lrep] and the width-512 muP versions [F] and [F+Lrep], by horizon term.

![](plots/scores_scaling_F.png)

[F] and [F+Lrep] (width 512) against [E] and [E+Lrep] at the 3 contexts.

![](plots/scores_small_models.png)

The small models at 3 + 3 layers: L_align and the contrastive loss at the widths 64 and 128, with [S64+Lrep] and [S64-muP-1.45M].

![](plots/heads_appendix.png)

The 3 forecast heads on the frozen [E+Lrep] backbone at 80k, by horizon term.

[scripts/build_tables.py](scripts/build_tables.py) builds the tables from the per-configuration results and checks each value against the score files. The figure scripts are in [scripts/](scripts/).
