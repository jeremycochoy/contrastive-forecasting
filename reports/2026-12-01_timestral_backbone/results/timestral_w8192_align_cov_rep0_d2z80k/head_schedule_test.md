# The head schedule test on the 10k save of the second stage with no L_rep (cf#513, 2026-12-14)

The order of the user (2026-12-14 19:20:40 UTC): "You want to make a test with a d2z head and see if it's as good. And also a 15 steps d2z head too. Because if we get same perf with a 15steos d2z this will save us compute. So that's 2 variation of a classic head you can do at 1 checkpoint."

**The answer: at this save, the 2 D2Z heads score the same as the classic head, inside the noise.** The D2Z head of 15,000 steps uses half the head steps.

## The 3 heads

All 3 heads read the same backbone (`timestral_w8192_align_cov_rep0_d2z80k_10k.pth`), the same head stream (seed 20260722, the local copy of GiftEvalPretrain, the same batches as the Hub stream), with `train_head.py --head resblock --covariates --data-root /workspace/gift` on an RTX 5090. The scores use the score code `fa01ce5e` (B4, 97 configs).

| Head | Rate schedule after the warmup of 1,000 steps | Steps | Code | Box | Time | Last loss |
|---|---|---|---|---|---|---|
| classic | cosine down to 0.1 of the rate (the recipe) | 30,000 | `fa01ce5e` | cf-513aa | 2 h 03 min | 0.1524 |
| D2Z 15k | linear down to 0 (`--schedule linear --steps 15000`) | 15,000 | `ba9779ad` | cf-513ad | 52 min | 0.1643 |
| D2Z 30k | linear down to 0 (`--schedule linear`) | 30,000 | `ba9779ad` | cf-513ad | 1 h 49 min | 0.1521 |

`ba9779ad` adds only `--schedule` to `train_head.py`. With no flag it gives the old rates. The 2 D2Z heads have the same loss at step 1,000 (0.14751), the end of their common warmup. The classic head has 0.14807 there (another box and code). The time of D2Z 30k includes 16 min beside the 2 scores of D2Z 15k on the same GPU. The 2 boxes also differ in speed (4.08 and 4.87 steps/s alone).

## The scores (lower is better)

| Head | Context | GM-MASE | GM-CRPS | short GM-MASE / GM-CRPS | medium GM-MASE / GM-CRPS | long GM-MASE / GM-CRPS |
|---|---|---|---|---|---|---|
| classic | full (8,192) | 0.8131 | 0.5497 | 0.8001 / 0.5832 | 0.8158 / 0.5145 | 0.8454 / 0.5028 |
| D2Z 15k | full (8,192) | 0.8140 | 0.5510 | 0.8003 / 0.5845 | 0.8151 / 0.5141 | 0.8498 / 0.5056 |
| D2Z 30k | full (8,192) | 0.8110 | 0.5477 | 0.7956 / 0.5800 | 0.8176 / 0.5129 | 0.8458 / 0.5032 |
| classic | 1,024 | 0.8589 | 0.5874 | 0.8112 / 0.5933 | 0.9171 / 0.5928 | 0.9341 / 0.5670 |
| D2Z 15k | 1,024 | 0.8622 | 0.5877 | 0.8150 / 0.5980 | 0.9225 / 0.5874 | 0.9339 / 0.5617 |
| D2Z 30k | 1,024 | 0.8568 | 0.5856 | 0.8083 / 0.5924 | 0.9159 / 0.5884 | 0.9333 / 0.5654 |

| Head minus classic | Full GM-MASE | Full GM-CRPS | 1,024 GM-MASE | 1,024 GM-CRPS |
|---|---|---|---|---|
| D2Z 15k | +0.0009 | +0.0013 | +0.0033 | +0.0003 |
| D2Z 30k | -0.0021 | -0.0020 | -0.0021 | -0.0018 |

The noise thresholds of our runs are 0.0186 GM-MASE and 0.0105 GM-CRPS. All 8 differences are inside them. This is one save and one seed of each head.

## Files

- The head finals in S3, each with md5 = its ETag: `manual/cf_runs/cf-513/timestral_w8192_align_cov_rep0_d2z80k/heads/` `..._10k_resblock_final.pth` (4b8a4a581b1505a4a6a25e0d699965e9), `..._10k_resblock_d2z15k_final.pth` (0d903649e93555bbdd7b909749534c4b), `..._10k_resblock_d2z30k_final.pth` (385533a959f408369f8c9908a4268a32).
- The test: `head_schedule_test/` (the eval folders, the losses CSVs, the logs). The classic head: `stop_10k.md`, `eval/10k/`, `logs_cf-513aa_10k/`.
- The scripts: `scripts/sigrege01/head_schedule_test.sh` (on the box), `scripts/sigrege01/pull_head_test.sh` (elisa).
