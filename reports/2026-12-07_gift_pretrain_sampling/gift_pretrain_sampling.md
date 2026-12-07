# The sampling of GiftEvalPretrain: what the D2Z run saw, and the BLAST rebalance

The D2Z run (332,000 steps with the Moirai weights) read the GiftEvalPretrain corpus 1.7 times, but it saw only 18 % of the values. ERA5 and CMIP6 hold 87 % of the values and get 0.3 % of the draws, and the most-read sources get 544 passes.

## What the Moirai weights do

![Share of the draws of each source against its share of the values: a cap at 4.6 % and ERA5 and CMIP6 far below the diagonal](plots/moirai_weights.png)

Coverage of the D2Z run (332,000 steps, window 8,192, 204 GiftEvalPretrain rows a step). Passes = values read / values held. The 8 most-read sources, then the 2 largest families:

| source | values | share of the draws | passes | values seen |
|---|---|---|---|---|
| pdb | 35,040 | 0.00292 % | 544.3 | 100% |
| elecdemand | 17,520 | 0.00292 % | 544.3 | 100% |
| gfc14_load | 17,520 | 0.00292 % | 544.3 | 100% |
| spain | 70,128 | 0.00581 % | 540.5 | 100% |
| elf | 21,792 | 0.00361 % | 540.2 | 100% |
| sceaux | 34,223 | 0.00567 % | 540.1 | 100% |
| smart | 95,709 | 0.0158 % | 538.7 | 100% |
| bdg-2_panther | 919,800 | 0.152 % | 538.6 | 100% |
| ERA5 (30 sources) | 96.6 B | 0.153 % | 0.1 | 11% |
| CMIP6 (33 sources) | 104.6 B | 0.139 % | 0.1 | 10% |
| all 152 sources | 231.0 B | 100 % | 1.7 | 18% |

Steps for one pass of every source, with 4 weightings of the sources (window 8,192, 204 rows a step):

| weighting | steps for 1 pass of every source | most-read source after 332,000 steps (passes) |
|---|---|---|
| Moirai weights (now) | 3,175,265 | elecdemand (544.3) |
| same weight for each of the 152 sources | 16,225,467 | elecdemand (18,369.1) |
| same weight for each of the 91 families | 1,816,424 | elecdemand (164,084.2) |
| in proportion to the size of each family | 150,915 | every source (2.2) |

## Repetition against the GIFT-Eval score

![GM-relative MASE of the best D2Z save on each GIFT-Eval test dataset, against the passes over the pretraining sources of the same domain and frequency: Spearman correlation -0.20](plots/repetition_vs_mase.png)

## The worst training windows of the two models

![The worst windows of each model among 8,000 training windows: truth (black), released Timestral-5M (blue), D2Z save of step 320,000 (red), seasonal naive (dotted grey)](plots/failure_pairs.png)

After a spike (kaggle_web_traffic_weekly, weather), the D2Z save forecasts too high with a wide band, and the released model stays near the truth (1.1x and 1.5x the naive error, against 12.8x and 4.8x). The released model repeats a past level shift of bdg-2_bear (13.6x, the D2Z save 0.8x). The truth of subseasonal_precip is almost flat at zero, thus the naive error is almost zero and both ratios become very large.

## The BLAST rebalance

The BLAST sampler groups the rows into cells and draws a cell uniformly, then a row of the cell. One draw of each row in expectation needs S = C × n_max / d steps (C cells, n_max the rows of the largest cell, d = 204.8 draws a step).

The 3 cell maps of the 30,187-row sample of the corpus (3.34 M rows with the source weights). Coverage: the mean over the rows of the chance of one draw or more.

| map | metric time of a row | cells C | n_max | S (steps) | coverage at 332,000 steps | coverage at S |
|---|---|---|---|---|---|---|
| faithful, seed 0 | 20.9 s | 3,772 | 35,927 | 661,706 | 88.3 % | 96.5 % |
| faithful, seed 1 | 20.9 s | 3,179 | 35,928 | 557,694 | 89.5 % | 95.6 % |
| tenth, seed 0 | 1.89 s | 3,359 | 35,927 | 589,255 | 89.9 % | 96.4 % |

## Decisions

| decision |
|---|
| The Moirai weights stay the default sampler of timestral_repro. |
| `--gift-sampler blast` (PR 23 of timestral-reproduction) gives the BLAST balance. |
| The next GiftEvalPretrain run uses BLAST with an 80/20 mix, and starts from the pure synthetic pretrain. Its design waits for the OK of the user. |

## Protocol

- The D2Z run: 332,000 steps on GiftEvalPretrain, window 8,192, 204 rows a step, the Moirai weights (uni2ts `lotsa_v1_weighted`). Setup: [the report of the run](https://github.com/jeremycochoy/timestral-reproduction/blob/master/reports/2026-12-05_timestral_5m_linear_decay/timestral_5m_linear_decay.md).
- The forecasts and scores use the D2Z save of step 320,000 (the lowest total GM-relative MASE of the run) and the released Timestral-5M.
- `scripts/coverage.py` computes the expected passes and the seen share of each source, from the index `gift_pretrain_index.json.gz` (md5 `74ea0d6b938bd24a2e568dbc348f0f69`, the same file at the root of this repo) and the row lengths. `scripts/coverage_summary.py` makes the first table from `results/coverage.csv`, and `scripts/weighting_steps.py` writes the second (`results/weighting_steps.txt`).
- `scripts/failure_pairs.py` ran on a GPU box: it scored both checkpoints on the same 8,000 training windows (a seed that no training used), and `scripts/plot_failure_pairs.py` drew the figure.
- The BLAST cell maps come from the gate run of 2026-12-07 on the sample (`results/report_tenth.txt` and the 3 map logs in `results/`).
