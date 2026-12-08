# The Moirai weights let the D2Z run see 18 % of the GiftEvalPretrain values

The D2Z run (a linear decay of the learning rate to 0 over 332,000 steps) read the GiftEvalPretrain corpus 1.7 times, but it saw 18 % of its values. ERA5 and CMIP6 hold 87 % of the values and get 0.3 % of the draws.

![Share of the draws against share of the values, for each source](plots/moirai_weights.png)

The Moirai weights (the source weights of Moirai 1.0, uni2ts `lotsa_v1_weighted`) give draws in proportion to the values, with a cap of 4.6 % for each source: thus ERA5 and CMIP6 lie far below the diagonal. Passes = values read / values held. Values seen = the share of the values that the run read at least once.

## Repetition against the GIFT-Eval score

![GM-relative MASE of the D2Z save of step 320,000 on each GIFT-Eval test dataset, against the passes over the matching pretraining sources](plots/repetition_vs_mase.png)

The GM-relative MASE (the geometric mean of MASE divided by the MASE of seasonal naive, lower is better) shows almost no relation to the passes.

## The worst training windows of the two models

![The worst training windows of the released Timestral-5M and the D2Z save of step 320,000](plots/failure_pairs.png)

After a spike (kaggle_web_traffic_weekly, extended_web_traffic_with_missing), the D2Z save forecasts too high with a wide band, and the released model stays near the truth. In lcl, the D2Z save forecasts a flat line, and the released model copies the periodic spikes with the lower error. The released model repeats a past level shift of bdg-2_bear, and the D2Z save does not. The truth of subseasonal_precip is almost flat at zero, thus the naive error is almost zero and both ratios become very large.

## Decisions

- The Moirai weights stay the default sampler of timestral_repro.
- `--gift-sampler blast` gives the BLAST balance.
- The next GiftEvalPretrain run uses BLAST with an 80/20 mix, and starts from the pure synthetic pretrain. Its design waits for the OK of the user.

## Tables

Coverage of the D2Z run: the 8 most-read sources, then the 2 largest families (`results/coverage_summary.txt`).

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
| ERA5 (30 sources) | 96.6 B | 0.153 % | 0.12 | 11% |
| CMIP6 (33 sources) | 104.6 B | 0.139 % | 0.10 | 10% |
| all 152 sources | 231.0 B | 100 % | 1.7 | 18% |

The steps for one pass of every source, with 4 weightings of the sources (`results/weighting_steps.txt`).

| weighting | steps for 1 pass of every source | most-read sources after 332,000 steps (passes) |
|---|---|---|
| Moirai weights (now) | 3,175,265 | elecdemand, gfc14_load, pdb (544.3) |
| same weight for each of the 152 sources | 16,225,467 | elecdemand, gfc14_load, pdb (18,369.1) |
| same weight for each of the 91 families | 1,816,424 | elecdemand, gfc14_load, pdb (164,084.2) |
| in proportion to the size of each family | 150,915 | every source (2.2) |

The BLAST sampler bins 9 metric values of each row into a code of 61 values, puts the codes on a 2-D UMAP plane, and gives each row the cell of its code on a 100 × 100 grid. It draws a cell uniformly, then a row of the cell. One draw of each row in expectation needs S = C × n_max / d steps (C cells, n_max the rows of the largest cell). Here d = 204.8 draws a step, `DRAWS_PER_STEP = 0.8 × 256` of `build_blast_cells.py` (80 % of a batch of 256 rows, the mix of the next run), and the D2Z run had 204 rows a step.

The first 3 cell maps below come from the 30,187-row sample of the corpus (3,339,925 rows with the weights, `results/faithful_seed0.log`): 2 maps with the STL jumps of the BLAST code ("faithful", UMAP seeds 0 and 1) and 1 map with jumps of a tenth of the STL window ("tenth"). Tenth fails 2 of the 4 checks against faithful (`results/report_tenth.txt`), and the expert review accepted it: each mismatch is one bin of the seasonal strength, and its C lies between the C of the 2 faithful seeds. The last map ("full", `results/full.cells.log`) comes from all the 3,339,925 rows, with no weights. With the full map, one draw of each row in expectation needs 755,106 steps, 2.3 times the 332,000 steps of the D2Z run. The last 2 columns give the expected share of the rows with a cell that are drawn at least once.

| map | cells C | n_max | S (steps) | rows drawn at least once at 332,000 steps | rows drawn at least once at S |
|---|---|---|---|---|---|
| faithful, seed 0 | 3,772 | 35,927 | 661,706 | 88.3 % | 96.5 % |
| faithful, seed 1 | 3,179 | 35,928 | 557,694 | 89.5 % | 95.6 % |
| tenth, seed 0 | 3,359 | 35,927 | 589,255 | 89.9 % | 96.4 % |
| full (tenth, seed 0) | 4,797 | 32,238 | 755,106 | 91.6 % | 97.8 % |

The rows with the most draws are the 152 rows alone in their cell, with 14,174 expected draws each at 332,000 steps. Most come from azure_vm_traces_2017 (58), borg_cluster_data_2011 (24), extended_web_traffic_with_missing (16) and wiki-rolling_nips (16) (`results/single_row_cells.txt`).

## Protocol

- The D2Z run: 332,000 steps on GiftEvalPretrain, window 8,192, 204 GiftEvalPretrain rows a step, the Moirai weights. Setup: [the report of the run](https://github.com/jeremycochoy/timestral-reproduction/blob/master/reports/2026-12-05_timestral_5m_linear_decay/timestral_5m_linear_decay.md).
- The forecasts and scores use the released Timestral-5M and the D2Z save of step 320,000, the lowest GM-relative MASE of the 18 scored steps (`results/d2z_steps_gm_mase.csv`). One eval separates steps 320,000 and 332,000 by 0.0004.
- `scripts/coverage.py` computes the expected passes and the seen share of each source, from the index `gift_pretrain_index.json.gz` (md5 `74ea0d6b938bd24a2e568dbc348f0f69`, the same file at the root of this repo) and the row lengths `scripts/gift_row_lengths.npz`. `scripts/coverage_summary.py` makes the coverage table from `results/coverage.csv`, and `scripts/weighting_steps.py` the weightings table.
- `scripts/plot_repetition_vs_mase.py` reads the per-config MASE of the save (`results/d2z_step320000_all_results.csv`) and of seasonal naive (`results/seasonal_naive_all_results.csv`).
- `scripts/failure_pairs.py` scored both checkpoints on the same 8,000 training windows, with the seed 4242 (the trainings used the seeds 0 and 1). `scripts/plot_failure_pairs.py` drew the figure from `results/failure_pairs.pkl`.
- The BLAST cell maps of the sample come from the check of the tenth map against the faithful maps (2026-12-07): `results/report_tenth.txt` and the 3 map logs `results/faithful_seed0.log`, `results/faithful_seed1.log` and `results/tenth.cells.log`.
- The full map: the metric job ran on the box from 2026-12-07 05:58 to 2026-12-08 12:13 UTC, with `--stl-jumps tenth`. It started on 24 processes, then started again on 14 processes at 06:50 and at 07:22 UTC. Each new start kept the parts that were done (664 of 52,240). The first 2 starts used `blast.py` md5 `801d2427462b`, the third `c59e5c4caf85`. The only difference is `MK_BLOCK` (512, then 64). `MK_BLOCK` sets how many values `mk_score` compares in one step. It changes only the memory use, thus the metrics stay the same. The test `test_the_score_in_blocks_is_the_sum_of_the_signs_of_the_later_minus_the_earlier_values` of `tests/test_blast.py` (timestral-reproduction) checks the block sizes 1, 7, 300 and 1,000 on data with ties. The job folder (metrics, plane, map and logs) is at `s3://data.artifacts/gift_eval_pretrain/blast_full/`. `scripts/single_row_cells.py` reads `blast_cells.npz` and `job.json` of the job folder and writes `results/single_row_cells.txt`.
