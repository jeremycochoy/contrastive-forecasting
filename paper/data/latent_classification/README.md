# Classification of the GIFT-Eval validation windows from the frozen latents

Data of the subsection "Classification from the latents" of Results (Table `tab:latent-probes`,
Figure `fig:latent-lda`). Computed on elisa on 2026-12-23 with the code and the method of
contrastive-forecasting report `reports/2026-12-21_latent_comparison` (issue 525, PR 526, code
`origin/experiments` 2edcbec4). The only changes: `models.py` names the 4 models below and puts
`h` on the sphere (the forecaster reads `h_t` on the sphere), and `analyse.py` keeps a results
folder with only some parts. The run folder on elisa: `/home/jupyter/cf_runs/paper-latents`
(code, `run_paper.sh`, logs, `latents_80k`, `results`, `lda_points.csv`). A copy of the run
script, of `lda_points.py` and of the 2 changes (a patch against `origin/experiments`) is in
`code/`. To run it again: copy the report code of 2edcbec4 to a new folder, apply the patch,
add `lda_points.py`, then `run_paper.sh setup`, `smoke`, `extract`, `analyse`.

| Name in the files | Name in the paper | Save |
|---|---|---|
| `L_align` | Ours, L_align | `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_80k.pth` (S3 `manual/cf_runs/cf-513/<run>/ckpt/`) |
| `L_contrastive` | Ours, L_contrastive | `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_80k.pth` (same) |
| `Timestral, our run` | Timestral, 6 layers | `moirai_cov8h_d2z_32k_conv3_flip_w256_6l/saves/80000` (timestral-reproduction issue 25) |
| `Timestral-5M, released` | Timestral-5M, released | `mistralai/Timestral-5M`, revision bdd20cfc |

- Windows: the validation split of GIFT-Eval (`Dataset(...).validation_dataset`, each series cut
  before its test windows), univariate rows, at most 256 rows of each of the 97 configurations
  (seed 0), the last 32,768 values of each row: 12,243 windows. The analysis keeps the 12,178
  windows with at least one observed value.
- Latent: the state of the last context token that the forecast reads. Our models: `h` on the
  sphere of radius 16. Timestral: the output of the norm of the time attention of the last block
  (the query tokens read keys and values made from it, and report 525 proves it on each model).
- Probes (`latent_metrics.probe_scores`): fit on the windows of half of the series, scored on the
  other half (a series and the series that share a window with it stay on one side). The C of a
  probe comes from 3 folds by series on the fit half. Balanced accuracy, with a 95 % interval from
  200 bootstrap draws of the held-out series (or datasets). The label `domain, held-out datasets`
  holds out whole datasets. The dataset label keeps 25 of the 28 datasets: bizitobs_application,
  saugeen and us_births have one series each.
- `probes.csv`: all the probes (lda, logistic, linear_svm, rbf_svm, knn) of all the labels (also the
  term, which the paper does not use), and the frequency alone as a feature for the domain on
  held-out datasets. `adjusted` = (a - 1/K) / (1 - 1/K), with a the balanced accuracy and K the
  classes: 0 is chance and 1 is perfect (scikit-learn `balanced_accuracy_score(adjusted=True)`).
  The table of the paper gives the `adjusted` values of the `logistic` rows.
- The label `frequency, held-out datasets` comes from `code/held_out_frequency.py` (2026-12-23): the
  probes of `domain, held-out datasets` with the frequency in place of the domain. It keeps 7 of the
  10 frequencies: 10S, A and Q are each in one dataset only, so a split of the datasets cannot put
  them on both sides.
- `lda_points.csv`, `lda_accuracy.csv`: the points of Figure `fig:latent-lda`
  (`latent_metrics.lda_view`: an LDA fit on half of the series, the points of the other half, and the
  frequency in 7 groups). `scripts/plot_latent_lda.py` draws `figures/latent_lda.pdf`.
