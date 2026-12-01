# Contrastive Forecasting

This code trains the models of the paper [*Don't Forecast the Noise: Latent-Space Pretraining for
Time-Series Foundation Models*](https://arxiv.org/abs/2611.41588). A small transformer reads a time
series as patches. It learns to forecast the latent of the next patch: an alignment loss, a
contrastive loss on the latents, and SIGReg. A forecast head then decodes the latents into values,
and the GIFT-Eval benchmark gives the scores.

| File | What it holds |
|---|---|
| `train.py` | the flags, the recipes, the training loop, the saves and the resume |
| `model.py` | the backbone: patch encoder, encoder, forecaster, EMA teacher, muP |
| `loss.py` | L_align, L_rep, the single contrastive loss, SIGReg, the pinball loss |
| `data.py` | the GiftEvalPretrain stream and the synthetic rows of a step |
| `train_head.py` | the forecast heads on a frozen backbone |
| `score.py` | the GIFT-Eval scores |

On the branch `experiments`, the folders `experiments/`, `reports/`, `scripts/` and `docs/` hold the
records of the paper runs and their tools. Those runs used the old code, whose last version is commit
`ea755fc5`. Their scripts and their texts name the files and the flags of that code.

## Package age rule

Do not install a PyPI, npm, Cargo or Go package version that is less than 7 days old. A new release can contain malware.
Use this limit for each installation: `--uploaded-prior-to=P7D` with pip 26.1 or later, `exclude-newer = "7 days"` with uv, and `min-release-age=7` with npm 11.10 or later.
Stable Cargo and Go have no such setting. For each new or updated crate or Go module, the author checks its release date, and the reviewer refuses a version that is less than 7 days old.

## Install

```bash
pip install --uploaded-prior-to=P7D torch numpy pandas scipy pyarrow huggingface_hub gluonts
export HF_TOKEN=<a read token of Hugging Face>   # the stream reads Salesforce/GiftEvalPretrain
```

## Train a backbone

`python3 train.py` trains the default recipe: our model (width 320, 6 encoder and 6 forecaster
layers) on the Timestral data mix, 166,000 steps at batch 256. A step holds 204 real rows, 26
composite rows and 26 crossfade rows.

| Model | Command |
|---|---|
| The default | `python3 train.py` |
| Our model of the paper (dark green) | `python3 train.py --mix paper` |
| The single contrastive loss, τ = 0.3 | `python3 train.py --loss contrastive` (the paper run: add `--mix paper`) |
| The Moirai-style baseline | `python3 train.py --loss values` (the paper run: add `--mix paper`) |
| A second seed | `--seed 20260521` |

The ablations of the paper: dark green and one change.

| Row | Change | Flags |
|---|---|---|
| 1 | no synthetic series | `--mix paper --arma-ratio 0` |
| 2 | no crossfade series | `--mix paper --triplets 0` |
| 3 | no mixup | `--mix paper --mixup-p 0` |
| 4 | instance normalisation | `--mix paper --norm instance` |
| 5 | no time-scale embedding | `--mix paper --time-scale-embedding zero` |
| 6 | the TimesFM patch embedding | `--mix paper --patch-embedding timesfm` |
| 7 | no latent sphere | `--mix paper --latent-sphere false` |
| 8 | no convolution | `--mix paper --conv-kernel 0` |
| 9 | no DropKey | `--mix paper --dropkey 0` |
| 10 | no dropout | `--mix paper --dropout 0` |
| 11 | no EMA teacher | `--mix paper --ema-tau 0` |
| 12 | no SIGReg on e | `--mix paper --sigreg-e 0` |
| 13 | no SIGReg on h | `--mix paper --sigreg-h 0` |
| 14 | no L_rep | `--mix paper --rep-weight 0` |
| 15 | L_align at distance 1 only | `--mix paper --horizons 1` |
| 16 | no EMA teacher and no L_rep | `--mix paper --ema-tau 0 --rep-weight 0` |
| 17 | no SIGReg | `--mix paper --sigreg-e 0 --sigreg-h 0` |

### The data mix

| `--mix` | The rows of a step |
|---|---|
| `timestral` (default) | real rows, then forked ARMA rows (`--arma-ratio`, 0), composite rows (`--composite-ratio`, 0.1) and crossfade rows (`--crossfade-ratio`, 0.1) that blend 2 rows of the step |
| `paper` | real rows, forked ARMA rows (`--arma-ratio`, 2/256) and crossfade triplets of real rows (`--triplets`, 1) |
| `real` | real rows only |

All our synthetic data: `--arma-ratio 0.1`. `--batch-size` counts every row of a step.

### The flags

| Flag | Default | Effect |
|---|---|---|
| `--steps` | 166000 | the length of the run. The EMA ramp and the cosine follow it |
| `--batch-size`, `--seed` | 256, 20260520 | |
| `--loss` | `align` | `align`: 10 × L_align + 0.1 × L_rep + SIGReg. `contrastive`: the single contrastive loss, τ = 0.3. `values`: the Moirai-style recipe (below) |
| `--width`, `--encoder-layers`, `--forecaster-layers`, `--heads` | 320, 6, 6, 8 | the model (`values`: 384, 3, 3) |
| `--patch-embedding`, `--norm`, `--time-scale-embedding`, `--latent-sphere` | `gru`, `ewma`, `learned`, `true` | |
| `--conv-kernel`, `--dropkey`, `--dropout` | 3, 0.7, 0.1 | |
| `--ema-tau` | 0.99995 | the EMA momentum, a linear ramp to 1. 0: the teacher copies the student |
| `--align-weight` | 10 (`align`), 0 (`contrastive`) | the weight of L_align at each horizon. Above 0 with `--loss contrastive`, the loss adds L_align |
| `--rep-weight` | 0.1 | the weight of L_rep (`--loss align` only) |
| `--sigreg-e`, `--sigreg-h` | 1, 1 | the weights of SIGReg on e and on h |
| `--negatives` | all 5 | the negative families to keep, a list of `channels` (the other channels of the row), `times` (the other times of the series), `series` (each time of the other series), `forecasts` (the next forecasts), `rows` (the other rows at the same time). L_rep reads the first 3 |
| `--horizons` | 4 | the patches ahead that the loss forecasts. 1: the next patch only |
| `--horizon-weights` | `equal` | `equal`: each horizon has the weight 1. `halving`: horizon i has the weight 1/2^i, from i = 0. L_rep and SIGReg have no horizon |
| `--channels` | 1 | the windows (channels) of a row. `--batch-size` counts rows |
| `--lr`, `--warmup`, `--schedule` | 1e-3, 10000, `constant` | `values`: `cosine` to 0 |
| `--run-name`, `--save-dir`, `--save-every`, `--save-at`, `--log-every`, `--resume` | | the run |

`--loss values` is the value-space baseline of the paper: 5 patch sizes (8 to 128) with a value head
each, the pinball loss at each rollout depth, fp32, no muP, a gradient clip of 1, and a guard that
drops the rows of a step with a NaN or a gradient norm spike. It has no teacher and no latent loss,
so it refuses `--ema-tau`, `--sigreg-e`, `--sigreg-h`, `--align-weight`, `--rep-weight`,
`--negatives` and `--horizon-weights`.

### Horizons, channels and the mix of terms

The first 2 rows are runs of the paper (ablation row 15, and the τ = 0.3 model). The other values
have no run of the paper. Each value has its proof of parity with the code of the paper runs (PR
#508), except a subset of `--negatives` (`tests/test_negatives.py` tests it).

| Run | Command |
|---|---|
| 1 horizon: the next patch only | `python3 train.py --horizons 1` |
| 4 horizons, the single contrastive loss of τ = 0.3 | `python3 train.py --loss contrastive` |
| 32 horizons at the weights 1/2^i | `python3 train.py --horizons 32 --horizon-weights halving` (also with `--loss contrastive`) |
| 4 channels in a row, with the channel negatives (64 rows: 256 windows a step, as the default) | `python3 train.py --channels 4 --batch-size 64` |
| L_align added to the single contrastive loss | `python3 train.py --loss contrastive --align-weight 10` |
| The contrastive loss without the negatives of the other rows | `python3 train.py --loss contrastive --negatives channels,times,series,forecasts` |

At 1 channel the family `channels` is empty.

### Saves and resume

A run writes `<run>_losses.csv`, `<run>_<k>k.pth` every `--save-every` steps and at `--save-at`
(250, 1,000 and 166,000 by default), and `<run>_final.pth`. Each save has its `_optimizer.pth`: the
optimizer, the step, the stream position and the generators. A stop on a NaN loss writes
`<run>_EMERGENCY_<step>.pth`.

`--steps` is the length of the full run: the cosine and the EMA ramp follow it. A run in parts keeps
the same flags and adds `--resume <run>_<k>k.pth`. The resumed run writes `<run>_r2_*`, and its stream
reads new windows from its position.

## Heads and scores

A head decodes the latents of a frozen backbone into 9 quantiles of the next 16 values. The paper
heads train for 30,000 steps at batch 256 on the real rows of GiftEvalPretrain.

| Head | Command |
|---|---|
| The attention head of the paper | `python3 train_head.py --backbone X.pth` |
| The head without attention (Appendix B) | `python3 train_head.py --backbone X.pth --head resblock` |
| The linear head (PR #487) | `python3 train_head.py --backbone X.pth --head linear` |

The head goes to `checkpoints/<backbone name>_<head>_final.pth`.

The scores need the GIFT-Eval data and library:

```bash
huggingface-cli download Salesforce/GiftEval --repo-type=dataset --local-dir <folder>
export GIFT_EVAL=<folder>               # or score.py --data <folder>
git clone https://github.com/SalesforceAIResearch/gift-eval && pip install --uploaded-prior-to=P7D -e gift-eval
```

| Model | Command |
|---|---|
| Our models (strategy B4) | `python3 score.py --backbone X.pth --head <head>_final.pth` |
| The Moirai-style model (A2V, its own value heads) | `python3 score.py --backbone M.pth` |

`score.py` writes `gift_eval_results/all_results.csv` (one row for each of the 97 configurations)
and `summary.txt` (GM-MASE and GM-CRPS, each divided by the seasonal naive of
`paper/data/gift_eval/seasonal_naive.csv`). After a stop, `--resume` keeps the rows of
`all_results.csv` and scores the other configurations.

## Tests

```bash
python3 -m pytest tests
```

The tests take about 30 s on a machine with a GPU. `tests/test_numbers.py` trains 3 steps of a small
model for each loss, then 3 steps of each head, on the CPU. It compares each value with stored numbers
of the code of the paper runs. `tests/test_negatives.py` checks a subset of `--negatives`.
`tests/test_speed.py` measures the steps per second of the default model on a GPU: it takes about
1,400 MiB of GPU memory for 3 s, and it does not run on a machine with no GPU.

## Code Exploration

Use `codegraph` to explore and read code, queryable from the CLI — see `codegraph --help`.

```
codegraph explore <query>      # symbols' source + call paths, one shot
codegraph node <symbol|file>   # one symbol's source + callers
codegraph callers/callees <symbol>
codegraph impact <symbol>      # blast radius (--depth)
codegraph query <search>       # symbol search (--kind, --json)
codegraph affected [files...]  # which tests a change touches
codegraph status               # incl. pending-sync check
```

## License

This code is provided for research purposes. While the code can be used freely, **citation is required** when using this work in academic publications or research.

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{cochoy2026dontforecastnoiselatentspace,
  title={Don't Forecast the Noise: Latent-Space Pretraining for Time-Series Foundation Models},
  author={Jeremy Sylvain Cochoy},
  year={2026},
  eprint={2611.41588},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2611.41588}
}
```

## Contact

For questions about this research code, please contact [jeremy dot cochoy at gmail dot com].
