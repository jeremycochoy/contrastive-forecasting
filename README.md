# Contrastive Forecasting

This code trains the models of the paper *Contrastive Forecasting*. A small transformer reads a time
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
| `gift_eval.py` | the GIFT-Eval scores |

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
| 15 | L_align at distance 1 only | `--mix paper --rollout-depth 0` |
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
| `--sigreg-e`, `--sigreg-h`, `--rep-weight`, `--rollout-depth` | 1, 1, 0.1, 3 | |
| `--lr`, `--warmup`, `--schedule` | 1e-3, 10000, `constant` | `values`: `cosine` to 0 |
| `--run-name`, `--save-dir`, `--save-every`, `--save-at`, `--log-every`, `--resume` | | the run |

`--loss values` is the value-space baseline of the paper: 5 patch sizes (8 to 128) with a value head
each, the pinball loss at each rollout depth, fp32, no muP, a gradient clip of 1, and a guard that
drops the rows of a step with a NaN or a gradient norm spike.

### Saves and resume

A run writes `<run>_losses.csv`, `<run>_<k>k.pth` every `--save-every` steps and at `--save-at`
(250, 1,000 and 166,000 by default), and `<run>_final.pth`. Each save has its `_optimizer.pth`: the
optimizer, the step, the stream position and the generators. A stop on a NaN loss writes
`<run>_EMERGENCY_<step>.pth`.

`--steps` is the length of the full run: the cosine and the EMA ramp follow it. A run in parts keeps
the same flags and adds `--resume <run>_<k>k.pth`. The resumed run writes `<run>_r2_*`, and its stream
reads new windows from its position.

## Heads and scores

(from the helper)

## Tests

```bash
CUDA_VISIBLE_DEVICES= python3 -m pytest tests
```

`tests/test_numbers.py` trains a few steps of a small model and compares each value with stored
numbers. `tests/test_speed.py` measures the steps per second on a GPU.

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
@software{contrastive_forecasting,
  title={Contrastive Forecasting: A Contrastive Learning Approach to Time Series Forecasting},
  author={Jeremy Cochoy},
  year={2025},
  url={https://github.com/jeremycochoy/contrastive-forecasting},
  note={Research code for contrastive learning in time series forecasting}
}
```

## Contact

For questions about this research code, please contact [jeremy dot cochoy at gmail dot com].
