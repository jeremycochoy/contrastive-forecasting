# Contrastive Forecasting

A contrastive learning approach to time series representation learning. Trains a transformer-based model to produce latent embeddings that distinguish future from past, then validates these representations by recovering the generative parameters (ARMA coefficients) from frozen embeddings.

## Package age rule

Do not install a PyPI, npm, Cargo or Go package version that is less than 7 days old. A new release can contain malware.
Use this limit for each installation: `--uploaded-prior-to=P7D` with pip 26.1 or later, `exclude-newer = "7 days"` with uv, and `min-release-age=7` with npm 11.10 or later.
Stable Cargo and Go have no such setting. For each new or updated crate or Go module, the author checks its release date, and the reviewer refuses a version that is less than 7 days old.

## Quick Start

Two example notebooks in [`examples/`](examples/):

| Notebook | Description |
|----------|-------------|
| [`train_contrastive.ipynb`](examples/train_contrastive.ipynb) | Train the contrastive backbone from scratch (~10 min demo) |
| [`parameter_recovery.ipynb`](examples/parameter_recovery.ipynb) | Load a trained backbone and recover ARMA coefficients |

## Repository Structure

```
src/                     Core library
  arma.py                  ARMA process generation
  blocks.py                Transformer blocks (causal attention + depthwise conv)
  encoders.py              Patch encoders (MLP, GRU, Conv, etc.)
  models.py                ConfigurableModel (best architecture)
  recovery.py              Recovery head definitions and factory
  network.py               SimpleModel (original architecture)
  loss.py                  Contrastive loss functions
  checkpoint.py            Checkpoint save/load with optimizer state

scripts/                 Training scripts (best architecture, ready to use)
  train.py                 Contrastive backbone training
  recover.py               Parameter recovery head training

examples/                Getting-started notebooks
tests/                   Unit tests
experiments/             Experiment logs and reports
  2026-04-12_contrastive-arma/  Full architecture search (Mar--Apr 2026)
    report/                  Technical report, tables, figures
    scripts/                 Experiment run scripts (all phases)
    notebooks/               Experiment-specific notebooks
    train_*.py               Original training scripts (frozen)
```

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

## Model Architecture

The best configuration found through architecture search:

- **Encoder**: Bidirectional GRU (reads each 32-step patch as a sequence)
- **Backbone**: 12-layer causal transformer, H=1024, 8 heads, FFN 4x, GELU, depthwise conv k=3
- **Parameters**: 153.8M
- **Key metric**: FF-FP gap = 0.203 at 2M steps (93% higher than MLP encoder baseline)
- **Recovery**: 6.96x improvement over zero-baseline on 4 AR + 4 MA coefficient prediction

See [`experiments/2026-04-12_contrastive-arma/contrastive-arma.md`](experiments/2026-04-12_contrastive-arma/contrastive-arma.md) for the full optimization story.

## Training Data

Pretraining uses a mix of real-world and synthetic time series,
prepared by the `training_data_prep` pipeline in the
[`rnd`](https://github.com/jeremycochoy/rnd) repository.

The Wikimedia pageview component is published on HuggingFace:

> **[`jeremycochoy/wikimedia-pageview-timeseries`](https://huggingface.co/datasets/jeremycochoy/wikimedia-pageview-timeseries)**

Five subsets derived from [Wikimedia pageview dumps](https://dumps.wikimedia.org/other/pageview_complete/)
(Dec 2011 -- Oct 2016, CC0 license):

| Subset | Series | Description |
|---|---|---|
| `wiki_hourly` | 3.7M | Hourly pageview counts |
| `wiki_daily` | 2.0M | Daily aggregated counts |
| `wiki_stl_residual` | 531K | STL decomposition -- residual |
| `wiki_stl_seasonal` | 372K | STL decomposition -- seasonal |
| `wiki_stl_trend` | 159K | STL decomposition -- trend |

Each series is a `float32[1025]` window (1024 input + 1 target).
Total ~6.8M series, ~9 GB.

The full pretraining mix also includes
[GiftEvalPretrain](https://huggingface.co/datasets/Salesforce/GiftEvalPretrain)
and synthetic ARMA/trend/sinusoid series. The `training_data_prep`
README gives the mix ratios and the pipeline details.

## Training

```bash
# Train contrastive backbone (GPU recommended)
python scripts/train.py --device cuda --total-steps 500000 --save-path model.pth

# Train recovery head on frozen backbone
python scripts/recover.py --device cuda --model-path model.pth --epochs 20000
```

### Objective flags

- [`docs/train_rollout_depth.md`](docs/train_rollout_depth.md) —
  `--train-rollout-depth K`, which trains the forecaster composed with itself
  `K` more times instead of one step only.
- [`docs/rep_loss_weight_schedule.md`](docs/rep_loss_weight_schedule.md) —
  `--rep-loss-weight-end`, which decays the weight on `L_rep` over a ramp,
  and the four per-term columns of `<run>_losses.csv`.
- [`docs/model_spec_flags.md`](docs/model_spec_flags.md) — the mean/std
  scaling, the patch sizes and the row drop of the Moirai copy on the
  contrastive objective (#412), and the head bank that scores it.
- [`docs/mup.md`](docs/mup.md) — `--mup-base-d-model`, which tunes the
  learning rate at a small width and keeps it at a larger width (muP).
- [`docs/sigreg.md`](docs/sigreg.md) — the integration window of SIGReg,
  `W = 6/σ` since the window fix, `--sigreg-legacy-window`, which restores
  the old window to reproduce an older run, and `--sigreg-forecast`, which
  adds SIGReg on the forecaster output.
- [`docs/joint_teacher_loss.md`](docs/joint_teacher_loss.md) —
  `--loss-shape cosine_similarity_batch_joint_teacher`, which replaces
  `L_align` and `L_rep` with one InfoNCE fraction for each rollout depth.
  Every h key and target of the fraction comes from the EMA teacher.
- [`docs/paper_ablation_flags.md`](docs/paper_ablation_flags.md) — the
  flags of the paper ablations (#482): `--dropout`,
  `--zero-time-scale-embedding`, `--encoder-type timesfm`,
  `--meanstd-no-leak` and `--ema-tau 0`. The score code reads the patch
  encoder and the convolution of a backbone from its checkpoint.

### Data flags

- [`docs/data_mix_flags.md`](docs/data_mix_flags.md) —
  `--crossfade-parents all`, the data mix of the Timestral composite run
  (#489): real rows, composite rows, and crossfade rows that blend both.
- [`docs/model_spec_flags.md`](docs/model_spec_flags.md) — `--batch-size`,
  which counts every row of a step, and `--crossfade-triplets-on-top`.

### Head flags

- [`docs/residual_block_head.md`](docs/residual_block_head.md):
  `--head-arch resblock`, a head that reads one forecast latent, and the
  flags that train several heads on one backbone pass.

### Evaluation flags

- [`docs/forecast_batch_size.md`](docs/forecast_batch_size.md):
  `--forecast-batch-size N` of the GIFT-Eval script, which forecasts the
  windows of a config `N` at a time under strategy B4, with the same
  numbers as one window at a time.

### How large is the model?

`scripts/model_size.py` counts the backbone, at one shape or at many. Use it
to compare this project against a published model, and to find the width that
gives a target count.

```bash
# the count of one shape
python3 scripts/model_size.py --d-model 384 --num-layers 3 --num-encoder-layers 3

# a table of widths, with a mark on the row nearest to 11.4M parameters
python3 scripts/model_size.py --d-model-list 64,256,320,384 --target 11400000

# a checkpoint on disk
python3 scripts/model_size.py --checkpoint model.pth
```

One model gives three different counts, and only the first compares to a
published model: the trainable parameters, the frozen EMA teacher beside them,
and the sum over the checkpoint. The sum is the largest of the three, because
the patch encoder is in the checkpoint under two names. `src/model_size.py`
gives the numbers and the reason.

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
