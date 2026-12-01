# Claude Code Instructions

## Remote Server
- **Elisa**: `jupyter@elisa`, workdir: `~/workspaces/contrastive-forecasting/`
- Two RTX 4090 GPUs (24GB each). Pick the most free GPU at runtime.

## Checkpoint Safety Rules
1. A run writes `<run>_<N>k.pth` and `<run>_final.pth` in `--save-dir` (default `checkpoints/`), each with its `_optimizer.pth`. After a long run, copy `<run>_final.pth` and its `_optimizer.pth` to a permanent place. The code writes no `_best.pth`.
2. A run never writes over the files of an earlier run: a name that is taken becomes `<run>_r2`, then `<run>_r3`. Give each run its own `--run-name`.
3. To continue a run, keep the same flags and add `--resume <run>_<N>k.pth`. The file `<run>_<N>k_optimizer.pth` must be next to it.

## Git Workflow
- `master`: base code
- `experiments`: main working branch (merged results)
- Feature branches from `experiments` for new experiment sets
- Always create PR, review, then merge
- The training code comes from `experiments`: a fix goes to `experiments` first, then a PR copies it to `master`
