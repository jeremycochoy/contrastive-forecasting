# Claude Code Instructions

## Remote Server
- **Elisa**: `jupyter@elisa`, workdir: `~/workspaces/contrastive-forecasting/`
- Two RTX 4090 GPUs (24GB each). Pick the most free GPU at runtime.

## Checkpoint Safety Rules
1. **After any long training run completes**, immediately copy the final checkpoint (`<run>_final.pth`) to a clearly named permanent file (e.g., `20L_H1024_2M_final.pth`). Never rely on periodic saves as the only copy.
2. **Never reuse the save path (`--save-dir` and `--run-name`) when resuming training.** Always use a new, distinct path. The code has `run_name()` to catch conflicts (it adds `_r2`), but don't rely on it alone — be explicit.
3. **Before launching a continuation run**, verify the save path doesn't overlap with any existing checkpoint or its companion `_optimizer.pth`.

## Git Workflow
- `master`: base code
- `experiments`: main working branch (merged results)
- Feature branches from `experiments` for new experiment sets
- Always create PR, review, then merge
