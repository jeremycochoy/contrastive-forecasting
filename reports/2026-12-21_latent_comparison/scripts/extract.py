"""The latents of the windows of issue #525 for the 5 models (samples.py, models.py).

    python3 extract.py --out <folder> [--configs <regex>] [--rows 256] [--device cuda] [--batch 16] [--rep-step 80k]

The folder gets labels.csv (one line for each window), <model>.npy (the states [windows, layers, width], float32, in
the order of labels.csv) and meta.json (the saves and the SHA-256 of their files, the samples, the time and the peak GPU
memory). The folder must be new: latents.save_latents writes it in one step at the end, thus it never mixes 2 runs.
Before the first configuration, 2 proofs of timestral_states (models.check_timestral) on each Timestral model stop the
run on a relative difference over CHECK_LIMIT.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import models  # noqa: E402
import samples  # noqa: E402
import latents  # noqa: E402  (models.py puts the repository on the path)
import score  # noqa: E402

CHECK_LIMIT = 1e-4


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", required=True, help="a new folder for the latents (outside git)")
    p.add_argument("--configs", help="a regular expression: only the configurations <dataset>/<term> that it finds")
    p.add_argument("--rows", type=int, default=samples.ROWS, help="the most rows of a configuration")
    p.add_argument("--seed", type=int, default=samples.SEED, help="the seed of the draw of the rows")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=16, help="the windows of one pass")
    p.add_argument("--rep-step", default="80k", help="the step of the save of L_align + L_rep (60k for a test)")
    return p.parse_args(argv)


def states_of(model, states, windows, freq, device, batch):
    """[m, layers, width] float32: the states of the windows [m, T], ``batch`` windows at a time."""
    out = []
    for start in range(0, len(windows), batch):
        out.append(states(model, torch.from_numpy(windows[start:start + batch]).to(device), freq).cpu())
    return torch.cat(out).numpy()


def check(loaded, windows, device):
    """Stop when a proof of timestral_states (models.check_timestral) gives a difference over CHECK_LIMIT."""
    for name in models.TIMESTRAL_RUNS:
        diff = models.check_timestral(loaded[name][0], torch.from_numpy(windows).to(device))
        print(f"check of the states of {name}: largest relative difference {diff:.2e}", flush=True)
        if not diff <= CHECK_LIMIT:
            raise SystemExit(f"the states of {name} fail their check: {diff:.2e} > {CHECK_LIMIT}")


def meta(args, started, device):
    """The provenance of the latents: the saves and the SHA-256 of their files, the samples, the code, the time and the
    peak GPU memory."""
    commit = subprocess.run(["git", "-C", str(models.ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    saves = {name: str(models.cf_save(name, args.rep_step)) for name in models.CF_RUNS}
    saves.update({name: str(folder) for name, folder in models.TIMESTRAL_RUNS.items()})
    sha256 = {name: {path.name: latents.file_sha256(path) for path in models.save_files(name, args.rep_step)}
              for name in models.MODELS}
    peak = torch.cuda.max_memory_allocated(device) / 2 ** 20 if device.type == "cuda" else None
    return {"saves": saves, "sha256": sha256, "models": list(models.MODELS), "window": models.WINDOW,
            "rows": args.rows, "seed": args.seed, "configs": args.configs, "code": commit.stdout.strip(),
            "device": str(device), "batch": args.batch, "seconds": round(time.time() - started), "peak_gpu_mib": peak}


def main(argv=None):
    args = parse_args(argv)
    samples.gift_eval_ready()
    started, device, out_dir = time.time(), torch.device(args.device), Path(args.out)
    if out_dir.exists():
        raise SystemExit(f"{out_dir} exists: give a new folder")
    loaded, keys_domains = models.load_models(device, args.rep_step), samples.domains()
    states, labels = {name: [] for name in models.MODELS}, []
    for i, (dataset_name, term) in enumerate(score.configs(args.configs)):
        windows, rows, freq = samples.config_windows(dataset_name, term, models.WINDOW, keys_domains, args.rows,
                                                     args.seed)
        if i == 0:
            check(loaded, windows[:2], device)
        for name, (model, function) in loaded.items():
            states[name].append(states_of(model, function, windows, freq, device, args.batch))
        labels += rows
        print(f"{rows[0]['config']:<45} {len(rows):4d} windows ({time.time() - started:.0f} s)", flush=True)
    arrays = {models.FILES[name]: np.concatenate(parts) for name, parts in states.items()}
    latents.save_latents(out_dir, arrays, pd.DataFrame(labels), meta(args, started, device))
    print(f"{len(labels)} windows in {time.time() - started:.0f} s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
