"""The latents of the windows of issue #525 for the 5 models (samples.py, models.py).

    python3 extract.py --out <folder> [--configs <regex>] [--rows 256] [--device cuda] [--batch 16] [--rep-step 80k]

The folder gets labels.csv (one line for each window), <model>.npy (the states [windows, states, width], float32, in
the order of labels.csv) and meta.json (the saves and the SHA-256 of their files, the names of the states of each model
and the name of its latent, the values of the proofs, the samples, the time and the peak GPU memory). The folder must be
new: latents.save_latents writes it in one step at the end, thus it never mixes 2 runs. Before the first configuration,
the proofs of timestral_states (models.check_timestral) on each Timestral model go to the log, and a failed proof stops
the run.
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
    """{model: {proof: value}}: models.check_timestral on each Timestral model, each value in the log. Stop when a proof
    fails (models.failed_proofs)."""
    out = {}
    for name in models.TIMESTRAL_RUNS:
        out[name] = models.check_timestral(loaded[name][0], torch.from_numpy(windows).to(device))
        for proof, value in out[name].items():
            print(f"check of the states of {name}: {proof} {value:.2e}", flush=True)
        failed = models.failed_proofs(out[name])
        if failed:
            raise SystemExit(f"the states of {name} fail the proofs {failed} (bounds: models.PROOFS, CHECK_LIMIT "
                             f"{models.CHECK_LIMIT}, CHANGE_FLOOR {models.CHANGE_FLOOR})")
    return out


def meta(args, started, device, arrays, proofs):
    """The provenance of the latents: the saves and the SHA-256 of their files, the names of the states of each model
    and the name of its latent (models.state_names), the values of the proofs, the samples, the code, the time and the
    peak GPU memory."""
    commit = subprocess.run(["git", "-C", str(models.ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    saves = {name: str(models.cf_save(name, args.rep_step)) for name in models.CF_RUNS}
    saves.update({name: str(folder) for name, folder in models.TIMESTRAL_RUNS.items()})
    sha256 = {name: {path.name: latents.file_sha256(path) for path in models.save_files(name, args.rep_step)}
              for name in models.MODELS}
    names = {name: models.state_names(name, arrays[models.FILES[name]].shape[1]) for name in models.MODELS}
    peak = torch.cuda.max_memory_allocated(device) / 2 ** 20 if device.type == "cuda" else None
    return {"saves": saves, "sha256": sha256, "models": list(models.MODELS),
            "states": {name: states for name, (states, _) in names.items()},
            "latent": {name: latent for name, (_, latent) in names.items()}, "proofs": proofs, "window": models.WINDOW,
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
            proofs = check(loaded, windows[:2], device)
        for name, (model, function) in loaded.items():
            states[name].append(states_of(model, function, windows, freq, device, args.batch))
        labels += rows
        print(f"{rows[0]['config']:<45} {len(rows):4d} windows ({time.time() - started:.0f} s)", flush=True)
    arrays = {models.FILES[name]: np.concatenate(parts) for name, parts in states.items()}
    latents.save_latents(out_dir, arrays, pd.DataFrame(labels), meta(args, started, device, arrays, proofs))
    print(f"{len(labels)} windows in {time.time() - started:.0f} s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
