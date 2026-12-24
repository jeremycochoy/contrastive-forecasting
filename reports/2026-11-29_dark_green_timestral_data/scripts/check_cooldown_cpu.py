"""Check the cooldown script of #489 on the CPU, from a save at 125k (no Hub read, no GPU).

1. The run script of the training makes a save and its optimizer file: 1 step at batch 16, on the
   corpus of the #419 tests (cpu_check.py of #482).
2. The optimizer file gets the step and the row count of the real save at 125k. The pair goes to
   init/ of the cooldown, under the names that ``s3_box_copy.py init`` gives.
3. The run script of the cooldown runs 3 steps: its dry run (the command that the box runs) with the
   CPU changes of cpu_check.py. It must resume at the step 125,000, read the new positions of
   the stream and of the synthetic rows, and set the rate
   1e-3 x 0.5^((step - 125000) / 4114).

Usage: python3 check_cooldown_cpu.py --run-code <code folder> --box-train <folder> --out <folder>
"""
import argparse
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
RUN = "g166b_w320e6f6_timestral_mix"
COOLDOWN = RUN + "_cd125to1em6"
BATCH, STEPS, START, REAL_ROWS = 16, 3, 125_000, 204


def load_cpu_check():
    path = HERE.parents[1] / "2026-11-27_paper_ablations" / "scripts" / "cpu_check.py"
    spec = importlib.util.spec_from_file_location("cpu_check_482", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CC = load_cpu_check()


def run(script, code, folder, corpus, **flags):
    """The trainer command of a run script on the CPU, with the flags. Returns its log."""
    envs, trainer, argv = CC.dry_run(script, code, folder)
    root, index = corpus
    argv = CC.with_flags(argv, dict(CC.CPU, **{
        "--batch-size": str(BATCH), "--save-every": "1", "--gift-pretrain-root": str(root),
        "--gift-pretrain-index": str(index)}, **flags))
    envs.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=CC.THREADS, MKL_NUM_THREADS=CC.THREADS,
                OPENBLAS_NUM_THREADS=CC.THREADS)
    out = subprocess.run(["python3", "-u", trainer] + argv, capture_output=True, text=True,
                         env=dict(os.environ, **envs), timeout=7200)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]
    return out.stdout


def make_init(train, cooldown):
    """The pair of the training run, as a save at 125k in init/ of the cooldown."""
    init = cooldown / "init"
    init.mkdir(parents=True)
    (train / "ckpt" / f"{RUN}_0k.pth").rename(init / f"{RUN}_125k.pth")
    state = torch.load(train / "ckpt" / f"{RUN}_0k_optimizer.pth", map_location="cpu",
                       weights_only=False)
    state.update(step=START, hf_rows_consumed=START * REAL_ROWS)
    torch.save(state, init / f"{RUN}_125k_optimizer.pth")


def rates(cooldown):
    """The base rates of the optimizer file of the last step: the rate of each parameter group
    divided by its muP factor."""
    state = torch.load(cooldown / "ckpt" / f"{COOLDOWN}_125k_optimizer.pth", map_location="cpu",
                       weights_only=False)
    groups = state["optimizer_state_dict"]["param_groups"]
    return state["step"], {round(g["lr"] / g.get("lr_mult", 1.0), 12) for g in groups}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run-code", type=Path, required=True)
    p.add_argument("--box-train", type=Path, required=True, help="the folder of make_runs.py")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    a.out.mkdir(parents=True)
    corpus, train, cooldown = CC.local_corpus(a.out), a.out / "train", a.out / "cooldown"
    run(a.box_train / RUN / f"run_{RUN}.sh", a.run_code, train, corpus,
        **{"--total-steps": "1", "--extra-save-steps": "166000"})
    make_init(train, cooldown)
    log = run(a.box_train / COOLDOWN / f"run_{COOLDOWN}.sh", a.run_code, cooldown, corpus,
              **{"--total-steps": str(START + STEPS)})
    for line in log.splitlines():
        if line.startswith(("Data:", "Resumed", "[ ")) or "[lr]" in line or "Restored" in line:
            print(line.replace(str(a.out) + "/", ""))
    step, got = rates(cooldown)
    want = round(1e-3 * 0.5 ** (STEPS / 4114), 12)
    print(f"step {step}: base rates {sorted(got)}, 1e-3 x 0.5^({STEPS}/4114) = {want}")
    ok = (step == START + STEPS and got == {want} and "at step 125000" in log
          and f"stream seed [20260520, {START * REAL_ROWS}]" in log
          and f"synthetic seed [20270520, {START * REAL_ROWS}]" in log)
    print("cooldown: " + ("the save, the rate and the positions are right" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
