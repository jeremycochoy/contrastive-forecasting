"""cf#513: the time of one training step with --dropout 0.1 (the dropout of the fused attention, compiled layers) and
the same step at --dropout 0, at the shapes of the dropout run of the L_align ablation: the FLAGS of [E+Lrep] (8 heads
of 32, width 256, window 32,768, patch 16, forecast blocks of up to 64 patches, --covariates), with fewer rows.

One arm for each process: the memory budget of the compile is a global setting of torch, and the first step of a
model compiles it. The step is that of train.main without the stream: one fixed batch of random walks, a quarter of the
rows with left padding (NaN), and pairs of a target row and a past covariate row. The step: the loss, the backward,
the AdamW step and the EMA of the teacher. After WARMUP steps (the compile), the time of each of STEPS steps with a
sync of the GPU. The result: one JSON line with the median step time and the peak memory.

    python3 bench_dropout_step.py --code <dir of train.py> --dropout 0.1 --batch 8 --out <file.jsonl>
"""
import argparse
import json
import statistics
import sys
import time

import torch

FLAGS = ("--arch timestral --query-tokens --rep-weight 1 --rep-positive constant --ema-schedule ramp --window 32768 "
         "--covariates --arma-ratio 0.03125 --composite-ratio 0.0625 --crossfade-ratio 0.078125 --mixup-p 0.3 --seed 1 "
         "--steps 80000 --lr 1e-3 --warmup 10000 --schedule linear --width 256 --heads 8 --patch 16 "
         "--forecast-block 64 --late-queries off --latent-sphere true").split()
WARMUP, STEPS = 6, 20


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--code", required=True, help="the directory of train.py")
    p.add_argument("--dropout", required=True)
    p.add_argument("--batch", type=int, default=8, help="the rows of a step (the run: 64)")
    p.add_argument("--out", required=True, help="the JSONL file of the results (appended)")
    p.add_argument("--label", default="", help="a label of the record")
    return p.parse_args(argv)


def fixed_batch(M, B, window, device):
    """(x [B, window, 1], ids [B], the M.Series): random walks, NaN left padding in rows 1, 5, ..., and pairs of a
    target row and a past covariate row in the first half of the rows."""
    g = torch.Generator().manual_seed(0)
    x = 10.0 + torch.cumsum(torch.randn(B, window, 1, generator=g), dim=1)
    for row in range(1, B, 4):
        x[row, :int(torch.randint(window // 8, window // 2, (), generator=g))] = float("nan")
    pairs = B // 4
    ids = torch.cat([torch.arange(pairs).repeat_interleave(2), torch.arange(pairs, pairs + B - 2 * pairs)])
    roles = torch.cat([torch.tensor([0, 1]).repeat(pairs), torch.zeros(B - 2 * pairs, dtype=torch.long)])
    return x.to(device), torch.zeros(B, dtype=torch.long, device=device), M.Series(ids, roles, device)


def main(argv=None):
    a = parse_args(argv)
    sys.path.insert(0, a.code)
    import loss as L
    import model as M
    import train
    args = train.parse_args(FLAGS + ["--batch-size", str(a.batch), "--dropout", a.dropout])
    L.KERNELS = args.kernels
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    model, opt = train.build(args, device)
    x, ids, series = fixed_batch(M, a.batch, args.window, device)
    times = []
    for step in range(WARMUP + STEPS):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.train()
        opt.zero_grad()
        loss, _, _ = train.latent_objective(model, x, ids, ids, None, None, args, series)
        loss.backward()
        opt.step()
        model.update_teacher(train.ema_tau_at(step + 1, args))
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        if step == WARMUP - 1:
            torch.cuda.reset_peak_memory_stats()
    record = {"label": a.label, "dropout": float(a.dropout), "batch": a.batch, "compile": args.compile,
              "fused": model.fused, "memory_budget": torch._functorch.config.activation_memory_budget,
              "step_ms_median": 1000 * statistics.median(times[WARMUP:]),
              "step_ms": [round(1000 * t, 2) for t in times[WARMUP:]], "loss": loss.item(),
              "peak_allocated_mib": torch.cuda.max_memory_allocated() // 2 ** 20,
              "peak_reserved_mib": torch.cuda.max_memory_reserved() // 2 ** 20,
              "gpu": torch.cuda.get_device_name(), "time": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
    with open(a.out, "a") as f:
        f.write(json.dumps(record) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k != "step_ms"}), flush=True)


if __name__ == "__main__":
    main()
