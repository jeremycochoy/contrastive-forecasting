"""The multivariate mask of the head speed round (cf#513, round 2: the audit of Sol), on the CPU. The fused passes run
in the interpreter of Triton.
- dump: with the code of a folder, the tensors of the masks of a training, of a training step (fused and torch), of the
  frozen passes of a head, and of B4 (univariate and multivariate) with the fused kernels. It prints the relative L2
  error of each row of the multivariate B4, fused against torch, with and without the query tokens.
- compare: the tensors of 2 dumps that are not the same, bit for bit.
    TRITON_INTERPRET=1 CUDA_VISIBLE_DEVICES= python3 mask_check.py dump <code folder> <out.pt>
    python3 mask_check.py compare <old.pt> <new.pt>
"""
import sys

import torch

STEP = ["--arch", "timestral", "--width", "64", "--heads", "2", "--encoder-layers", "2", "--forecaster-layers", "2",
        "--window", "512", "--batch-size", "5", "--compile", "false", "--device", "cpu"]
FLAGS = {"covariates": ["--query-tokens", "--covariates", "--rep-weight", "1", "--rep-positive", "constant"],
         "contrastive": ["--query-tokens", "--loss", "contrastive", "--forecast-negatives", "matched",
                         "--representation-pair", "false", "--tau", "2.5"],
         "no query tokens": ["--horizons", "3"]}


def rows(M):
    """(x [5, 512, 1], the M.Series of the rows), as frozen_rows of tests/test_kernels.py: row 1 is a past covariate of
    row 0, rows 1 and 2 have left padding, row 4 is padding only."""
    x = 10.0 + torch.cumsum(torch.randn(5, 512, 1, generator=torch.Generator().manual_seed(0)), dim=1)
    x[1, :70], x[2, :300], x[4] = 0.0, 0.0, 0.0
    return x, M.Series(torch.tensor([0, 0, 1, 2, -1]), torch.tensor([0, 1, 0, 0, 0]), "cpu")


def frozen(M, query_tokens):
    """The backbone of frozen_backbone of tests/test_kernels.py, in eval mode."""
    torch.manual_seed(6)
    backbone = M.build_backbone(arch="timestral", width=64, heads=1, encoder_layers=2, forecaster_layers=2,
                                query_tokens=query_tokens, block_size=8, window=32, dtype="fp32")
    if query_tokens:
        with torch.no_grad():
            backbone.transformer.forecast_query.normal_()
    return backbone.eval()


def mask_tensors(TB, out):
    """The Intervals and the lag masks of the masks of a training (the keys from the first real patch on)."""
    for seed in range(20):
        g = torch.Generator().manual_seed(seed)
        N, T = 9, int(torch.randint(5, 70, (1,), generator=g))
        pad = torch.arange(T)[None] < torch.randint(0, T + 1, (N, 1), generator=g)
        pad[0], pad[-1] = False, True
        valid = TB.key_validity(pad)
        anchor, active = TB.sample_blocks(TB.first_real(pad) + 1, T, int(torch.randint(1, 9, (1,), generator=g)), g)
        if seed % 2:
            active = TB.reading_queries(anchor, active, valid)
        for name, iv, n_ctx in (("ctx", TB.intervals(valid), None), ("dhf", TB.intervals(valid, anchor, active), T),
                                ("forecast", TB.forecast_intervals(valid, 1 + seed % 8), T)):
            for field in ("start", "first", "c_end", "reach"):
                out[f"mask {seed} {name} {field}"] = getattr(iv, field)
            for lag in (1, 2):
                out[f"mask {seed} {name} lag {lag}"] = TB.lag_mask(iv, n_ctx, lag)


def step_tensors(M, L, kernels, train, out):
    """The loss and the gradients of one training step with --kernels fused and torch (float32), as
    test_a_training_step_with_the_fused_kernels."""
    kernels.SERIES_DTYPE = torch.float32
    x, series = rows(M)
    ids = torch.zeros(5, dtype=torch.long)
    for key, flags in FLAGS.items():
        for mode in ("torch", "fused"):
            args = train.parse_args(STEP + flags + ["--kernels", mode])
            args.precision, L.KERNELS = "fp32", mode
            torch.manual_seed(0)
            model, _ = train.build(args, torch.device("cpu"))
            torch.manual_seed(1)
            loss, _, _ = train.latent_objective(model.train(), x, ids, ids, None, None, args,
                                                series if args.covariates else None)
            loss.backward()
            out[f"step {key} {mode} loss"] = loss.detach()
            out[f"step {key} {mode} gradient"] = torch.cat([p.grad.flatten() for p in model.parameters()
                                                            if p.grad is not None])


def frozen_tensors(M, TB, score, train_head, out):
    """The latents and the query tokens of a head step, then B4 with and without the series, with the fused kernels."""
    backbone, (x, series) = frozen(M, True), rows(M)
    M.fuse_frozen(backbone, "cpu")
    assert backbone.fused
    ids = torch.zeros(5, dtype=torch.long)
    head = train_head.make_head("resblock", 64, TB.QUANTILES).eval()
    x_norm, keep = train_head.normalise(backbone, x)
    pad = M.patch_padding(backbone.rev_norm.pad_mask, train_head.P)
    torch.manual_seed(7)
    _, h = train_head.frozen_latents(backbone, x_norm, ids, ids, 128, backbone.rev_norm.pad_mask, series)
    out["head h"], out["head q"] = h, train_head.query_pass(backbone, h, pad, x, x_norm, keep, None, series)[0][0]
    forecaster = score.Forecaster(backbone, head, 320, "H", torch.device("cpu"))
    out["b4 univariate"] = torch.from_numpy(forecaster.b4(x))
    out["b4 multivariate"] = torch.from_numpy(forecaster.b4(x, series))


def rel(a, b):
    return float((a - b).norm() / b.norm())


def row_errors(M, TB, score, train_head):
    """The relative L2 error of each row of the multivariate B4 (320 values: 3 blocks, or 20 passes with no query
    tokens), fused against torch, and that of the first 128 values (the first block)."""
    for query_tokens in (True, False):
        backbone, (x, series) = frozen(M, query_tokens), rows(M)
        head = train_head.make_head("resblock", 64, TB.QUANTILES).eval()
        out = []
        for fused in (False, True):
            backbone.fused = False
            if fused:
                M.fuse_frozen(backbone, "cpu")
            out.append(torch.from_numpy(score.Forecaster(backbone, head, 320, "H", torch.device("cpu")).b4(x, series)))
        print(f"query tokens {query_tokens}: rows 0 to 4 "
              f"{' '.join(f'{rel(out[1][r], out[0][r]):.1e}' for r in range(5))}, the first 128 values "
              f"{' '.join(f'{rel(out[1][r, :, :128], out[0][r, :, :128]):.1e}' for r in range(5))}")


def dump(folder, path):
    sys.path.insert(0, folder)
    import kernels, loss as L, model as M, score, train, train_head, timestral_blocks as TB  # noqa: E401
    out = {}
    mask_tensors(TB, out)
    step_tensors(M, L, kernels, train, out)
    frozen_tensors(M, TB, score, train_head, out)
    torch.save(out, path)
    row_errors(M, TB, score, train_head)


def compare(old_path, new_path):
    old, new = torch.load(old_path), torch.load(new_path)
    assert old.keys() == new.keys()
    differ = [k for k in old if not (old[k].dtype == new[k].dtype and torch.equal(old[k], new[k]))]
    print(f"the same tensors, bit for bit: {len(old) - len(differ)} of {len(old)}. Not the same: {differ}")


if __name__ == "__main__":
    if sys.argv[1] == "dump":
        dump(*sys.argv[2:4])
    else:
        compare(*sys.argv[2:4])
