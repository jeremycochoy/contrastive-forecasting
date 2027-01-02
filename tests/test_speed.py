"""The speed of the training step on a GPU, and the parts of the fast step of #513 (implement brief round 7).

test_speed stops only a large loss of speed of the default model. At 8 rows, most of the time of a step is its fixed
cost: the calls of the model, of the loss and of the stream. Thus one bound holds on each recent GPU. The exact check
of a change is the comparison of 2 commits in turns (old, new, old, new) on the same GPU, at the batch of the run. The
test takes about 1,400 MiB of GPU memory for 3 s.

The parts of the fast step: a step waits for the GPU one time, after the backward, for one copy of the loss, the loss
terms and the count of the paper draw. The forward and the backward make no sync, and the random draws do not change.
A compiled layer changes the numbers less than the bf16 rounding, and a compiled head changes the loss and the gradients
by at most 2 times the difference of the eager head with TF32 and in float32 (the loss by 1e-6 more).
"""
import csv
import gc
import math
import re
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import data  # noqa: E402
import loss as L  # noqa: E402
import model as M  # noqa: E402
import timestral_blocks as TB  # noqa: E402
import train  # noqa: E402
import train_head  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
CORPUS = ["--data-root", str(DATA / "corpus"), "--data-index", str(DATA / "index.json.gz")]


def GPU(test):
    """The marks of a test that needs a GPU: it runs in a GPU worker of tests/conftest.py, and it skips with no
    GPU."""
    return pytest.mark.gpu(pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")(test))


# The code of #497 gives 5.6 to 6.5 steps/s on an RTX 4090 of elisa (2026-12-01, 5 runs, a job of
# another session on the GPU, a CPU load of 8 to 12 on 32 threads). The bound leaves room for a slower
# GPU and for a machine with more load.
MIN_STEPS_PER_S = 1.0
ATTEMPTS = 4
# The 4 groups of the tests that compile, in parallel GPU workers: a GPU sync waits 8 to 14 ms on a GPU with the jobs of
# other users, and the workers wait together. A group keeps the graphs of its layers in the cache of its worker, and
# each worker starts the compiler one time (about 2 s). After the start, a compiled step takes about 0.5 s of CPU time
# for each kind of pass (5 at 1 + 2 layers, with the query tokens), a compiled layer about 0.8 s and the compiled head
# 2.7 to 4.0 s (its dynamic shapes miss the cache of AOTAutograd). first: the groups start before the other groups of
# the file. The last test of a group is short: a worker takes its next group when it starts the last test of its group.
COMPILED = pytest.mark.group("compiled", first=True)
COMPILED_HEAD = pytest.mark.group("compiled-head", first=True)
COMPILED_DROPOUT = pytest.mark.group("compiled-dropout", first=True)
COMPILED_LAYER = pytest.mark.group("compiled-layer", first=True)


@GPU
@pytest.mark.group("default-model", large=True, first=True)   # first: no free blocks of other tests in the cache
def test_speed(tmp_path, capsys, monkeypatch):
    """The mean rate of the steps 4 to 6 of the default model (steps 1 to 3 hold the start of CUDA, the first
    allocations of the cache of torch and the state of AdamW). The other workers of the suite and the jobs of the host
    can make a measurement slow: a rate below the bound is measured again, ATTEMPTS times at most. Slow code gives a low
    rate each time. The stream fills a shuffle buffer of 8 windows before step 1, not 4,096, and the run writes no
    save: the final save comes after the rate of step 6."""
    monkeypatch.setattr(data, "SHUFFLE_WINDOWS", 8)
    monkeypatch.setattr(train, "save", lambda *args: None)
    rates = []
    while len(rates) < ATTEMPTS and max(rates, default=0) < MIN_STEPS_PER_S:
        train.main(["--steps", "6", "--batch-size", "8", "--log-every", "3", "--save-every", "1000", "--save-at", "",
                    "--save-dir", str(tmp_path / str(len(rates))), "--run-name", "t"] + CORPUS)
        rates.append(float(re.findall(r"([\d.]+) steps/s", capsys.readouterr().out)[-1]))
        gc.collect()   # the model of this measurement leaves the GPU before the next one
        torch.cuda.empty_cache()
    assert rates[-1] >= MIN_STEPS_PER_S, rates


SMALL = ["--arch", "timestral", "--query-tokens", "--width", "64", "--heads", "2", "--encoder-layers", "1",
         "--forecaster-layers", "2", "--window", "256", "--batch-size", "4"]
# The flags of the group compiled-dropout: 1 forecaster layer, thus 4 kinds of pass and 4 graphs, not 5. The step of the
# group compiled keeps 2 forecaster layers: there, a compiled layer runs after a compiled layer of the same stack.
DROPOUT = SMALL + ["--forecaster-layers", "1", "--dropout", "0.1"]


def batch(device, rows=4, window=256):
    """Random walks with left padding in rows 1 and 2: 37 and 130 NaN, the rules of Timestral of a model of train.py
    (#518)."""
    g = torch.Generator().manual_seed(0)
    x = 10.0 + torch.cumsum(torch.randn(rows, window, 1, generator=g), dim=1)
    x[1, :37] = math.nan
    x[2, :130] = math.nan
    return x.to(device), torch.zeros(rows, dtype=torch.long, device=device)


@torch.no_grad()   # no gradient checkpoint: with a GPU, the bf16 autocast of a layer starts CUDA in the checkpoint
def test_the_blocks_of_an_early_copy_are_those_of_the_padding():
    """tiled_queries with a HostCopy of the first real patches draws the blocks of tiled_queries without it."""
    args = train.parse_args(SMALL + ["--device", "cpu"])
    torch.manual_seed(0)
    model, _ = train.build(args, torch.device("cpu"))
    x, ids = batch("cpu")
    model.rev_norm(x)
    pad = M.patch_padding(model.rev_norm.pad_mask, model.W)[:, :, 0]
    h = torch.randn(4, pad.shape[1], 64)
    out = []
    for first in (None, M.HostCopy(TB.first_real(pad))):
        torch.manual_seed(1)
        out.append(model.tiled_queries(h, pad, first))
    for a, b in zip(*out):
        assert torch.equal(a, b)


def test_one_copy_gives_the_values_of_item():
    loss = torch.tensor(1.2345678, dtype=torch.float32)
    terms = {"l_rep": torch.tensor(0.1234567), "l_align": torch.tensor(3.3333333), "sigreg_e": torch.tensor(7e-5)}
    pad = torch.tensor([[False, False], [True, False], [False, False]])
    loss_val, values, clean = train.host_values(loss, terms, pad)
    assert loss_val == loss.item() and clean == 2
    assert values == {k: v.item() for k, v in terms.items()}


@pytest.fixture
def matmul_tf32():
    """Set torch.backends.cuda.matmul.allow_tf32 to its previous value after the test. From pytest 9.2, monkeypatch
    removes an attribute that is not in the __dict__ of its object, and torch.backends.cuda.matmul gives allow_tf32 by
    __getattr__: monkeypatch then gets an AttributeError."""
    tf32 = torch.backends.cuda.matmul.allow_tf32
    yield
    torch.backends.cuda.matmul.allow_tf32 = tf32


@pytest.fixture
def float32_products(matmul_tf32, monkeypatch):
    """The float32 products of train.py: train_head.main turns TF32 on for the rest of the process."""
    torch.backends.cuda.matmul.allow_tf32 = False
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)


def one_step(args, sync_check=False):
    """(loss, the gradients, the keys of the save, the names of the terms) of one step of a new model with fixed seeds.
    ``sync_check``: the step runs 2 times, the second time with an error at each sync (the first time compiles)."""
    torch.manual_seed(0)
    with torch.device("cuda"):   # the weights start on the GPU: no copy of each weight to a busy GPU
        model, _ = train.build(args, torch.device("cuda"))
    x, ids = batch("cuda")
    for check in (False, True) if sync_check else (False,):
        model.zero_grad(set_to_none=True)
        torch.manual_seed(1)
        torch.cuda.manual_seed_all(1)
        if check:
            torch.cuda.synchronize()
            torch.cuda.set_sync_debug_mode("error")
        try:
            loss, terms, _ = train.latent_objective(model.train(), train.sign_flip(x), ids, ids, None, None, args)
            loss.backward()
        finally:
            torch.cuda.set_sync_debug_mode("default")
    grads = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
    return loss.item(), grads, list(model.state_dict()), set(terms)


@GPU
@COMPILED
def test_the_compiled_step_waits_for_no_sync_and_changes_the_numbers_less_than_bf16(float32_products, monkeypatch):
    """One step with the compiled layers and the fused kernels makes no sync in its forward and its backward. Against
    the same step with the eager layers, the loss and the gradients differ less than the step in bf16 and the step in
    float32 differ. The save keeps its keys."""
    monkeypatch.setattr(L, "KERNELS", "fused")
    out = {"compiled": one_step(train.parse_args(SMALL + ["--compile", "true"]), sync_check=True),
           "eager": one_step(train.parse_args(SMALL + ["--compile", "false"]))}
    fp32 = train.parse_args(SMALL + ["--compile", "false"])
    fp32.precision = "fp32"
    out["fp32"] = one_step(fp32)
    rel = lambda a, b: float((out[a][1] - out[b][1]).norm() / out[b][1].norm())
    assert abs(out["compiled"][0] - out["eager"][0]) <= 1e-4 * abs(out["eager"][0])
    assert rel("compiled", "eager") <= 2 * rel("eager", "fp32")
    assert out["compiled"][2] == out["eager"][2]
    assert out["compiled"][3] == {"l_rep", "l_align", "sigreg_e", "sigreg_h"}


@GPU
@COMPILED
@pytest.mark.parametrize("flags", [[], ["--representation-pair", "false"], ["--forecast-negatives", "matched"]])
def test_the_contrastive_step_and_its_csv_parts_wait_for_no_sync(flags, float32_products, monkeypatch):
    """The contrastive loss and its parts of the losses CSV (the cosines, the gaps, the floor, the negatives part and
    its 2 sides) make no sync in the forward and the backward: the default fraction, the fraction with no
    representation pair, and the fraction with the matched negatives of the forecast."""
    monkeypatch.setattr(L, "KERNELS", "fused")
    args = train.parse_args(SMALL + ["--loss", "contrastive"] + flags)
    terms = one_step(args, sync_check=True)[3]
    assert {"l_joint", "cos_latent", "gap_latent", "l_floor", "gap_negatives", "k_f", "k_h", "negatives_f",
            "negatives_h"} <= terms


def test_the_compiled_layers_have_a_memory_budget_and_no_gradient_checkpoint(monkeypatch):
    """The eager forecaster runs each layer but the last one under a gradient checkpoint. The compiled one runs none,
    and its layers keep the values for their backward in the memory budget."""
    calls, checkpoint = [], M.checkpoint
    monkeypatch.setattr(M, "checkpoint", lambda *a, **k: calls.append(1) or checkpoint(*a, **k))
    monkeypatch.setattr(TB.TimestralLayer, "compile", lambda self, **k: None)      # the CPU compiles nothing
    monkeypatch.setattr(torch._functorch.config, "activation_memory_budget", 1.0)
    args = train.parse_args(SMALL + ["--device", "cpu"])
    model, _ = train.build(args, torch.device("cpu"))
    x, ids = batch("cpu")
    train.latent_objective(model.train(), x, ids, ids, None, None, args)
    assert len(calls) == 1                                                         # 2 forecaster layers
    M.compile_layers(model)
    train.latent_objective(model, x, ids, ids, None, None, args)
    assert len(calls) == 1 and torch._functorch.config.activation_memory_budget == M.MEMORY_BUDGET


def test_the_memory_budget_needs_its_setting_of_torch(monkeypatch):
    """A torch with no activation_memory_budget: compile_layers stops with an error that names the version of torch and
    the setting. A frozen backbone (a head) sets no memory budget."""
    monkeypatch.setattr(torch._functorch, "config", object())     # as the config of torch, it refuses a new setting
    monkeypatch.setattr(TB.TimestralLayer, "compile", lambda self, **k: None)
    model = M.build_backbone(arch="timestral", width=32, heads=2, encoder_layers=1, forecaster_layers=1)
    with pytest.raises(RuntimeError, match=rf"torch {re.escape(torch.__version__)} .*activation_memory_budget"):
        M.compile_layers(model)
    M.compile_layers(model, frozen=True)


def test_the_timestral_backbone_compiles_also_with_dropout():
    """--arch timestral compiles by default, also with --dropout. Our backbone does not compile."""
    assert train.parse_args(SMALL).compile is True
    assert train.parse_args(SMALL + ["--dropout", "0.1"]).compile is True
    assert train.parse_args(SMALL + ["--dropout", "0.1", "--compile", "true"]).compile is True
    assert train.parse_args(SMALL + ["--dropout", "0.1", "--compile", "false"]).compile is False
    assert train.parse_args(["--arch", "ours"]).compile is False
    with pytest.raises(SystemExit):
        train.parse_args(["--arch", "ours", "--compile", "true"])


def test_the_compiled_layers_with_dropout_keep_all_the_values_for_their_backward(monkeypatch):
    """With dropout, the compiled layers of a training have no memory budget (1.0): they keep each value for their
    backward and compute no dropout mask again. A frozen backbone sets no memory budget."""
    monkeypatch.setattr(TB.TimestralLayer, "compile", lambda self, **k: None)      # the CPU compiles nothing
    monkeypatch.setattr(torch._functorch.config, "activation_memory_budget", 0.3)
    model = M.build_backbone(arch="timestral", width=32, heads=2, encoder_layers=1, forecaster_layers=1, dropout=0.1)
    M.compile_layers(model, frozen=True)
    assert torch._functorch.config.activation_memory_budget == 0.3
    M.compile_layers(model)
    assert torch._functorch.config.activation_memory_budget == 1.0 and not model.checkpointing


def dropout_spy(monkeypatch):
    """[the dropout of each call of kernels.heads_forward]: the forward kernel of the attention at 2 heads of 32. The
    custom operation of the attention calls it also in a compiled layer."""
    calls, forward = [], M.kernels.heads_forward
    monkeypatch.setattr(M.kernels, "heads_forward", lambda *a, **k: calls.append(k["dropout"]) or forward(*a, **k))
    return calls


@GPU
@COMPILED_DROPOUT
def test_a_compiled_step_with_dropout_runs_the_fused_attention_and_repeats_with_the_same_seeds(float32_products,
                                                                                             monkeypatch):
    """A compiled step with --dropout 0.1 (2 heads of 32, the flags DROPOUT) runs the time attention of the student with
    the dropout of the fused kernels, and that of the teacher with no dropout. The same seeds give the same loss and
    the same gradients."""
    monkeypatch.setattr(L, "KERNELS", "fused")
    calls = dropout_spy(monkeypatch)
    args = train.parse_args(DROPOUT)
    torch.manual_seed(0)
    with torch.device("cuda"):
        model, _ = train.build(args, torch.device("cuda"))
    x, ids = batch("cuda")
    out = []
    for _ in range(2):
        model.zero_grad(set_to_none=True)
        torch.manual_seed(1)
        torch.cuda.manual_seed_all(1)
        loss, _, _ = train.latent_objective(model.train(), train.sign_flip(x), ids, ids, None, None, args)
        loss.backward()
        out.append((loss.item(), torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])))
    assert out[0][0] == out[1][0] and torch.equal(out[0][1], out[1][1]) and math.isfinite(out[0][0])
    assert set(calls) == {0.0, 0.1}


@GPU
@COMPILED_DROPOUT
def test_a_save_of_the_eager_dropout_path_resumes_on_the_fused_kernels(tmp_path, capsys, monkeypatch):
    """The code f2c21236 trains --dropout 0.1 with the attention of torch and no compile. A save of this path (here
    --kernels torch --compile false, the save of step 1 of --save-at) resumes with the flags of the run: the compiled
    layers and the dropout of the fused attention. The run continues from the step of the save, with its GPU
    generator. It trains 2 steps, as before #534: the loss of each step is finite (the second step reads the weights
    after the first AdamW update of the resume), and after the last AdamW update each weight of its save is finite. The
    eager run also trains a second step: train.py stops at a loss that is not finite. The constant rate lets the 2 runs
    have 2 and 3 steps."""
    run = DROPOUT + ("--arma-ratio 0.25 --composite-ratio 0.375 --crossfade-ratio 0.375 --warmup 1 --save-at 1 "
                     "--save-every 1000 --log-every 1 --run-name d").split()
    train.main(run + ["--steps", "2", "--kernels", "torch", "--compile", "false", "--save-dir",
                      str(tmp_path / "eager")])
    capsys.readouterr()
    calls = dropout_spy(monkeypatch)
    train.main(run + ["--steps", "3", "--save-dir", str(tmp_path / "fused"), "--resume",
                      str(tmp_path / "eager" / "d_0k.pth")])
    out = capsys.readouterr().out
    assert "at step 1" in out and "the GPU generator continues from the save" in out
    assert 0.1 in calls and (tmp_path / "fused" / "d_final.pth").exists()
    with open(tmp_path / "fused" / "d_losses.csv") as f:
        rows = list(csv.DictReader(f))
    assert [int(row["step"]) for row in rows] == [2, 3] and all(math.isfinite(float(row["loss"])) for row in rows)
    assert all(bool(torch.isfinite(w).all()) for w in torch.load(tmp_path / "fused" / "d_final.pth").values())


@GPU
@pytest.mark.group("default-model", large=True, first=True)
def test_a_head_run_takes_segments_that_grow(tmp_path, monkeypatch):
    """train_head.main on a GPU sets expandable_segments in the cache of torch: copy_loss gives the head another count
    of latents at each step, and with fixed segments the cache grew from 18 to 30 GB in 2,000 steps (RTX 5090). The
    test empties the cache first: the block of 32 MiB after the run then takes a segment
    that the cache makes after the setting. The stream fills a shuffle buffer of 8 draws, not 4,096."""
    monkeypatch.setattr(data, "SHUFFLE_WINDOWS", 8)
    torch.cuda.empty_cache()
    torch.manual_seed(0)
    backbone = M.build_backbone(arch="timestral", width=64, heads=1, encoder_layers=1, forecaster_layers=1,
                                query_tokens=True, block_size=8, window=32)
    torch.save(backbone.state_dict(), tmp_path / "b.pth")
    train_head.main(["--backbone", str(tmp_path / "b.pth"), "--covariates", "--steps", "2", "--batch-size", "4",
                     "--compile", "false", "--save-dir", str(tmp_path), "--run-name", "h"] + CORPUS)
    torch.empty(2 ** 23, device="cuda")   # a block of 32 MiB
    assert any(segment["is_expandable"] for segment in torch.cuda.memory_snapshot())


@GPU
@COMPILED_HEAD
def test_the_compiled_head_changes_the_numbers_less_than_tf32(matmul_tf32):
    """The resblock head of 21 quantiles (the head of a Timestral backbone), with the TF32 products of train_head.py:
    the compiled head and the eager head differ less than 2 times the eager head with TF32 and in float32 differ. The
    compiled head reads 2 counts of latents with one compile. The head has no latent block, not 7: the compile of a head
    with a latent block takes about 1 s of CPU time more, and its eager numbers are in test_numbers.py (7 blocks)."""
    torch.manual_seed(0)
    latents, targets = torch.randn(8, 32, 64, device="cuda"), torch.randn(8, 32, 16, device="cuda")
    keep = torch.rand(8, 32, 16, device="cuda") > 0.2
    keep[:, :10] = False   # the compiled head reads another count of latents in its second step
    out = {}
    for name, compiled, tf32 in (("eager", False, True), ("compiled", True, True), ("fp32", False, False)):
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.manual_seed(1)
        head = train_head.ResBlockHead(64, blocks=1, levels=TB.QUANTILES).cuda().train()
        if compiled:
            train_head.compile_head(head)
            train_head.copy_loss(head, latents, targets, torch.ones_like(keep)).backward()
            head.zero_grad()
        # The compiled head: dynamic shapes, thus no new compile. The patch of torch ends with its block: a monkeypatch
        # of pytest 9.2 removes this config at the teardown, and a later compile of the process then fails.
        with torch._dynamo.config.patch(error_on_recompile=compiled):
            loss = train_head.copy_loss(head, latents, targets, keep)
            loss.backward()
        out[name] = (loss.item(), torch.cat([p.grad.flatten() for p in head.parameters()]))
    rel = lambda a, b: float((out[a][1] - out[b][1]).norm() / out[b][1].norm())
    assert abs(out["compiled"][0] - out["eager"][0]) <= 2 * abs(out["eager"][0] - out["fp32"][0]) + 1e-6
    assert rel("compiled", "eager") <= 2 * rel("eager", "fp32")


def layer_inputs(N=3, T=64, width=64, heads=2, seed=0):
    """(x [N, T, width], the Intervals of the context mask with left padding in row 0, the variate mask of rows 0 and
    1 as a target row and its past covariate row, cos, sin) of a layer."""
    g = torch.Generator().manual_seed(seed)
    pad = torch.zeros(N, T, dtype=torch.bool)
    pad[0, :20] = True
    valid = TB.key_validity(pad).cuda()
    variate = TB.variate_mask(torch.tensor([0, 0, 1]).cuda(), torch.tensor([0, 1, 0]).cuda(), valid)
    cos, sin = TB.Rotary(width // heads).cuda().tables(torch.arange(T, device="cuda"))
    return torch.randn(N, T, width, generator=g).cuda(), TB.intervals(valid), variate, cos, sin


@GPU
@COMPILED_LAYER
@pytest.mark.parametrize("variate", [False, True])
def test_a_compiled_layer_with_dropout_gives_the_gradient_of_its_own_forward(variate, float32_products):
    """A compiled layer in training, with dropout 0.1 in the fused attention (2 heads of 32), in the feed-forward net,
    after each branch and, with ``variate``, in the variate attention of torch, in float32: the gradient along a
    random direction is the finite difference of the forward with the same draws (the generator of the GPU at the
    same state). 2 passes with no new seed draw other masks. torch 2.9 with a memory budget below 1.0 draws the masks
    of a recomputed dropout again in the backward: the gradient of a layer of this test then moves by about 4 %."""
    torch.manual_seed(0)
    layer = TB.TimestralLayer(64, 2, variate=variate, dropout=0.1, dtype="fp32").cuda().train()
    M.compile_layers(torch.nn.ModuleList([layer]))
    x, iv, rows, cos, sin = layer_inputs()
    rows = rows if variate else None
    w, direction = torch.randn_like(x), torch.randn_like(x)

    def f(x, seed=5):
        torch.cuda.manual_seed(seed)
        return (layer(x, iv, cos, sin, variate_mask=rows) * w).double().sum()
    x0 = x.clone().requires_grad_(True)
    f(x0).backward()
    slope = float((x0.grad.double() * direction).sum())
    eps = 1e-2
    with torch.no_grad():
        difference = float((f(x + eps * direction) - f(x - eps * direction)) / (2 * eps))
        assert not torch.equal(layer(x, iv, cos, sin, variate_mask=rows), layer(x, iv, cos, sin, variate_mask=rows))
    assert abs(slope - difference) < 1e-3 * abs(difference)
