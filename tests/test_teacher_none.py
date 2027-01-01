"""train.py --teacher none (#528): no EMA teacher. L_align reads the student latent h of the same forward, with no
stop-gradient: its gradient goes into f_t and into h_{t+1}. The run has no teacher weights and no column ema_tau. Its
saves load with model.load_backbone, the load of train_head.py and score.py. The flag refuses the flags of the EMA
teacher and each term that reads a teacher key. The tests run on the CPU with a tiny model and no read of the Hub."""
import csv
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import data  # noqa: E402
import loss as L  # noqa: E402
import model as M  # noqa: E402
import train  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
CORPUS = ["--data-root", str(DATA / "corpus"), "--data-index", str(DATA / "index.json.gz")]
NONE = ["--teacher", "none", "--rep-weight", "0"]
# A tiny model of 64 values (4 patches). The rows of a test have the values of --window. The forecast blocks of its
# query tokens have 1 to 2 patches, as the default at 256 values before #534. The default at 64 values is 1 patch:
# then no query token is in the second patch of a block, and a fault of the anchor of such a token (TB.sample_blocks)
# goes through.
MODEL = ["--arch", "timestral", "--width", "32", "--heads", "2", "--encoder-layers", "1", "--forecaster-layers", "1",
         "--device", "cpu"]
TINY = MODEL + ["--query-tokens", "--window", "64", "--forecast-block", "2"]
ENCODER = "transformer.encoder_layers."     # the parameters of the encoder layers, which give h
# The tiny model with our forecaster (no --query-tokens): f and its rollout give one L_align term for each horizon. Its
# rows have 128 values (8 patches): at 64 values, the horizon 3 has no term.
TINY_HORIZONS = MODEL + ["--window", "128"]
FORECASTER = ("transformer.layers.", "transformer.forecaster_norm.")    # the parameters of the forecaster
# The FLAGS of the run of #528: those of [S64] (#513) with --teacher none --sigreg-t 1 in place of --ema-schedule ramp.
RUN = ("--arch timestral --query-tokens --rep-weight 0 --teacher none --sigreg-t 1 --window 32768 --batch-size 64 "
       "--covariates --arma-ratio 0.03125 --composite-ratio 0.0625 --crossfade-ratio 0.078125 --mixup-p 0.3 --seed 1 "
       "--steps 80000 --lr 1e-3 --warmup 10000 --schedule linear --width 64 --heads 4 --encoder-layers 3 "
       "--forecaster-layers 3 --patch 16 --forecast-block 64 --late-queries off --latent-sphere true --run-name "
       "timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregt1_b64_fb64_d2z80k").split()
# The data of a run with no Hub read: synthetic rows only (2 forked ARMA, 1 composite and 1 crossfade row), or the
# corpus of the tests with --covariates (2 real rows, 1 composite row and 1 crossfade row). The checks of the run read
# no size of the rows.
ROWS = {"synthetic": ["--batch-size", "4", "--arma-ratio", "0.5", "--composite-ratio", "0.25",
                      "--crossfade-ratio", "0.25"],
        "covariates": ["--batch-size", "4", "--composite-ratio", "0.25", "--crossfade-ratio", "0.25",
                       "--covariates"] + CORPUS}


def no_stream(mp):
    """Each entry to the GiftEvalPretrain stream and to the Hub stops the test."""
    def stop(*args, **kwargs):
        raise AssertionError("a step with 0 real rows reads GiftEvalPretrain")
    for name in ("real_batches", "real_draw_batches", "load_index", "open_pools", "fetch", "Loader"):
        mp.setattr(data, name, stop)


def no_teacher(*args, **kwargs):
    raise AssertionError("--teacher none runs no teacher forward")


# ----------------------------------------------------------------------------- L_align

def test_the_gradient_of_l_align_goes_into_its_target():
    g = torch.Generator().manual_seed(0)
    f, h = (torch.randn(3, 6, 2, 8, generator=g).requires_grad_(True) for _ in range(2))
    pad = torch.zeros(3, 6, 2, dtype=torch.bool)
    pad[0, :2] = True                                   # the anchors t = 0, 1 of row 0: no term
    detached = L.align_loss(f, h, pad)
    detached.backward()
    assert h.grad is None
    f_grad, f.grad = f.grad, None
    value = L.align_loss(f, h, pad, stop_gradient=False)
    value.backward()
    assert torch.equal(value, detached) and torch.equal(f.grad, f_grad)
    # The target of the anchor t is h_{t+1}: h_0 is no target, and the target of an anchor out of the mean gets 0.
    reached = h.grad.abs().sum(dim=-1) > 0
    assert not reached[:, 0].any() and torch.equal(reached[:, 1:], ~pad[:, :-1])


def objective(flags, detached=False, tiny=TINY, terms=None):
    """(the model, the loss, the gradients) of one train.latent_objective of a tiny model on 3 random rows of
    --window values. The teacher forward stops the test. ``detached``: L_align with the stop-gradient on its target.
    ``tiny``: the flags of the model. The gradients: {parameter: gradient} of the loss (``terms`` None), else a list
    with one such dict for each name in ``terms``, the gradient of that term of the loss only. One forward gives all
    the terms."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(M.TimestralBackbone, "teacher", no_teacher)
        if detached:
            align = L.align_loss
            mp.setattr(L, "align_loss", lambda f, target, pad, stop_gradient=False: align(f, target, pad))
        args = train.parse_args(tiny + NONE + ["--batch-size", "3"] + flags)
        torch.manual_seed(0)
        model, _ = train.build(args, torch.device("cpu"))
        x = 10.0 + torch.cumsum(torch.randn(3, args.window, 1, generator=torch.Generator().manual_seed(1)), dim=1)
        ids = torch.zeros(3, dtype=torch.long)
        torch.manual_seed(2)
        loss, parts, _ = train.latent_objective(model.train(), x, ids, ids, None, None, args)
        if terms is None:
            loss.backward()
            grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        else:   # a parameter that the term does not read gets None, as its .grad after a backward of the term alone
            named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
            grads = []
            for term in terms:
                got = torch.autograd.grad(parts[term], [p for _, p in named], retain_graph=True, allow_unused=True)
                grads.append({n: g for (n, _), g in zip(named, got) if g is not None})
    return model, loss.detach(), grads


@pytest.mark.parametrize("flags", [[], ["--sigreg-t", "1"]])
def test_with_no_teacher_the_gradient_of_l_align_reaches_h_through_the_target(flags):
    # The forecaster reads the target in no way, thus its gradient stays. The encoder gives h: its gradient changes.
    model, loss, grads = objective(flags)
    _, loss_detached, detached = objective(flags, detached=True)
    assert not any(k.startswith("teacher_") for k in model.state_dict())
    assert torch.equal(loss, loss_detached)
    encoder, encoder_detached = (torch.cat([g.flatten() for n, g in d.items() if n.startswith(ENCODER)])
                                 for d in (grads, detached))
    assert float((encoder - encoder_detached).norm() / encoder_detached.norm()) > 0.01
    for n, g in grads.items():
        if n.startswith("transformer.layers."):
            torch.testing.assert_close(g, detached[n], rtol=1e-5, atol=1e-8)


@pytest.fixture(scope="module")
def horizons():
    """{detached: (the loss, [the gradients of the term l_align_d{j} for each horizon j])} of objective with
    TINY_HORIZONS, with and without the stop-gradient on the target. The 4 horizons read the terms of one forward: the
    forward of each horizon of the code before had the same model, rows and seeds."""
    names = [f"l_align_d{j}" for j in range(train.HORIZONS)]
    return {detached: objective([], detached, TINY_HORIZONS, names)[1:] for detached in (False, True)}


@pytest.mark.group("horizons")
@pytest.mark.parametrize("j", range(train.HORIZONS))
def test_with_no_teacher_and_our_forecaster_the_gradient_of_each_horizon_reaches_h_through_the_target(j, horizons):
    # The horizon j pairs the forecast f^(j)_t with the target h_{t+1+j}: f at j = 0, then the rollout of f. The
    # forecaster gives f and its rollout, but not h: thus its gradient stays. The encoder gives h: its gradient changes.
    (loss, grads), (loss_detached, detached) = horizons[False], horizons[True]
    grads, detached = grads[j], detached[j]
    assert torch.equal(loss, loss_detached)
    encoder, encoder_detached = (torch.cat([g.flatten() for n, g in d.items() if n.startswith(ENCODER)])
                                 for d in (grads, detached))
    assert float((encoder - encoder_detached).norm() / encoder_detached.norm()) > 0.01
    forecaster = [n for n in grads if n.startswith(FORECASTER)]
    assert forecaster
    for n in forecaster:
        torch.testing.assert_close(grads[n], detached[n], rtol=1e-5, atol=1e-8)


# ----------------------------------------------------------------------------- the flags

@pytest.mark.parametrize("flags, refused", [
    (NONE + ["--ema-tau", "0.9"], "--ema-tau"),
    (NONE + ["--ema-tau", "0"], "--ema-tau"),
    (NONE + ["--ema-schedule", "ramp"], "--ema-schedule"),
    (NONE + ["--ema-schedule", "constant"], "--ema-schedule"),
    (["--teacher", "none", "--loss", "contrastive"], "--loss contrastive"),
    (["--teacher", "none", "--loss", "values"], "--loss values"),
    (["--teacher", "none", "--rep-weight", "0.5"], "L_rep (--rep-weight 0.5)"),
    (["--teacher", "none"], "L_rep (--rep-weight 0.1)")])     # the default weight of L_rep
def test_no_teacher_refuses_the_flags_of_the_teacher_and_the_terms_that_read_it(flags, refused, capsys):
    with pytest.raises(SystemExit):
        train.parse_args(flags)
    assert f"--teacher none refuses {refused}" in capsys.readouterr().err


@pytest.mark.parametrize("flag", [["--teacher", "ema"], ["--sigreg-t", "1"]])
def test_the_value_loss_refuses_the_new_flags(flag, capsys):
    with pytest.raises(SystemExit):
        train.parse_args(["--loss", "values"] + flag)
    assert f"--loss values reads no {flag[0]}" in capsys.readouterr().err


def test_the_flags_of_the_run():
    args = train.parse_args(RUN)
    assert (args.teacher, args.sigreg_t, args.rep_weight, args.loss, args.covariates) == ("none", 1.0, 0.0, "align",
                                                                                          True)
    defaults = train.parse_args([])
    assert (defaults.teacher, defaults.sigreg_t) == ("ema", 0.0)


# ----------------------------------------------------------------------------- a run

@pytest.mark.parametrize("rows", [pytest.param(rows, marks=pytest.mark.group(f"run_{rows}")) for rows in ROWS])
def test_a_run_with_no_teacher_and_sigreg_on_the_time_axis_saves_loads_and_resumes(rows, tmp_path, monkeypatch):
    if rows == "synthetic":
        no_stream(monkeypatch)
    monkeypatch.setattr(data, "SHUFFLE_WINDOWS", 64)
    monkeypatch.setattr(M.TimestralBackbone, "teacher", no_teacher)
    flags = TINY + NONE + ROWS[rows] + ["--sigreg-t", "1", "--steps", "2", "--seed", "1", "--warmup", "1",
                                        "--log-every", "1", "--save-every", "1000", "--save-at", "1", "--run-name",
                                        "s", "--save-dir", str(tmp_path)]
    train.main(flags)
    train.main(flags + ["--resume", str(tmp_path / "s_0k.pth")])
    logs = {name: list(csv.DictReader((tmp_path / f"{name}_losses.csv").read_text().splitlines()))
            for name in ("s", "s_r2")}
    assert [r["step"] for r in logs["s"]] == ["1", "2"] and [r["step"] for r in logs["s_r2"]] == ["2"]
    for log in logs.values():
        assert "ema_tau" not in log[0] and {"l_align", "sigreg_e", "sigreg_h", "sigreg_t"} <= set(log[0])
        assert all(math.isfinite(float(r[k])) for r in log for k in ("loss", "l_align", "sigreg_t"))
    for save in ("s_0k", "s_final", "s_r2_final"):
        assert not any(k.startswith("teacher_") for k in torch.load(tmp_path / f"{save}.pth"))
    backbone = M.load_backbone(str(tmp_path / "s_r2_final.pth"))
    assert not any(k.startswith("teacher_") for k in backbone.state_dict())
    x = 10.0 + torch.cumsum(torch.randn(2, 256, 1, generator=torch.Generator().manual_seed(3)), dim=1)
    ids = torch.zeros(2, dtype=torch.long)
    with torch.no_grad():
        xr = backbone.inputs(backbone.rev_norm(x), ids, ids, pad=backbone.rev_norm.pad_mask)
        _, h, _ = backbone(xr, M.patch_padding(backbone.rev_norm.pad_mask, backbone.W))
    assert h.shape == (2, 16, 1, 32) and bool(torch.isfinite(h).all())
