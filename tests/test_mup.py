"""muP with a base of our choice (#513): --mup-base-width, --mup-base-layers, --mup-init-input and --mup-init-output
give the arguments of model.mup_setup. Their defaults (train.MUP) give our muP of the code before these flags.

The base of run [E] (width 256, 6 + 6 layers, 8 heads of 32) with the init 1 at the base: at the shapes of [E], muP
changes nothing, thus the FLAGS of [E] with muP give the losses and the weights of [E] bit for bit. At width 512 (8
heads of 64), muP sets the init, the attention scale, the rate and the weight decay of each weight from the base width
256. The tests run the FLAGS of [E] on the CPU, with a window of 256 values (16 patches) and the corpus of tests/data."""
import csv
import math
import shutil
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import model as M  # noqa: E402
import timestral_blocks as TB  # noqa: E402
import train  # noqa: E402
import train_head  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
CORPUS = ["--data-root", str(DATA / "corpus"), "--data-index", str(DATA / "index.json.gz")]
# The FLAGS of [E] (window 32,768, 6 + 6 layers, width 256, 8 heads of 32), with a window of 256 values, 2 steps and
# the CPU. Both steps have the rate 1e-3, thus each weight moves at each step.
E = ["--arch", "timestral", "--query-tokens", "--ema-schedule", "ramp", "--window", "256", "--batch-size", "64",
     "--covariates", "--arma-ratio", "0.03125", "--composite-ratio", "0.0625", "--crossfade-ratio", "0.078125",
     "--mixup-p", "0.3", "--seed", "1", "--steps", "2", "--lr", "1e-3", "--warmup", "1", "--schedule", "constant",
     "--width", "256", "--heads", "8", "--patch", "16", "--late-queries", "off", "--latent-sphere", "true",
     "--device", "cpu", "--log-every", "1", "--save-every", "1000", "--save-at", "", "--run-name", "t"]
L_REP = {"[E]": ["--rep-weight", "0"], "[E + L_rep]": ["--rep-weight", "1", "--rep-positive", "constant"]}
MUP_E = ["--mup", "true", "--mup-base-width", "256", "--mup-base-layers", "6", "--mup-init-input", "1",
         "--mup-init-output", "1"]   # muP with [E] as its base
BASE_E = dict(base_width=256, base_layers=6, init_input=1.0, init_output=1.0)


def test_the_mup_flags():
    """The 4 flags set the arguments of model.mup_setup. With no flag, our muP of the code before them (train.MUP)."""
    assert train.mup_arguments(train.parse_args(["--arch", "timestral", "--heads", "8"] + MUP_E)) == BASE_E
    args = train.parse_args(["--arch", "timestral", "--heads", "8", "--mup", "true"])
    assert train.mup_arguments(args) == train.MUP == dict(base_width=64, base_layers=3, init_input=0.3, init_output=0.0)
    assert train.mup_arguments(train.parse_args([])) == train.MUP   # our backbone has our muP


@pytest.mark.parametrize("flags", [["--arch", "timestral", "--heads", "8", "--mup-base-width", "256"],
                                   ["--arch", "timestral", "--heads", "8", "--mup", "false", "--mup-init-input", "1"],
                                   ["--mup-base-layers", "6"],
                                   ["--arch", "timestral", "--heads", "8", "--mup", "true", "--mup-base-width", "200"],
                                   ["--arch", "timestral", "--heads", "8", "--mup", "true", "--mup-base-layers", "0"]])
def test_the_limits_of_the_mup_flags(flags):
    """The flags need --mup true, thus --arch timestral. The base width holds the heads of --heads, each a multiple of
    4 values for RoPE (200 / 8 = 25). The base has 1 layer or more."""
    with pytest.raises(SystemExit):
        train.parse_args(flags)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """trained(rep, mup): (the folder of 2 steps of [E] or [E + L_rep] with no muP or with muP based on [E], the
    keyword arguments of each call of model.mup_setup of the run)."""
    folders = {}

    def folder(rep, mup):
        if (rep, mup) not in folders:
            path, calls, setup = tmp_path_factory.mktemp("mup" if mup else "no_mup"), [], M.mup_setup
            M.mup_setup = lambda *a, **k: calls.append(k) or setup(*a, **k)
            try:
                torch.set_num_threads(1)
                train.main(E + L_REP[rep] + (MUP_E if mup else []) + CORPUS + ["--save-dir", str(path)])
            finally:
                M.mup_setup = setup
            folders[(rep, mup)] = path, calls
        return folders[(rep, mup)]
    return folder


def losses(path):
    with open(path / "t_losses.csv") as f:
        return list(csv.reader(f))


@pytest.mark.parametrize("rep", L_REP)
def test_mup_at_its_base_changes_nothing(rep, trained):
    """The FLAGS of [E] with muP based on [E] against the FLAGS of [E], after 2 steps with the same seed and the same
    batches: the losses CSV, the weights (the EMA teacher too), and the rates, the weight decays and the states of
    AdamW are equal bit for bit. Thus muP gives each weight the init, the attention scale, the branch scale, the rate
    and the weight decay of [E]. The run with muP runs model.mup_setup at the base of [E], and its save also holds
    the arguments of muP (model.MUP_RECORD)."""
    (plain, no_calls), (mup, calls) = trained(rep, False), trained(rep, True)
    assert (no_calls, calls) == ([], [BASE_E])
    assert losses(mup) == losses(plain) and len(losses(plain)) == 3
    weights = [torch.load(p / "t_final.pth") for p in (plain, mup)]
    assert M.mup_of(weights[0]) is None and M.mup_of(weights[1]) == BASE_E   # the save of muP holds its arguments
    del weights[1][M.MUP_RECORD]
    assert list(weights[0]) == list(weights[1]) and any(k.startswith("teacher_") for k in weights[0])
    assert all(torch.equal(weights[0][k], weights[1][k]) for k in weights[0])
    states = [torch.load(p / "t_final_optimizer.pth", weights_only=False)["optimizer_state_dict"] for p in (plain, mup)]
    groups = [[(g["lr"], g["weight_decay"], g["params"]) for g in s["param_groups"]] for s in states]
    assert groups[0] == groups[1] and len(groups[0]) == 1
    assert all(torch.equal(states[0]["state"][i][k], states[1]["state"][i][k])
               for i in states[0]["state"] for k in states[0]["state"][i])


def built(flags):
    """(model, AdamW, args) of train.build with the FLAGS of [E] and ``flags``, from the seed 0."""
    args = train.parse_args(E + L_REP["[E]"] + flags)
    torch.manual_seed(0)
    return (*train.build(args, torch.device("cpu")), args)


def fan_in(p):
    return math.prod(p.shape[1:])


def test_mup_at_twice_its_base_width():
    """[F]: the FLAGS of [E] at width 512 (8 heads of 64) with muP based on [E], against the same model with no muP
    from the same seed. With m the fan-in of a weight over its fan-in in [E] (width 256), the rules of muP:
    - a weight with m > 1 (hidden: 2 for most, 1,365 / 683 for w3 of the feed-forward net): the rate 1e-3 / m and the
      weight decay 0.1 m. Each other parameter (a vector, a bias, an input weight that reads the patch, the depthwise
      conv) keeps the rate and the weight decay of [E],
    - the init of the model with no muP (the init 1 at the base), but a bias is sqrt(m) times larger, with m of its
      weight: the bias of the last layer of the patch embedding,
    - the attention scale sqrt(32) / 64 in each layer, from 8 heads of 32 at the base, and no branch scale: 6 + 6
      layers, as the base."""
    base, _, _ = built([])
    plain, _, _ = built(["--width", "512"])
    mup, opt, args = built(["--width", "512"] + MUP_E)
    base_params, plain_params = dict(base.named_parameters()), dict(plain.named_parameters())
    rates = {id(p): (g["lr"], g["weight_decay"]) for g in opt.param_groups for p in g["params"]}
    growing = set()
    for name, p in mup.named_parameters():
        if name.startswith("teacher_"):
            continue
        m = fan_in(p) / fan_in(base_params[name]) if p.dim() >= 2 else 1.0
        assert rates[id(p)] == pytest.approx((args.lr / m, train.WEIGHT_DECAY * m), rel=1e-12), name
        growing |= {name} if m > 1 else set()
        weight = name[:-len("bias")] + "weight"
        scale = math.sqrt(fan_in(plain_params[weight]) / fan_in(base_params[weight])) if name.endswith(".bias") else 1.0
        assert torch.equal(p, plain_params[name] * scale if scale != 1.0 else plain_params[name]), name
    w3 = dict(mup.named_parameters())["transformer.layers.5.mlp.w3.weight"]
    assert rates[id(w3)] == pytest.approx((1e-3 * 683 / 1365, 0.1 * 1365 / 683), rel=1e-12)
    assert {"encoder.output_layer.weight", "transformer.encoder_layers.3.attns.1.gate.weight"} | {
        f"transformer.layers.0.{w}.weight" for w in ("attns.0.wQKV", "attns.0.wO", "attns.0.gate", "mlp.w12", "mlp.w3")
    } <= growing
    assert not torch.equal(dict(mup.named_parameters())["encoder.output_layer.bias"], plain_params[
        "encoder.output_layer.bias"])
    layers = [m for m in mup.modules() if isinstance(m, TB.TimestralLayer)]
    assert len(layers) == 12 + 6       # the student, then the encoder of the EMA teacher
    for layer in layers:
        assert layer.attn_scale == math.sqrt(32) / 64
        assert torch.equal(layer.attn_logit_scale, torch.tensor(math.sqrt(32) / 64))
        assert layer.branch_scale is None and not hasattr(layer, "residual_branch_scale")
    assert all(layer.attn_scale is None for layer in plain.modules() if isinstance(layer, TB.TimestralLayer))


def frozen_pass(backbone, x):
    """(h, q): the latents and the query tokens of a frozen pass of a head step (train_head.frozen_latents and
    train_head.query_pass), with the same forecast blocks at each call."""
    ids = torch.zeros(len(x), dtype=torch.long)
    x_norm, keep = train_head.normalise(backbone, x)
    pad = backbone.rev_norm.pad_mask
    _, h = train_head.frozen_latents(backbone, x_norm, ids, ids, len(x), pad)
    torch.manual_seed(7)
    (q,), _ = train_head.query_pass(backbone, h, M.patch_padding(pad, train_head.P), x, x_norm, keep)
    return h, q


@pytest.mark.parametrize("record", [True, False])
def test_a_save_of_mup_loads_with_its_scales(record, tmp_path):
    """[F] (width 512, muP based on [E]): M.load_backbone of its save, as in train_head.py and score.py. The save holds
    the arguments of muP, and the load applies them: each layer gets the attention scale sqrt(32) / 64 of the
    training, not 1 / sqrt(64) and not the float32 value of its buffer, and the frozen pass is that of the trained
    model bit for bit. A save with no muP arguments (``record`` False: a save of the code before them) loads as
    before: the scales of its float32 buffers."""
    args = train.parse_args(E + L_REP["[E]"] + ["--width", "512"] + MUP_E)
    args.precision = "fp32"
    torch.manual_seed(0)
    model = train.build(args, torch.device("cpu"))[0].eval()
    state = model.state_dict()
    assert M.mup_of(state) == BASE_E
    if not record:
        del state[M.MUP_RECORD]
    torch.save(state, tmp_path / "f.pth")
    loaded = M.load_backbone(tmp_path / "f.pth")
    layers = [m for m in loaded.modules() if isinstance(m, TB.TimestralLayer)]
    assert len(layers) == 12 + 6       # the student, then the encoder of the EMA teacher
    scale = math.sqrt(32) / 64 if record else float(torch.tensor(math.sqrt(32) / 64))
    assert all(layer.attn_scale == scale and layer.branch_scale is None for layer in layers)
    assert M.mup_of(loaded.state_dict()) == (BASE_E if record else None)
    x = 10.0 + torch.cumsum(torch.randn(3, 256, 1, generator=torch.Generator().manual_seed(0)), dim=1)
    x[1, :70] = math.nan
    for a, b in zip(frozen_pass(model, x), frozen_pass(loaded, x)):
        assert torch.equal(a, b)


def test_a_resume_needs_the_mup_flags_of_its_save(trained, tmp_path):
    """--resume of a save of muP based on [E] with other muP flags stops before the stream starts: another base width,
    another init, or no muP. With the muP flags of the save, the resume runs. A save with no muP arguments (a save
    of the code before them) resumes as before, and the saves of the resumed run hold the muP arguments."""
    folder, _ = trained("[E]", True)
    resume = E + L_REP["[E]"] + CORPUS + ["--steps", "3", "--save-dir", str(tmp_path), "--resume",
                                          str(folder / "t_final.pth")]
    other = {"--mup-base-width": "128", "--mup-init-input": "0.5"}
    for flag, value in other.items():
        flags = list(MUP_E)
        flags[flags.index(flag) + 1] = value
        with pytest.raises(SystemExit, match=f"the save has {flag} .*, and the command has {flag} {value}"):
            train.main(resume + flags)
    with pytest.raises(SystemExit, match="the save has --mup true, and the command has --mup false"):
        train.main(resume)
    train.main(resume + MUP_E)
    assert M.mup_of(torch.load(tmp_path / "t_final.pth")) == BASE_E
    old = tmp_path / "old"
    old.mkdir()
    state = torch.load(folder / "t_final.pth")
    del state[M.MUP_RECORD]
    torch.save(state, old / "t_final.pth")
    shutil.copy(folder / "t_final_optimizer.pth", old / "t_final_optimizer.pth")
    train.main(E + L_REP["[E]"] + CORPUS + ["--steps", "3", "--save-dir", str(old / "run"), "--resume",
                                            str(old / "t_final.pth")] + MUP_E)
    assert M.mup_of(torch.load(old / "run" / "t_final.pth")) == BASE_E
