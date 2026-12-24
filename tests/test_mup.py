"""muP of the Timestral backbone (#513): 2 rules that exclude each other. --mup true: the width rules of muP (Tensor
Programs V, Adam) and the depth rule of Depth-muP (Tensor Programs VI). --completep true: CompleteP. Both read the base
of --mup-base-width, --mup-base-layers, --mup-init-input and --mup-init-output, with the defaults train.MUP. Our
backbone keeps the muP of the paper runs (M.PAPER_RULE): the width rules and the residual scale base / layers.

The base of run [E] (width 256, 6 + 6 layers, 8 heads of 32) with the init 1 at the base: at the shapes of [E], muP
changes nothing, thus the FLAGS of [E] with muP give the losses and the weights of [E] bit for bit. At width 512 (8
heads of 64, [F]), muP sets the init, the attention scale, the rate and the weight decay of each weight from the base
width 256, as the code before the rules. At 9 + 9 layers ([L9-Fixed]), Depth-muP multiplies each residual branch and
the rate of each weight matrix of a branch by sqrt(6 / 9). The tests run the FLAGS of [E] on the CPU, with a window of
256 values (16 patches) and the corpus of tests/data."""
import csv
import json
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
RECORD_E = dict(BASE_E, rule=M.MUP_RULE)   # the muP arguments of a save of --mup true based on [E]
F = ["--width", "512"]
L9 = ["--encoder-layers", "9", "--forecaster-layers", "9"]
DEPTH = math.sqrt(6 / 9)   # Depth-muP: the factor of a stack of 9 layers with the base 6
STACKS = ("transformer.encoder_layers.", "transformer.layers.")


def old_record():
    """The muP record of a save of the code before the rules: the 4 arguments of the base of [E], with no rule."""
    return torch.tensor(list(json.dumps(BASE_E).encode()), dtype=torch.uint8)


def test_the_mup_flags():
    """The 4 base flags and the rule set the arguments of model.mup_setup. With no base flag, the base of the code
    before these flags (train.MUP). Our backbone has the rule of the paper runs, and --loss values has no muP."""
    assert train.mup_arguments(train.parse_args(["--arch", "timestral", "--heads", "8"] + MUP_E)) == RECORD_E
    args = train.parse_args(["--arch", "timestral", "--heads", "8", "--mup", "true"])
    assert train.mup_arguments(args) == dict(train.MUP, rule=M.MUP_RULE)
    assert train.MUP == dict(base_width=64, base_layers=3, init_input=0.3, init_output=0.0)
    assert train.mup_arguments(train.parse_args([])) == dict(train.MUP, rule=M.PAPER_RULE)
    assert train.parse_args(["--loss", "values"]).mup_rule is None
    assert train.parse_args(["--arch", "timestral"]).mup_rule is None


@pytest.mark.parametrize("flags", [["--arch", "timestral", "--heads", "8", "--mup-base-width", "256"],
                                   ["--arch", "timestral", "--heads", "8", "--mup", "false", "--mup-init-input", "1"],
                                   ["--mup-base-layers", "6"], ["--mup", "true"], ["--completep", "true"],
                                   ["--arch", "timestral", "--heads", "8", "--mup", "true", "--mup-base-width", "200"],
                                   ["--arch", "timestral", "--heads", "8", "--mup", "true", "--mup-base-layers", "0"]])
def test_the_limits_of_the_mup_flags(flags):
    """The flags need --arch timestral, and the base flags need a rule. The base width holds the heads of --heads, each
    a multiple of 4 values for RoPE (200 / 8 = 25). The base has 1 layer or more."""
    with pytest.raises(SystemExit):
        train.parse_args(flags)


def test_mup_and_completep_exclude_each_other(capsys):
    with pytest.raises(SystemExit):
        train.parse_args(["--arch", "timestral", "--heads", "8", "--mup", "true", "--completep", "true"])
    assert "--mup true and --completep true exclude each other" in capsys.readouterr().err


def test_completep_is_not_implemented_yet(capsys):
    with pytest.raises(SystemExit):
        train.parse_args(["--arch", "timestral", "--heads", "8", "--completep", "true"])
    assert "--completep true is not implemented yet" in capsys.readouterr().err


def with_rule(parse, rule):
    """parse_args with the muP rule ``rule`` in place of the rule of the flags: M.PAPER_RULE gives the code before the
    rules to the Timestral backbone."""
    def parse_args(argv=None):
        args = parse(argv)
        args.mup_rule = rule
        return args
    return parse_args


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """trained(rep, flags, rule): (the folder of 2 steps of [E] or [E + L_rep] with ``flags``, the keyword arguments of
    each call of model.mup_setup of the run). ``rule``: a muP rule in place of the rule of the flags (with_rule)."""
    folders = {}

    def folder(rep, flags=(), rule=None):
        key = (rep, tuple(flags), rule)
        if key not in folders:
            path, calls, setup, parse = tmp_path_factory.mktemp("run"), [], M.mup_setup, train.parse_args
            M.mup_setup = lambda *a, **k: calls.append(k) or setup(*a, **k)
            train.parse_args = with_rule(parse, rule) if rule else parse
            try:
                torch.set_num_threads(1)
                train.main(E + L_REP[rep] + list(flags) + CORPUS + ["--save-dir", str(path)])
            finally:
                M.mup_setup, train.parse_args = setup, parse
            folders[key] = path, calls
        return folders[key]
    return folder


def losses(path):
    with open(path / "t_losses.csv") as f:
        return list(csv.reader(f))


def same_runs(a, b):
    """The losses CSV, the weights (the EMA teacher too, but not the muP record), and the rates, the weight decays and
    the states of AdamW of the 2 run folders are equal bit for bit. Returns the rates and the weight decays of a."""
    assert losses(a) == losses(b) and len(losses(a)) == 3
    weights = [{k: v for k, v in torch.load(p / "t_final.pth").items() if k != M.MUP_RECORD} for p in (a, b)]
    assert list(weights[0]) == list(weights[1]) and any(k.startswith("teacher_") for k in weights[0])
    assert all(torch.equal(weights[0][k], weights[1][k]) for k in weights[0])
    states = [torch.load(p / "t_final_optimizer.pth", weights_only=False)["optimizer_state_dict"] for p in (a, b)]
    groups = [[(g["lr"], g["weight_decay"], g["eps"], g["params"]) for g in s["param_groups"]] for s in states]
    assert groups[0] == groups[1]
    assert all(torch.equal(states[0]["state"][i][k], states[1]["state"][i][k])
               for i in states[0]["state"] for k in states[0]["state"][i])
    return groups[0]


@pytest.mark.parametrize("rep", L_REP)
def test_mup_at_its_base_changes_nothing(rep, trained):
    """The FLAGS of [E] with muP based on [E] against the FLAGS of [E], after 2 steps with the same seed and the same
    batches: the losses CSV, the weights, and AdamW are equal bit for bit (same_runs). Thus muP gives each weight the
    init, the attention scale, the branch scale, the rate and the weight decay of [E]. The run with muP runs
    model.mup_setup at the base of [E], and its save also holds the arguments of muP (model.MUP_RECORD)."""
    (plain, no_calls), (mup, calls) = trained(rep), trained(rep, MUP_E)
    assert (no_calls, calls) == ([], [RECORD_E])
    assert M.mup_of(torch.load(plain / "t_final.pth")) is None and M.mup_of(torch.load(mup / "t_final.pth")) == RECORD_E
    assert len(same_runs(plain, mup)) == 1


def built(flags, rule=None):
    """(model, AdamW, args) of train.build with the FLAGS of [E] and ``flags``, from the seed 0. ``rule``: a muP rule in
    place of the rule of the flags (with_rule)."""
    args = (with_rule(train.parse_args, rule) if rule else train.parse_args)(E + L_REP["[E]"] + flags)
    torch.manual_seed(0)
    return (*train.build(args, torch.device("cpu")), args)


def fan_in(p):
    return math.prod(p.shape[1:])


def timestral_layers(model):
    layers = [m for m in model.modules() if isinstance(m, TB.TimestralLayer)]
    n = len(model.transformer.encoder_layers)
    assert len(layers) == len(model.transformer.layers) + 2 * n   # the student, then the encoder of the EMA teacher
    return layers


def test_mup_at_twice_its_base_width():
    """[F]: the FLAGS of [E] at width 512 (8 heads of 64) with muP based on [E], against the same model with no muP
    from the same seed. With m the fan-in of a weight over its fan-in in [E] (width 256), the rules of muP:
    - a weight with m > 1 (hidden: 2 for most, 1,365 / 683 for w3 of the feed-forward net): the rate 1e-3 / m and the
      weight decay 0.1 m. Each other parameter (a vector, a bias, an input weight that reads the patch, the depthwise
      conv) keeps the rate and the weight decay of [E],
    - the init of the model with no muP (the init 1 at the base), but a bias is sqrt(m) times larger, with m of its
      weight: the bias of the last layer of the patch embedding,
    - the attention scale sqrt(32) / 64 in each layer, from 8 heads of 32 at the base, and no branch scale: 6 + 6
      layers, as the base. Each group has the AdamW epsilon 1e-8 of no muP."""
    base, _, _ = built([])
    plain, _, _ = built(F)
    mup, opt, args = built(F + MUP_E)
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
    assert all(g["eps"] == 1e-8 for g in opt.param_groups)
    for layer in timestral_layers(mup):
        assert layer.attn_scale == math.sqrt(32) / 64
        assert torch.equal(layer.attn_logit_scale, torch.tensor(math.sqrt(32) / 64))
        assert layer.branch_scale is None and not hasattr(layer, "residual_branch_scale")
    assert all(layer.attn_scale is None for layer in timestral_layers(plain))


def test_mup_at_twice_its_base_width_trains_as_the_code_before_the_rules(trained):
    """[F] and [F + L_rep]: 2 steps of the FLAGS at width 512 with --mup true based on [E], and with the code before the
    rules (M.PAPER_RULE: the width rules and the branch scale 6 / layers). At the base depth, the 2 runs are equal bit
    for bit (same_runs): their results do not change. Only the muP record has another rule."""
    for rep in L_REP:
        (mup, _), (old, _) = trained(rep, F + MUP_E), trained(rep, F + MUP_E, M.PAPER_RULE)
        assert len(same_runs(mup, old)) > 1
        assert M.mup_of(torch.load(old / "t_final.pth")) == dict(BASE_E, rule=M.PAPER_RULE)


@pytest.mark.parametrize("width", ["256", "512"])
def test_depth_mup_at_9_layers(width, monkeypatch):
    """[L9-Fixed] (width 256), and the same model at width 512: the FLAGS of [E] at 9 + 9 layers with --mup true based
    on [E], against the same flags with the code before the rules (M.PAPER_RULE), from the same seed. Depth-muP
    multiplies each residual branch of each layer of the 2 stacks and of the EMA teacher by sqrt(6 / 9), not 6 / 9: the
    time attention, the variate attention and the feed-forward net, in the forward pass. The rate of each weight matrix
    of a branch (the attention projections, its gate, the 2 linear layers of the feed-forward net) is its rate of the
    width rules times sqrt(6 / 9). Each other parameter (the norms, the depthwise conv, the patch embedding, the query
    token) keeps its rate of the width rules. The weight decays, the AdamW epsilon and the init do not change."""
    mup, opt, args = built(["--width", width] + L9 + MUP_E)
    old, old_opt, _ = built(["--width", width] + L9 + MUP_E, M.PAPER_RULE)
    groups = [{name: (g["lr"], g["weight_decay"], g["eps"]) for g in o.param_groups for name in names(m, g)}
              for m, o in ((mup, opt), (old, old_opt))]
    old_params = dict(old.named_parameters())
    branch_matrices = 0
    for name, p in mup.named_parameters():
        assert torch.equal(p, old_params[name]), name
        if name.startswith("teacher_"):
            continue
        lr, decay, eps = groups[1][name]
        branch = name.startswith(STACKS) and p.dim() == 2
        branch_matrices += branch
        assert groups[0][name] == pytest.approx((lr * DEPTH if branch else lr, decay, eps), rel=1e-12), name
    assert branch_matrices == 2 * (9 * 5 + 2 * 3)   # wQKV, wO, gate, w12 and w3, and the variate attention of 2 layers
    assert all(layer.branch_scale == DEPTH and torch.equal(layer.residual_branch_scale, torch.tensor(DEPTH))
               for layer in timestral_layers(mup))
    assert all(layer.branch_scale == 6 / 9 for layer in timestral_layers(old))
    calls, branch = [], TB.TimestralLayer.branch
    monkeypatch.setattr(TB.TimestralLayer, "branch", lambda self, out: calls.append((out, branch(self, out))) or
                        calls[-1][1])
    x = 10.0 + torch.cumsum(torch.randn(2, 256, 1, generator=torch.Generator().manual_seed(0)), dim=1)
    frozen_pass(mup.eval(), x)
    assert len(calls) == 2 * (9 * 2 + 2) and all(torch.equal(result, out * DEPTH) for out, result in calls)


def names(model, group):
    ids = {id(p) for p in group["params"]}
    return [name for name, p in model.named_parameters() if id(p) in ids]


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


def saved(flags, tmp_path, record):
    """(the model of train.build with the FLAGS of [E] and ``flags`` in fp32 eval mode, the file of its state dict).
    ``record`` "rule": the muP record of the code. "old": a record with no rule, as the code before the rules. "none":
    no record, as the code before the record."""
    args = train.parse_args(E + L_REP["[E]"] + flags)
    args.precision = "fp32"
    torch.manual_seed(0)
    model = train.build(args, torch.device("cpu"))[0].eval()
    state = model.state_dict()
    if record == "old":
        state[M.MUP_RECORD] = old_record()
    elif record == "none":
        del state[M.MUP_RECORD]
    torch.save(state, tmp_path / "f.pth")
    return model, tmp_path / "f.pth"


@pytest.mark.parametrize("record", ["rule", "old", "none"])
def test_a_save_of_mup_loads_with_its_scales(record, tmp_path):
    """[F] (width 512, muP based on [E]): M.load_backbone of its save, as in train_head.py and score.py. The save holds
    the arguments of muP, and the load applies them: each layer gets the attention scale sqrt(32) / 64 of the
    training, not 1 / sqrt(64) and not the float32 value of its buffer, and the frozen pass is that of the trained
    model bit for bit. A record with no rule (``record`` "old", the code before the rules) at the base depth is the
    model of --mup true: it loads as --mup true. A save with no muP arguments ("none": a save of the code before them)
    loads as before: the scales of its float32 buffers."""
    model, path = saved(F + MUP_E, tmp_path, record)
    loaded = M.load_backbone(path)
    scale = math.sqrt(32) / 64 if record != "none" else float(torch.tensor(math.sqrt(32) / 64))
    assert all(layer.attn_scale == scale and layer.branch_scale is None for layer in timestral_layers(loaded))
    assert M.mup_of(loaded.state_dict()) == (RECORD_E if record != "none" else None)
    x = 10.0 + torch.cumsum(torch.randn(3, 256, 1, generator=torch.Generator().manual_seed(0)), dim=1)
    x[1, :70] = math.nan
    for a, b in zip(frozen_pass(model, x), frozen_pass(loaded, x)):
        assert torch.equal(a, b)


def test_a_save_of_depth_mup_loads_with_its_branch_scale(tmp_path):
    """--mup true at 9 + 9 layers: the load gives each layer the branch scale sqrt(6 / 9) of Depth-muP, and the frozen
    pass of the trained model bit for bit."""
    model, path = saved(L9 + MUP_E, tmp_path, "rule")
    loaded = M.load_backbone(path)
    assert all(layer.branch_scale == DEPTH for layer in timestral_layers(loaded))
    x = 10.0 + torch.cumsum(torch.randn(2, 256, 1, generator=torch.Generator().manual_seed(0)), dim=1)
    for a, b in zip(frozen_pass(model, x), frozen_pass(loaded, x)):
        assert torch.equal(a, b)


def test_an_old_save_at_another_depth_stops(trained, tmp_path):
    """[L9]: a record with no rule (the code before the rules) at 9 + 9 layers with the base 6. That code mixed the muP
    width rules with the residual scale 6 / 9 of CompleteP, and no flag gives its model. Thus the load (train_head.py,
    score.py) and a --resume stop with the error."""
    _, path = saved(L9 + MUP_E, tmp_path, "old")
    with pytest.raises(ValueError, match="has no rule.*no flag gives this model"):
        M.load_backbone(path)
    folder, _ = trained("[E]", MUP_E)
    shutil.copy(folder / "t_final_optimizer.pth", tmp_path / "f_optimizer.pth")
    with pytest.raises(ValueError, match="has no rule.*no flag gives this model"):
        train.main(E + L_REP["[E]"] + L9 + MUP_E + CORPUS + ["--steps", "3", "--save-dir", str(tmp_path / "run"),
                                                             "--resume", str(path)])


def test_a_resume_needs_the_mup_flags_of_its_save(trained, tmp_path):
    """--resume of a save of muP based on [E] with other muP flags stops before the stream starts: another base width,
    another init, or no muP. With the muP flags of the save, the resume runs. A save with no muP arguments (a save of
    the code before them) and a record with no rule at the base depth (the code before the rules) resume as before,
    and the saves of the resumed run hold the muP arguments of the command."""
    folder, _ = trained("[E]", MUP_E)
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
    assert M.mup_of(torch.load(tmp_path / "t_final.pth")) == RECORD_E
    for record in ("none", "old"):
        old = tmp_path / record
        old.mkdir()
        state = torch.load(folder / "t_final.pth")
        if record == "none":
            del state[M.MUP_RECORD]
        else:
            state[M.MUP_RECORD] = old_record()
        torch.save(state, old / "t_final.pth")
        shutil.copy(folder / "t_final_optimizer.pth", old / "t_final_optimizer.pth")
        train.main(E + L_REP["[E]"] + CORPUS + ["--steps", "3", "--save-dir", str(old / "run"), "--resume",
                                                str(old / "t_final.pth")] + MUP_E)
        assert M.mup_of(torch.load(old / "run" / "t_final.pth")) == RECORD_E
