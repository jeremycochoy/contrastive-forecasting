"""muP of the Timestral backbone (#513): 2 rules that exclude each other. --mup true: the width rules of muP (Tensor
Programs V, Adam) and the depth rule of Depth-muP (Tensor Programs VI). --completep true: CompleteP. Both read the base
of --mup-base-width, --mup-base-layers, --mup-init-input and --mup-init-output, with the defaults train.MUP. Our
backbone keeps the muP of the paper runs (M.PAPER_RULE): the width rules and the residual scale base / layers.

The tests run the FLAGS of run [E] at smaller sizes (#534), with the same rules. [E] has the width 256, 6 + 6 layers
and 8 heads of 32. Here, the FLAGS of [E] have the width 32, 2 + 2 layers and 4 heads of 8. This model is the base of
muP, with the init 1 at the base. At the shapes of the base, muP changes nothing, thus the FLAGS with muP give the
losses and the weights of the FLAGS with no muP bit for bit. [F] is [E] at 2 times its width: here the width 64, with 4
heads of 16. At this width, muP sets the init, the attention scale, the rate and the weight decay of each weight from
the base width 32, as the code before the rules. [L9-Fixed] has 9 + 9 layers with the base 6. Here, [L9] has 5 + 5
layers with the base 2: Depth-muP multiplies each residual branch and the rate of each weight matrix of a branch by
sqrt(2 / 5).

The rules read only the shapes of the model and of the base, and the ratios of the widths and of the depths. Thus each
check of the full sizes is also a check at these sizes. Each constant of a check comes again from the sizes of the
tests, and the docstring of the test tells how. The factors keep the properties of the factors of the full sizes:
- the fan-in factor of w3 is not an integer (W3),
- the attention scale sqrt(8) / 16, sqrt(2 / 5) and 2 / 5 have a float32 value that is another number,
- in each stack of 5 layers, 1 layer has the variate attention of --covariates (TimestralStack: each fourth block), as
  each stack of [L9-Fixed] has 2.
The runs read the corpus of tests/data on the CPU: 2 steps of 6 rows, with a window of 48 values (3 patches) and
forecast blocks of 1 to 2 patches (--forecast-block 2), as at the window of 256 values of the full tests. At 2 patches,
each block has 1 patch, and no query token is in the second patch of a block. The stream keeps SHUFFLE draws in its
shuffle buffer (data.SHUFFLE_WINDOWS), not 4,096, thus it makes fewer draws before the first step."""
import csv
import functools
import json
import math
import shutil
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import data  # noqa: E402
import model as M  # noqa: E402
import timestral_blocks as TB  # noqa: E402
import train  # noqa: E402
import train_head  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
CORPUS = ["--data-root", str(DATA / "corpus"), "--data-index", str(DATA / "index.json.gz")]
SHUFFLE = 8   # the draws of the shuffle buffer of the stream (data.SHUFFLE_WINDOWS)
# The FLAGS of [E] (window 32,768, 6 + 6 layers, width 256, 8 heads of 32) at the sizes of the tests: a window of 48
# values (3 patches) with forecast blocks of 1 to 2 patches, 2 + 2 layers, the width 32, 4 heads of 8, 2 steps and the
# CPU. A step has 6 rows: 2 forked ARMA rows, 1 composite row, 1 crossfade row and 2 real rows. Both steps have the rate
# 1e-3, thus each weight moves at each step. With the seed 43, the 2 composite rows of the 2 steps have all their parts
# off (data.composite_row), and they come on in the 2 ways of the code, as in the many composite rows of the full sizes.
WINDOW = 48
E = ["--arch", "timestral", "--query-tokens", "--ema-schedule", "ramp", "--window", str(WINDOW), "--forecast-block",
     "2", "--batch-size", "6", "--covariates", "--arma-ratio", "0.3", "--composite-ratio", "0.2", "--crossfade-ratio",
     "0.2", "--mixup-p", "0.3", "--seed", "43", "--steps", "2", "--lr", "1e-3", "--warmup", "1", "--schedule",
     "constant", "--width", "32", "--heads", "4", "--encoder-layers", "2", "--forecaster-layers", "2", "--patch", "16",
     "--late-queries", "off", "--latent-sphere", "true", "--device", "cpu", "--log-every", "1", "--save-every", "1000",
     "--save-at", "", "--run-name", "t"]
# The values of a frozen pass: 3 patches. Thus a row with no value in its first 20 values has 1 patch with no observed
# value, 1 patch with some, and 1 patch with a query token after them.
PASS = 48
L_REP = {"[E]": ["--rep-weight", "0"], "[E + L_rep]": ["--rep-weight", "1", "--rep-positive", "constant"]}
MUP_E = ["--mup", "true", "--mup-base-width", "32", "--mup-base-layers", "2", "--mup-init-input", "1",
         "--mup-init-output", "1"]   # muP with [E] as its base
BASE_E = dict(base_width=32, base_layers=2, init_input=1.0, init_output=1.0)
RECORD_E = dict(BASE_E, rule=M.MUP_RULE)   # the muP arguments of a save of --mup true based on [E]
COMPLETEP_E = ["--completep", "true"] + MUP_E[2:]   # CompleteP with [E] as its base
RULES = {"--mup": MUP_E, "--completep": COMPLETEP_E}
F = ["--width", "64"]
L9 = ["--encoder-layers", "5", "--forecaster-layers", "5"]
DEPTH = math.sqrt(2 / 5)   # Depth-muP: the factor of a stack of 5 layers with the base 2
# The attention scale sqrt(base head size) / head size of [F]: 4 heads of 8 at the base, of 16 at the width 64 (8 heads
# of 32 and of 64 at the full sizes). Its float32 value is another number, and 1 / sqrt(16) too.
ATTN_SCALE = math.sqrt(8) / 16
# The fan-in factor m of w3 of SwiGLU at [F]: its fan-in is round(8 width / 3), 171 at the width 64 and 85 at the width
# 32. m is not an integer, as 1,365 / 683 at the full sizes.
W3 = 171 / 85
STACKS = ("transformer.encoder_layers.", "transformer.layers.")
# The embeddings of CompleteP: the input weights of the patch embedding and their biases, the query token, the labels
EMBEDDINGS = {f"encoder.{w}.{k}" for w in ("hidden_layer", "residual_layer") for k in ("weight", "bias")} | {
    "transformer.forecast_query", "freq_embedding.embedding.weight", "seasonality_embedding.embedding.weight"}
# The groups of the tests (the group mark of tests/conftest.py). A group of runs makes the runs that its tests read
# (trained), and the group of the builds shares its models (models).
RUNS_E, RUNS_REP, RUNS_F = (pytest.mark.group(f"runs {name}") for name in ("[E]", "[E + L_rep]", "[F]"))
BUILDS = pytest.mark.group("builds")


@pytest.fixture(scope="module", autouse=True)
def the_runtime():
    """At the end, the file clears its cache of the files of the runs (stored)."""
    yield
    stored.cache_clear()


def old_record():
    """The muP record of a save of the code before the rules: the 4 arguments of the base of [E], with no rule."""
    return torch.tensor(list(json.dumps(BASE_E).encode()), dtype=torch.uint8)


def run(argv):
    """train.main(argv), with a shuffle buffer of SHUFFLE draws in the stream."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(data, "SHUFFLE_WINDOWS", SHUFFLE)
        torch.set_num_threads(1)
        train.main(argv)


@BUILDS
def test_the_mup_flags():
    """The 4 base flags and the rule set the arguments of model.mup_setup. With no base flag, the base of the code
    before these flags (train.MUP). Our backbone has the rule of the paper runs, and --loss values has no muP."""
    assert train.mup_arguments(train.parse_args(["--arch", "timestral", "--heads", "4"] + MUP_E)) == RECORD_E
    args = train.parse_args(["--arch", "timestral", "--heads", "8", "--mup", "true"])
    assert train.mup_arguments(args) == dict(train.MUP, rule=M.MUP_RULE)
    assert train.MUP == dict(base_width=64, base_layers=3, init_input=0.3, init_output=0.0)
    args = train.parse_args(["--arch", "timestral", "--heads", "4"] + COMPLETEP_E)
    assert train.mup_arguments(args) == dict(BASE_E, rule=M.COMPLETEP_RULE)
    assert train.mup_arguments(train.parse_args([])) == dict(train.MUP, rule=M.PAPER_RULE)
    assert train.parse_args(["--loss", "values"]).mup_rule is None
    assert train.parse_args(["--arch", "timestral"]).mup_rule is None


@BUILDS
@pytest.mark.parametrize("flags", [["--arch", "timestral", "--heads", "8", "--mup-base-width", "256"],
                                   ["--arch", "timestral", "--heads", "8", "--mup", "false", "--mup-init-input", "1"],
                                   ["--mup-base-layers", "6"], ["--mup", "true"], ["--completep", "true"],
                                   ["--arch", "timestral", "--heads", "8", "--mup", "true", "--mup-base-width", "200"],
                                   ["--arch", "timestral", "--heads", "8", "--completep", "true", "--mup-base-width",
                                    "200"],
                                   ["--arch", "timestral", "--heads", "8", "--mup", "true", "--mup-base-layers", "0"]])
def test_the_limits_of_the_mup_flags(flags):
    """The flags need --arch timestral, and the base flags need a rule. The base width holds the heads of --heads, each
    a multiple of 4 values for RoPE (200 / 8 = 25). The base has 1 layer or more."""
    with pytest.raises(SystemExit):
        train.parse_args(flags)


@BUILDS
def test_mup_and_completep_exclude_each_other(capsys):
    with pytest.raises(SystemExit):
        train.parse_args(["--arch", "timestral", "--heads", "8", "--mup", "true", "--completep", "true"])
    assert "--mup true and --completep true exclude each other" in capsys.readouterr().err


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
                run(E + L_REP[rep] + list(flags) + CORPUS + ["--save-dir", str(path)])
            finally:
                M.mup_setup, train.parse_args = setup, parse
            folders[key] = path, calls
        return folders[key]
    return folder


@functools.lru_cache(maxsize=None)
def stored(path):
    """The content of a file of a trained run (trained), read one time: the files of the runs do not change. Do not
    change it: copy it first."""
    return torch.load(path, weights_only=False)


def read(path):
    """The content of a file that a test writes, with no cache."""
    return torch.load(path, weights_only=False)


def losses(path):
    with open(path / "t_losses.csv") as f:
        return list(csv.reader(f))


def same_runs(a, b):
    """The losses CSV, the weights (the EMA teacher too, but not the muP record), and the rates, the weight decays and
    the states of AdamW of the 2 run folders are equal bit for bit. Returns the rates and the weight decays of a."""
    assert losses(a) == losses(b) and len(losses(a)) == 3
    weights = [{k: v for k, v in stored(p / "t_final.pth").items() if k != M.MUP_RECORD} for p in (a, b)]
    assert list(weights[0]) == list(weights[1]) and any(k.startswith("teacher_") for k in weights[0])
    assert all(torch.equal(weights[0][k], weights[1][k]) for k in weights[0])
    states = [stored(p / "t_final_optimizer.pth")["optimizer_state_dict"] for p in (a, b)]
    groups = [[(g["lr"], g["weight_decay"], g["eps"], g["params"]) for g in s["param_groups"]] for s in states]
    assert groups[0] == groups[1]
    assert all(torch.equal(states[0]["state"][i][k], states[1]["state"][i][k])
               for i in states[0]["state"] for k in states[0]["state"][i])
    return groups[0]


@pytest.mark.parametrize("rep", [pytest.param("[E]", marks=RUNS_E, id="[E]"),
                                 pytest.param("[E + L_rep]", marks=RUNS_REP, id="[E + L_rep]")])
@pytest.mark.parametrize("rule", RULES)
def test_mup_at_its_base_changes_nothing(rule, rep, trained):
    """The FLAGS of [E] with muP or CompleteP based on [E] against the FLAGS of [E], after 2 steps with the same seed
    and the same batches: the losses CSV, the weights, and AdamW are equal bit for bit (same_runs). Thus each rule
    gives each weight the init, the attention scale, the branch scale, the rate, the weight decay and the AdamW epsilon
    of [E]. The run runs model.mup_setup at the base of [E], and its save also holds the arguments of muP and the rule
    (model.MUP_RECORD)."""
    (plain, no_calls), (mup, calls) = trained(rep), trained(rep, RULES[rule])
    record = dict(BASE_E, rule=rule[2:])
    assert (no_calls, calls) == ([], [record])
    assert M.mup_of(stored(plain / "t_final.pth")) is None and M.mup_of(stored(mup / "t_final.pth")) == record
    assert len(same_runs(plain, mup)) == 1


def built(flags, rule=None):
    """(model, AdamW, args) of train.build with the FLAGS of [E] and ``flags``, from the seed 0, in the precision fp32
    of a head (saved). On the CPU, the autocast to bf16 of the FLAGS does not run, thus the numbers do not change.
    ``rule``: a muP rule in place of the rule of the flags (with_rule)."""
    args = (with_rule(train.parse_args, rule) if rule else train.parse_args)(E + L_REP["[E]"] + list(flags))
    args.precision = "fp32"
    torch.manual_seed(0)
    return (*train.build(args, torch.device("cpu")), args)


@pytest.fixture(scope="module")
def models():
    """models(flags, rule): built(flags, rule), one time for each value of the arguments. The tests only read these
    models (eval mode changes no check), thus the tests of the group share them."""
    cache = {}

    def model(flags, rule=None):
        key = (tuple(flags), rule)
        if key not in cache:
            cache[key] = built(flags, rule)
        return cache[key]
    return model


def fan_in(p):
    return math.prod(p.shape[1:])


def timestral_layers(model):
    layers = [m for m in model.modules() if isinstance(m, TB.TimestralLayer)]
    n = len(model.transformer.encoder_layers)
    assert len(layers) == len(model.transformer.layers) + 2 * n   # the student, then the encoder of the EMA teacher
    return layers


@BUILDS
def test_mup_at_twice_its_base_width(models):
    """[F]: the FLAGS of [E] at width 64 (4 heads of 16) with muP based on [E], against the same model with no muP
    from the same seed. With m the fan-in of a weight over its fan-in in [E] (width 32), the rules of muP:
    - a weight with m > 1 (hidden: 2 for most, 171 / 85 for w3 of the feed-forward net, see W3): the rate 1e-3 / m
      and the weight decay 0.1 m. Each other parameter (a vector, a bias, an input weight that reads the patch, the
      depthwise conv) keeps the rate and the weight decay of [E],
    - the init of the model with no muP (the init 1 at the base), but a bias is sqrt(m) times larger, with m of its
      weight: the bias of the last layer of the patch embedding,
    - the attention scale sqrt(8) / 16 in each layer, from 4 heads of 8 at the base (ATTN_SCALE), and no branch scale:
      2 + 2 layers, as the base. Each group has the AdamW epsilon 1e-8 of no muP.
    The named hidden weights are in each stack: the time attention, the variate attention (layer 1 of the forecaster,
    block 4) and the feed-forward net. w3 is that of the last layer, layer 1 of the forecaster."""
    base, _, _ = models([])
    plain, _, _ = models(F)
    mup, opt, args = models(F + MUP_E)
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
    w3 = dict(mup.named_parameters())["transformer.layers.1.mlp.w3.weight"]
    assert rates[id(w3)] == pytest.approx((1e-3 / W3, 0.1 * W3), rel=1e-12)
    assert {"encoder.output_layer.weight", "transformer.layers.1.attns.1.gate.weight",
            "transformer.encoder_layers.1.attns.0.gate.weight"} | {
        f"transformer.layers.0.{w}.weight" for w in ("attns.0.wQKV", "attns.0.wO", "attns.0.gate", "mlp.w12", "mlp.w3")
    } <= growing
    assert not torch.equal(dict(mup.named_parameters())["encoder.output_layer.bias"], plain_params[
        "encoder.output_layer.bias"])
    assert all(g["eps"] == 1e-8 for g in opt.param_groups)
    for layer in timestral_layers(mup):
        assert layer.attn_scale == ATTN_SCALE
        assert torch.equal(layer.attn_logit_scale, torch.tensor(ATTN_SCALE))
        assert layer.branch_scale is None and not hasattr(layer, "residual_branch_scale")
    assert all(layer.attn_scale is None for layer in timestral_layers(plain))


@RUNS_F
def test_mup_at_twice_its_base_width_trains_as_the_code_before_the_rules(trained):
    """[F] and [F + L_rep]: 2 steps of the FLAGS at width 64 with --mup true based on [E], and with the code before the
    rules (M.PAPER_RULE: the width rules and the branch scale 2 / layers). At the base depth, the 2 runs are equal bit
    for bit (same_runs): their results do not change. Only the muP record has another rule."""
    for rep in L_REP:
        (mup, _), (old, _) = trained(rep, F + MUP_E), trained(rep, F + MUP_E, M.PAPER_RULE)
        assert len(same_runs(mup, old)) > 1
        assert M.mup_of(stored(old / "t_final.pth")) == dict(BASE_E, rule=M.PAPER_RULE)


def branch_calls(monkeypatch):
    """The list of (out, the result) of each later call of TimestralLayer.branch."""
    calls, branch = [], TB.TimestralLayer.branch
    monkeypatch.setattr(TB.TimestralLayer, "branch", lambda self, out: calls.append((out, branch(self, out))) or
                        calls[-1][1])
    return calls


def series():
    """[2, PASS, 1]: 2 random walks about 10."""
    return 10.0 + torch.cumsum(torch.randn(2, PASS, 1, generator=torch.Generator().manual_seed(0)), dim=1)


@BUILDS
@pytest.mark.parametrize("width", ["32", "64"])
def test_depth_mup_at_9_layers(width, models, monkeypatch):
    """[L9] (the rules of [L9-Fixed], at width 32), and the same model at width 64: the FLAGS of [E] at 5 + 5 layers
    with --mup true based on [E] (2 layers), against the same flags with the code before the rules (M.PAPER_RULE), from
    the same seed. Depth-muP multiplies each residual branch of each layer of the 2 stacks and of the EMA teacher by
    sqrt(2 / 5), not 2 / 5: the time attention, the variate attention and the feed-forward net, in the forward pass. The
    rate of each weight matrix of a branch (the attention projections, its gate, the 2 linear layers of the
    feed-forward net) is its rate of the width rules times sqrt(2 / 5). Each other parameter (the norms, the depthwise
    conv, the patch embedding, the query token) keeps its rate of the width rules. The weight decays, the AdamW epsilon
    and the init do not change. The counts: each stack has 5 layers with 5 weight matrices (wQKV, wO, gate, w12, w3),
    and 1 layer with the variate attention and its 3 matrices (block 4 in the encoder, block 8 in the forecaster), thus
    2 (5 x 5 + 3) matrices. In a frozen pass, each layer calls the branch 2 times (the time attention, the feed-forward
    net), and a layer with the variate attention 1 time more: 2 (5 x 2 + 1) calls in the encoder and the
    forecaster."""
    flags = {"32": [], "64": F}[width] + L9 + MUP_E
    mup, opt, args = models(flags)
    old, old_opt, _ = models(flags, M.PAPER_RULE)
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
        assert groups[0][name] == pytest.approx((lr * DEPTH if branch else lr, decay, eps), rel=1e-12, abs=0), name
    assert branch_matrices == 2 * (5 * 5 + 1 * 3)   # wQKV, wO, gate, w12 and w3, and the variate attention of 1 layer
    assert all(layer.branch_scale == DEPTH and torch.equal(layer.residual_branch_scale, torch.tensor(DEPTH))
               for layer in timestral_layers(mup))
    assert all(layer.branch_scale == 2 / 5 for layer in timestral_layers(old))
    calls = branch_calls(monkeypatch)
    frozen_pass(mup.eval(), series())
    assert len(calls) == 2 * (5 * 2 + 1) and all(torch.equal(result, out * DEPTH) for out, result in calls)


def rates_of(model, opt):
    """{name: (rate, weight decay, AdamW epsilon)} of each parameter of the AdamW of the model."""
    return {name: (g["lr"], g["weight_decay"], g["eps"]) for g in opt.param_groups for name in names(model, g)}


@BUILDS
def test_completep_at_twice_its_base_width(models, monkeypatch):
    """[F] with CompleteP: the FLAGS of [E] at width 64 with --completep true based on [E], against --mup true, from
    the same seed. m_N = 2, m_L = 1 (the base depth), and m is the fan-in factor of a weight (171 / 85 for w3, see W3).
    The init, the attention scale, the rates and the weight decays are those of the width rules of --mup (Table 1 of
    CompleteP gives the same rules): the hidden rates 1e-3 / m, the hidden weight decays 0.1 m, the embeddings
    unchanged. The AdamW epsilon 1e-8 of each weight matrix of a block gets 1 / m, and of each other parameter of a
    block (a norm, the depthwise conv) 1 / m_N. The embeddings (the input weights of the patch embedding and their
    biases, the query token, the label tables) get 1 / m_N, and the hidden layer of the patch embedding 1 / m. The 2
    norms out of the blocks keep 1e-8. The backbone has no unembedding (no weight of the class output), thus no output
    multiplier. The base depth gives no branch scale. w3 and the norm of the check are those of the last layer, layer 1
    of the forecaster."""
    captured, rules_of = [], M.mup_rules
    monkeypatch.setattr(M, "mup_rules", lambda *a: captured.append(rules_of(*a)) or captured[-1])
    completep, opt, _ = built(F + COMPLETEP_E)
    mup, mup_opt, _ = models(F + MUP_E)
    assert M.OUTPUT not in {kind for kind, _, _ in captured[0].values()}
    rates, mup_rates = rates_of(completep, opt), rates_of(mup, mup_opt)
    mup_params = dict(mup.named_parameters())
    seen = set()
    for name, p in completep.named_parameters():
        assert torch.equal(p, mup_params[name]), name
        if name.startswith("teacher_"):
            continue
        lr, decay, eps = rates[name]
        assert (lr, decay) == mup_rates[name][:2] and mup_rates[name][2] == 1e-8, name
        if name.startswith(STACKS):
            expected = 1e-8 * lr / 1e-3 if p.dim() == 2 else 1e-8 / 2
        elif name.startswith("encoder.output_layer."):
            expected = 1e-8 / 2
            seen.add(name)
        elif name in ("transformer.encoder_norm.scale", "transformer.forecaster_norm.scale"):
            expected = 1e-8
            seen.add(name)
        else:
            assert name in EMBEDDINGS, name
            expected = 1e-8 / 2
            seen.add(name)
        assert eps == pytest.approx(expected, rel=1e-12, abs=0), name
    assert seen == EMBEDDINGS | {"encoder.output_layer.weight", "encoder.output_layer.bias",
                                 "transformer.encoder_norm.scale", "transformer.forecaster_norm.scale"}
    w3 = "transformer.layers.1.mlp.w3.weight"
    assert rates[w3] == pytest.approx((1e-3 / W3, 0.1 * W3, 1e-8 / W3), rel=1e-12, abs=0)
    assert rates["transformer.layers.1.mlp_norm.scale"] == (1e-3, 0.1, 1e-8 / 2)
    assert all(layer.attn_scale == ATTN_SCALE and layer.branch_scale is None for layer in timestral_layers(completep))


@BUILDS
def test_completep_at_9_layers(models, monkeypatch):
    """[L9] with CompleteP: the FLAGS of [E] at 5 + 5 layers with --completep true based on [E] (2 layers), against the
    code before the rules (M.PAPER_RULE), from the same seed. That code had --mup true only: its model is that of the
    flags of --mup with M.PAPER_RULE (test_depth_mup_at_9_layers), because the rule replaces the rule of the flags. m_L
    = 5 / 2 = 2.5 and m_N = 1. Each residual branch of each layer of the 2 stacks and of the EMA teacher gets the factor
    2 / 5 in the forward pass, as the code before the rules. Each parameter of a block gets the AdamW epsilon 1e-8 /
    2.5. Each other parameter keeps 1e-8. The rates, the weight decays and the init do not change. The count of the
    calls of the branch: that of test_depth_mup_at_9_layers."""
    completep, opt, _ = models(L9 + COMPLETEP_E)
    old, old_opt, _ = models(L9 + MUP_E, M.PAPER_RULE)
    rates, old_rates = rates_of(completep, opt), rates_of(old, old_opt)
    old_params = dict(old.named_parameters())
    for name, p in completep.named_parameters():
        assert torch.equal(p, old_params[name]), name
        if not name.startswith("teacher_"):
            eps = 1e-8 / 2.5 if name.startswith(STACKS) else 1e-8
            assert rates[name][:2] == old_rates[name][:2] == (1e-3, 0.1) and rates[name][2] == eps, name
    assert {rates[n][2] for n in rates if n.startswith(STACKS)} == {1e-8 / 2.5}
    assert all(layer.branch_scale == 2 / 5 for layer in timestral_layers(completep))
    calls = branch_calls(monkeypatch)
    frozen_pass(completep.eval(), series())
    assert len(calls) == 2 * (5 * 2 + 1) and all(torch.equal(result, out * (2 / 5)) for out, result in calls)


@BUILDS
def test_completep_at_twice_its_base_width_and_another_depth_in_each_stack(models):
    """CompleteP with m_N = 2 and m_L != 1 together: the FLAGS of [E] at width 64 with 6 encoder layers and 2
    forecaster layers, with --completep true based on [E] (width 32, 2 layers). Each stack has its m_L: 6 / 2 = 3 in the
    encoder, 1 in the forecaster (9 / 6 and 1 at the full sizes). Each stack has 1 layer with the variate attention
    (block 4 in the encoder, block 8 in the forecaster), as in the 9 + 6 layers of the full sizes. With m the fan-in
    factor of a weight matrix, Table 1 (alpha = 1) gives:
    - the branch factor 1 / m_L: 2 / 6 in the encoder and in the encoder of the EMA teacher, no scale in the forecaster,
    - the rate 1e-3 / m and the weight decay 0.1 m of each weight matrix of a block, with no depth factor. The other
      parameters of a block keep 1e-3 and 0.1,
    - the AdamW epsilon 1e-8 / (m m_L) of each weight matrix of a block, and 1e-8 / (m_N m_L) of each other parameter
      of a block,
    - the AdamW epsilon 1e-8 / m_N of the embeddings, with the rate 1e-3 and the weight decay 0.1."""
    layers = ["--encoder-layers", "6", "--forecaster-layers", "2"]
    completep, opt, _ = models(F + layers + COMPLETEP_E)
    base_params = dict(models(layers)[0].named_parameters())
    rates, m_l, seen = rates_of(completep, opt), dict(zip(STACKS, (6 / 2, 1.0))), set()
    for name, p in completep.named_parameters():
        stack = next((s for s in STACKS if name.startswith(s)), None)
        if stack is not None:
            seen.add(stack)
            m = fan_in(p) / fan_in(base_params[name]) if p.dim() == 2 else 2.0
            lr, decay = (1e-3 / m, 0.1 * m) if p.dim() == 2 else (1e-3, 0.1)
            assert rates[name] == pytest.approx((lr, decay, 1e-8 / (m * m_l[stack])), rel=1e-12, abs=0), name
    assert seen == set(STACKS)
    assert all(rates[name] == pytest.approx((1e-3, 0.1, 1e-8 / 2), rel=1e-12, abs=0) for name in EMBEDDINGS)
    encoder, forecaster = completep.transformer.encoder_layers, completep.transformer.layers
    assert len(encoder) == len(completep.teacher_encoder_layers) == 6 and len(forecaster) == 2
    assert [len(layer.attns) for layer in (*encoder, *forecaster)] == [1, 1, 1, 2, 1, 1, 1, 2]
    assert all(layer.branch_scale == 2 / 6 and torch.equal(layer.residual_branch_scale, torch.tensor(2 / 6))
               for layer in (*encoder, *completep.teacher_encoder_layers))
    assert all(layer.branch_scale is None and not hasattr(layer, "residual_branch_scale") for layer in forecaster)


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


def saved(models, flags, path, record):
    """(the model of train.build with the FLAGS of [E] and ``flags`` in fp32 eval mode, the file ``path`` of its state
    dict). ``record`` "rule": the muP record of the code. "old": a record with no rule, as the code before the rules.
    "none": no record, as the code before the record. The models of the group are shared: each record writes another
    state dict of the same model."""
    model = models(flags)[0].eval()
    state = model.state_dict()
    if record == "old":
        state[M.MUP_RECORD] = old_record()
    elif record == "none":
        del state[M.MUP_RECORD]
    torch.save(state, path)
    return model, path


@BUILDS
@pytest.mark.parametrize("record", ["rule", "old", "none"])
def test_a_save_of_mup_loads_with_its_scales(record, models, tmp_path):
    """[F] (width 64, muP based on [E]): M.load_backbone of its save, as in train_head.py and score.py. The save holds
    the arguments of muP, and the load applies them: each layer gets the attention scale sqrt(8) / 16 of the training
    (ATTN_SCALE), not 1 / sqrt(16) and not the float32 value of its buffer, and the frozen pass is that of the trained
    model bit for bit. A record with no rule (``record`` "old", the code before the rules) at the base depth is the
    model of --mup true: it loads as --mup true. A save with no muP arguments ("none": a save of the code before them)
    loads as before: the scales of its float32 buffers. In the frozen pass, the first 20 values of row 1 are NaN: 1
    patch with no observed value, then 1 patch with 12 (the first 70 of 256 values at the full sizes: 4 patches with no
    observed value, then 1 patch with 10)."""
    model, path = saved(models, F + MUP_E, tmp_path / "f.pth", record)
    loaded = M.load_backbone(path)
    scale = ATTN_SCALE if record != "none" else float(torch.tensor(ATTN_SCALE))
    assert all(layer.attn_scale == scale and layer.branch_scale is None for layer in timestral_layers(loaded))
    assert M.mup_of(loaded.state_dict()) == (RECORD_E if record != "none" else None)
    x = 10.0 + torch.cumsum(torch.randn(3, PASS, 1, generator=torch.Generator().manual_seed(0)), dim=1)
    x[1, :20] = math.nan
    for a, b in zip(frozen_pass(model, x), frozen_pass(loaded, x)):
        assert torch.equal(a, b)


@BUILDS
@pytest.mark.parametrize("rule, scale", [("--mup", DEPTH), ("--completep", 2 / 5)])
def test_a_save_at_9_layers_loads_with_its_branch_scale(rule, scale, models, tmp_path):
    """--mup true and --completep true at 5 + 5 layers (based on 2 layers): the load reads the rule of the save. It
    gives each layer the branch scale of the rule, sqrt(2 / 5) or 2 / 5, and the frozen pass of the trained model bit
    for bit."""
    model, path = saved(models, L9 + RULES[rule], tmp_path / "f.pth", "rule")
    loaded = M.load_backbone(path)
    assert M.mup_of(loaded.state_dict()) == dict(BASE_E, rule=rule[2:])
    assert all(layer.branch_scale == scale for layer in timestral_layers(loaded))
    for a, b in zip(frozen_pass(model, series()), frozen_pass(loaded, series())):
        assert torch.equal(a, b)


@BUILDS
def test_an_old_save_at_another_depth_stops(models, tmp_path):
    """[L9]: a record with no rule (the code before the rules) at 5 + 5 layers with the base 2. That code mixed the muP
    width rules with the residual scale 2 / 5 of CompleteP, and no flag gives its model. Thus the load (train_head.py,
    score.py) and a --resume stop with the error. The training state of the resume: train.save of the model and its
    AdamW, as at step 2 of a run."""
    _, path = saved(models, L9 + MUP_E, tmp_path / "f.pth", "old")
    with pytest.raises(ValueError, match="has no rule.*no flag gives this model"):
        M.load_backbone(path)
    model, opt, args = models(L9 + MUP_E)
    train.save(str(tmp_path / "state.pth"), model, opt, 2, [0, 0], [], args)
    shutil.copy(tmp_path / "state_optimizer.pth", tmp_path / "f_optimizer.pth")
    with pytest.raises(ValueError, match="has no rule.*no flag gives this model"):
        run(E + L_REP["[E]"] + L9 + MUP_E + CORPUS + ["--steps", "3", "--save-dir", str(tmp_path / "run"),
                                                      "--resume", str(path)])


@RUNS_E
def test_a_resume_needs_the_mup_flags_of_its_save(trained, tmp_path):
    """--resume of a save of muP based on [E] with other muP flags stops before the stream starts: another base width
    (16 in place of 32), another init, or no muP. With the muP flags of the save, the resume runs. A save with no muP
    arguments (a save of the code before them) and a record with no rule at the base depth (the code before the rules)
    resume as before, and the saves of the resumed run hold the muP arguments of the command."""
    folder, _ = trained("[E]", MUP_E)
    resume = E + L_REP["[E]"] + CORPUS + ["--steps", "3", "--save-dir", str(tmp_path), "--resume",
                                          str(folder / "t_final.pth")]
    other = {"--mup-base-width": "16", "--mup-init-input": "0.5"}
    for flag, value in other.items():
        flags = list(MUP_E)
        flags[flags.index(flag) + 1] = value
        with pytest.raises(SystemExit, match=f"the save has {flag} .*, and the command has {flag} {value}"):
            run(resume + flags)
    with pytest.raises(SystemExit, match="the save has --mup true, and the command has --mup false"):
        run(resume)
    run(resume + MUP_E)
    assert M.mup_of(read(tmp_path / "t_final.pth")) == RECORD_E
    for record in ("none", "old"):
        old = tmp_path / record
        old.mkdir()
        state = dict(stored(folder / "t_final.pth"))
        if record == "none":
            del state[M.MUP_RECORD]
        else:
            state[M.MUP_RECORD] = old_record()
        torch.save(state, old / "t_final.pth")
        shutil.copy(folder / "t_final_optimizer.pth", old / "t_final_optimizer.pth")
        run(E + L_REP["[E]"] + CORPUS + ["--steps", "3", "--save-dir", str(old / "run"), "--resume",
                                         str(old / "t_final.pth")] + MUP_E)
        assert M.mup_of(read(old / "run" / "t_final.pth")) == RECORD_E


@RUNS_REP
def test_a_resume_with_another_rule_stops(trained, tmp_path):
    """A save of --mup true resumed with --completep true, and a save of --completep true resumed with --mup true, stop
    before the stream starts. A record with no rule at the base depth (the code before the rules) is --mup true: a
    resume of it with --completep true stops. With the rule of the save, a resume of --completep true runs, and its
    saves keep the rule and the AdamW epsilons. The saves are those of [E + L_rep]: the loss does not change the muP
    flags of a save."""
    flags_rep = E + L_REP["[E + L_rep]"] + CORPUS
    mup, completep = trained("[E + L_rep]", MUP_E)[0], trained("[E + L_rep]", COMPLETEP_E)[0]
    old = tmp_path / "old"
    old.mkdir()
    state = dict(stored(mup / "t_final.pth"))
    state[M.MUP_RECORD] = old_record()
    torch.save(state, old / "t_final.pth")
    shutil.copy(mup / "t_final_optimizer.pth", old / "t_final_optimizer.pth")
    flags = {"--mup": "--mup true --completep false", "--completep": "--mup false --completep true"}
    for folder, saved_rule, rule in ((mup, "--mup", "--completep"), (completep, "--completep", "--mup"),
                                     (old, "--mup", "--completep")):
        with pytest.raises(SystemExit, match=f"the save has {flags[saved_rule]}, and the command has {flags[rule]}"):
            run(flags_rep + RULES[rule] + ["--steps", "3", "--save-dir", str(tmp_path / "run"), "--resume",
                                           str(folder / "t_final.pth")])
    run(flags_rep + COMPLETEP_E + ["--steps", "3", "--save-dir", str(tmp_path / "next"), "--resume",
                                   str(completep / "t_final.pth")])
    assert M.mup_of(read(tmp_path / "next" / "t_final.pth")) == dict(BASE_E, rule=M.COMPLETEP_RULE)


@RUNS_REP
@pytest.mark.parametrize("flags", [[], MUP_E], ids=["no muP", "the code before the record"])
def test_a_save_with_no_mup_record_does_not_resume_with_completep(flags, trained, tmp_path):
    """A save with no muP record: a save of no muP, or a save of muP of the code before the record. No code before
    --completep had CompleteP, thus a --resume of this save with --completep true stops. With --mup true, it resumes as
    before (test_a_resume_needs_the_mup_flags_of_its_save). The saves are those of [E + L_rep]."""
    folder = trained("[E + L_rep]", flags)[0]
    state = dict(stored(folder / "t_final.pth"))
    state.pop(M.MUP_RECORD, None)
    torch.save(state, tmp_path / "t_final.pth")
    shutil.copy(folder / "t_final_optimizer.pth", tmp_path / "t_final_optimizer.pth")
    text = r"the save has --completep \(no record\), and the command has --completep true"
    with pytest.raises(SystemExit, match=text):
        run(E + L_REP["[E + L_rep]"] + CORPUS + COMPLETEP_E + ["--steps", "3", "--save-dir", str(tmp_path / "run"),
                                                               "--resume", str(tmp_path / "t_final.pth")])
