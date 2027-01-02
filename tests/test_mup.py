"""muP of the Timestral backbone (#513): 2 rules that exclude each other. --mup true: the width rules of muP (Tensor
Programs V, Adam) and the depth rule of Depth-muP (Tensor Programs VI). --completep true: CompleteP. Both read the base
of --mup-base-width, --mup-base-layers, --mup-init-input and --mup-init-output, with the defaults train.MUP. Our
backbone keeps the muP of the paper runs (M.PAPER_RULE): the width rules and the residual scale base / layers.

The tests run the FLAGS of run [E] on the CPU, at a small size (#534): width 16 (2 heads of 8), 2 + 2 layers, 6 rows
of 48 values (3 patches) and 2 steps, with the corpus of tests/data. The ramp of the EMA momentum ends at 1 at the last
step, thus the EMA teacher moves at step 1. The base of muP is this model, with the init 1 at the base: at its shapes,
muP changes nothing, thus the FLAGS with muP give the losses and the weights of the FLAGS with no muP bit for bit. [F]
has twice the base width (32, 2 heads of 16, as 512 / 256 in the run [F]): muP sets the init, the attention scale, the
rate and the weight decay of each weight from the base width. At 5 + 5 layers, 2.5 times the base depth ([L9-Fixed]
has 9 / 6), Depth-muP multiplies each residual branch and the rate of each weight matrix of a branch by sqrt(2 / 5).
The rules read only these ratios and the head sizes. 2 heads: the attention scale reads the head size width / heads,
not the width. The 6 rows hold the 4 kinds of rows of the FLAGS: 2 forked ARMA rows, 1 composite row, 1 crossfade
row, and 2 real rows (the largest draw of the corpus). With 3 patches, a forecast block of 2 patches has a second
patch. Block 4 of the model has the variate attention: layer 1 of the forecaster at 2 + 2, layer 0 at 3 + 3, and
layer 3 of the encoder and of the EMA teacher at 4 + 4 (the width test of muP), 5 + 5 (test_depth_mup_at_9_layers,
test_completep_at_9_layers and the load of a save) and 5 + 2 (CompleteP at another depth in each stack). With the
seed 1577, the composite row of the first batch of a run has all its parts off (choice 0) and an ARMA polynomial of 1
root, and that of the second batch (step 2, and the first batch of a resume after step 1) has all its parts off
(choice 1 or 2): the branches of data.composite_row and data.root_polynomial that the old runs of 64 rows reached."""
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
from sizes import small_sizes  # noqa: E402,F401  (a fixture: each training of the file at the sizes SMALL)

DATA = Path(__file__).resolve().parent / "data"
CORPUS = ["--data-root", str(DATA / "corpus"), "--data-index", str(DATA / "index.json.gz")]
# The FLAGS of [E] (window 32,768, 6 + 6 layers, width 256, 8 heads of 32) at the small size of the docstring. The
# rate of each step is 1e-3 (the warmup of 1 step ends before it), thus each weight moves at each step.
E = ["--arch", "timestral", "--query-tokens", "--ema-schedule", "ramp", "--window", "48", "--forecast-block", "2",
     "--batch-size", "6", "--covariates", "--arma-ratio", "0.3", "--composite-ratio", "0.2", "--crossfade-ratio", "0.2",
     "--mixup-p", "0.3", "--seed", "1577", "--steps", "1", "--lr", "1e-3", "--warmup", "1", "--schedule", "constant",
     "--width", "16", "--heads", "2", "--encoder-layers", "2", "--forecaster-layers", "2", "--patch", "16",
     "--late-queries", "off", "--latent-sphere", "true", "--device", "cpu", "--log-every", "1", "--save-every", "1000",
     "--save-at", "", "--run-name", "t"]
L_REP = {"[E]": ["--rep-weight", "0"], "[E + L_rep]": ["--rep-weight", "1", "--rep-positive", "constant"]}
# The runs of the fixture trained: 2 steps, and the save of step 1 that the resumes read. The ramp of the EMA momentum
# ends at 1 at the last step: at step 1 of 2 the momentum is 0.999975, thus the teacher moves.
TRAINED = ["--steps", "2", "--save-at", "1"]
MUP_E = ["--mup", "true", "--mup-base-width", "16", "--mup-base-layers", "2", "--mup-init-input", "1",
         "--mup-init-output", "1"]   # muP with [E] as its base
BASE_E = dict(base_width=16, base_layers=2, init_input=1.0, init_output=1.0)
RECORD_E = dict(BASE_E, rule=M.MUP_RULE)   # the muP arguments of a save of --mup true based on [E]
COMPLETEP_E = ["--completep", "true"] + MUP_E[2:]   # CompleteP with [E] as its base
RULES = {"--mup": MUP_E, "--completep": COMPLETEP_E}
F = ["--width", "32"]
L9 = ["--encoder-layers", "3", "--forecaster-layers", "3"]
STACKS = ("transformer.encoder_layers.", "transformer.layers.")
# The embeddings of CompleteP: the input weights of the patch embedding and their biases, the query token, the labels
EMBEDDINGS = {f"encoder.{w}.{k}" for w in ("hidden_layer", "residual_layer") for k in ("weight", "bias")} | {
    "transformer.forecast_query", "freq_embedding.embedding.weight", "seasonality_embedding.embedding.weight"}
# The attention scale of [F]: sqrt(the base head size 8) / the head size 16. Its float32 value is another number.
ATTN_SCALE = math.sqrt(8) / 16
# w3 of the feed-forward net reads round(8 * width / 3) values: 85 at width 32 and 43 at width 16, thus its fan-in
# factor m is 85 / 43, not 2. The last layer of the forecaster has the index 1.
W3, W3_M = "transformer.layers.1.mlp.w3.weight", 85 / 43
SHUFFLE = 8   # the draws of the shuffle buffer of the stream (data.SHUFFLE_WINDOWS)
RUNS = pytest.mark.group("runs")   # the tests that read the training runs of the module fixture trained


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


def test_the_mup_flags():
    """The 4 base flags and the rule set the arguments of model.mup_setup. With no base flag, the base of the code
    before these flags (train.MUP). Our backbone has the rule of the paper runs, and --loss values has no muP."""
    assert train.mup_arguments(train.parse_args(["--arch", "timestral", "--heads", "2"] + MUP_E)) == RECORD_E
    args = train.parse_args(["--arch", "timestral", "--heads", "8", "--mup", "true"])
    assert train.mup_arguments(args) == dict(train.MUP, rule=M.MUP_RULE)
    assert train.MUP == dict(base_width=64, base_layers=3, init_input=0.3, init_output=0.0)
    args = train.parse_args(["--arch", "timestral", "--heads", "2"] + COMPLETEP_E)
    assert train.mup_arguments(args) == dict(BASE_E, rule=M.COMPLETEP_RULE)
    assert train.mup_arguments(train.parse_args([])) == dict(train.MUP, rule=M.PAPER_RULE)
    assert train.parse_args(["--loss", "values"]).mup_rule is None
    assert train.parse_args(["--arch", "timestral"]).mup_rule is None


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
    """trained(rep, flags, rule): (the folder of the 2 steps of [E] or [E + L_rep] with ``flags`` (TRAINED), the keyword
    arguments of each call of model.mup_setup of the run). ``rule``: a muP rule in place of the rule of the flags
    (with_rule). Each run trains one time, and the tests read its files."""
    folders = {}

    def folder(rep, flags=(), rule=None):
        key = (rep, tuple(flags), rule)
        if key not in folders:
            path, calls, setup, parse = tmp_path_factory.mktemp("run"), [], M.mup_setup, train.parse_args
            M.mup_setup = lambda *a, **k: calls.append(k) or setup(*a, **k)
            train.parse_args = with_rule(parse, rule) if rule else parse
            try:
                run(E + L_REP[rep] + list(flags) + CORPUS + TRAINED + ["--save-dir", str(path)])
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


def losses(path):
    with open(path / "t_losses.csv") as f:
        return list(csv.reader(f))


def same_runs(a, b):
    """The losses CSV of the 2 steps, the weights (the EMA teacher too, but not the muP record), and the rates, the
    weight decays and the states of AdamW of the 2 run folders are equal bit for bit. The teacher moves at step 1: its
    momentum is below 1. Returns the rates and the weight decays of a."""
    rows = losses(a)
    assert rows == losses(b) and len(rows) == 3 and float(rows[1][rows[0].index("ema_tau")]) < 1
    weights = [{k: v for k, v in stored(p / "t_final.pth").items() if k != M.MUP_RECORD} for p in (a, b)]
    assert list(weights[0]) == list(weights[1]) and any(k.startswith("teacher_") for k in weights[0])
    assert all(torch.equal(weights[0][k], weights[1][k]) for k in weights[0])
    states = [stored(p / "t_final_optimizer.pth")["optimizer_state_dict"] for p in (a, b)]
    groups = [[(g["lr"], g["weight_decay"], g["eps"], g["params"]) for g in s["param_groups"]] for s in states]
    assert groups[0] == groups[1]
    assert all(torch.equal(states[0]["state"][i][k], states[1]["state"][i][k])
               for i in states[0]["state"] for k in states[0]["state"][i])
    return groups[0]


@RUNS
@pytest.mark.parametrize("rep", L_REP)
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
    """[F]: the FLAGS of [E] at width 32 (2 heads of 16) with muP based on [E], against the same model with no muP
    from the same seed. The 3 models and the base of muP have 4 + 4 layers, thus block 4 (layer 3 of the encoder and
    of its EMA teacher) and block 8 (layer 3 of the forecaster) have the variate attention, as [E] at 6 + 6 layers
    before #534. With m the fan-in of a weight over its fan-in in [E] (width 16), the rules of muP:
    - a weight with m > 1 (hidden: 2 for most, 85 / 43 for w3 of the feed-forward net): the rate 1e-3 / m and the
      weight decay 0.1 m. Each other parameter (a vector, a bias, an input weight that reads the patch, the depthwise
      conv) keeps the rate and the weight decay of [E],
    - the init of the model with no muP (the init 1 at the base), but a bias is sqrt(m) times larger, with m of its
      weight: the bias of the last layer of the patch embedding,
    - the attention scale sqrt(8) / 16 in each layer, from 2 heads of 8 at the base, and no branch scale: 4 + 4
      layers, as the base. Each group has the AdamW epsilon 1e-8 of no muP."""
    layers = ["--encoder-layers", "4", "--forecaster-layers", "4"]
    base, _, _ = built(layers)
    plain, _, _ = built(F + layers)
    mup, opt, args = built(F + layers + MUP_E + ["--mup-base-layers", "4"])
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
    w3 = dict(mup.named_parameters())[W3]
    assert rates[id(w3)] == pytest.approx((1e-3 / W3_M, 0.1 * W3_M), rel=1e-12)
    assert {"encoder.output_layer.weight", "transformer.encoder_layers.3.attns.1.gate.weight",
            "transformer.layers.3.attns.1.gate.weight"} | {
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


@RUNS
def test_mup_at_twice_its_base_width_trains_as_the_code_before_the_rules(trained):
    """[F] and [F + L_rep]: 2 steps of the FLAGS at twice the base width with --mup true based on [E], and with the code
    before the rules (M.PAPER_RULE: the width rules and the branch scale base / layers). At the base depth, the 2 runs
    are equal bit for bit (same_runs): their results do not change. Only the muP record has another rule."""
    for rep in L_REP:
        (mup, _), (old, _) = trained(rep, F + MUP_E), trained(rep, F + MUP_E, M.PAPER_RULE)
        assert len(same_runs(mup, old)) > 1
        assert M.mup_of(stored(old / "t_final.pth")) == dict(BASE_E, rule=M.PAPER_RULE)


@pytest.mark.parametrize("width", ["16", "32"])
def test_depth_mup_at_9_layers(width, monkeypatch):
    """[L9-Fixed] (the base width 16), and the same model at twice the base width: the FLAGS of [E] at 5 + 5 layers with
    --mup true based on [E], against the same flags with the code before the rules (M.PAPER_RULE), from the same seed.
    5 + 5 layers: block 4 (layer 3 of the encoder and of the EMA teacher) and block 8 (layer 2 of the forecaster) have
    the variate attention, as the encoder, the teacher and the forecaster of [L9-Fixed] (9 + 9 layers), and the depth
    ratio 5 / 2 is no integer, as 9 / 6. Depth-muP multiplies each residual branch of each layer of the 2 stacks
    and of the EMA teacher by sqrt(2 / 5), not 2 / 5: the time attention, the variate attention and the feed-forward
    net, in the forward pass. The rate of each weight matrix of a branch (the attention projections, its gate, the 2
    linear layers of the feed-forward net) is its rate of the width rules times sqrt(2 / 5). Each other parameter (the
    norms, the depthwise conv, the patch embedding, the query token) keeps its rate of the width rules. The weight
    decays, the AdamW epsilon and the init do not change. The counts: 5 weight matrices and 2 branches (the time
    attention, the feed-forward net) in each of the 5 + 5 layers, and 3 weight matrices and 1 branch for each of the 2
    variate attentions of the student."""
    layers, depth = ["--encoder-layers", "5", "--forecaster-layers", "5"], math.sqrt(2 / 5)
    mup, opt, args = built(["--width", width] + layers + MUP_E)
    old, old_opt, _ = built(["--width", width] + layers + MUP_E, M.PAPER_RULE)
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
        assert groups[0][name] == pytest.approx((lr * depth if branch else lr, decay, eps), rel=1e-12, abs=0), name
    assert branch_matrices == 2 * 5 * 5 + 2 * 3
    # the layers of the encoder, of the forecaster and of the teacher
    assert [len(layer.attns) for layer in timestral_layers(mup)] == [1, 1, 1, 2, 1] + [1, 1, 2, 1, 1] + [1, 1, 1, 2, 1]
    assert all(layer.branch_scale == depth and torch.equal(layer.residual_branch_scale, torch.tensor(depth))
               for layer in timestral_layers(mup))
    assert all(layer.branch_scale == 2 / 5 for layer in timestral_layers(old))
    calls, branch = [], TB.TimestralLayer.branch
    monkeypatch.setattr(TB.TimestralLayer, "branch", lambda self, out: calls.append((out, branch(self, out))) or
                        calls[-1][1])
    x = 10.0 + torch.cumsum(torch.randn(2, 48, 1, generator=torch.Generator().manual_seed(0)), dim=1)
    frozen_pass(mup.eval(), x)
    assert len(calls) == 2 * 5 * 2 + 2 and all(torch.equal(result, out * depth) for out, result in calls)


def rates_of(model, opt):
    """{name: (rate, weight decay, AdamW epsilon)} of each parameter of the AdamW of the model."""
    return {name: (g["lr"], g["weight_decay"], g["eps"]) for g in opt.param_groups for name in names(model, g)}


def test_completep_at_twice_its_base_width(monkeypatch):
    """[F] with CompleteP: the FLAGS of [E] at width 32 with --completep true based on [E], against --mup true, from
    the same seed. m_N = 2, m_L = 1 (the base depth), and m is the fan-in factor of a weight (85 / 43 for w3). The
    init, the attention scale, the rates and the weight decays are those of the width rules of --mup (Table 1 of
    CompleteP gives the same rules): the hidden rates 1e-3 / m, the hidden weight decays 0.1 m, the embeddings
    unchanged. The AdamW epsilon 1e-8 of each weight matrix of a block gets 1 / m, and of each other parameter of a
    block (a norm, the depthwise conv) 1 / m_N. The embeddings (the input weights of the patch embedding and their
    biases, the query token, the label tables) get 1 / m_N, and the hidden layer of the patch embedding 1 / m. The 2
    norms out of the blocks keep 1e-8. The backbone has no unembedding (no weight of the class output), thus no output
    multiplier. The base depth gives no branch scale."""
    captured, rules_of = [], M.mup_rules
    monkeypatch.setattr(M, "mup_rules", lambda *a: captured.append(rules_of(*a)) or captured[-1])
    completep, opt, _ = built(F + COMPLETEP_E)
    mup, mup_opt, _ = built(F + MUP_E)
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
    assert rates[W3] == pytest.approx((1e-3 / W3_M, 0.1 * W3_M, 1e-8 / W3_M), rel=1e-12, abs=0)
    assert rates["transformer.layers.1.mlp_norm.scale"] == (1e-3, 0.1, 1e-8 / 2)
    assert all(layer.attn_scale == ATTN_SCALE and layer.branch_scale is None for layer in timestral_layers(completep))


def test_completep_at_9_layers(monkeypatch):
    """[L9] with CompleteP: the FLAGS of [E] at 5 + 5 layers with --completep true based on [E], against the code before
    the rules (M.PAPER_RULE), from the same seed. At 5 + 5 layers, layer 3 of the encoder and of the EMA teacher and
    layer 2 of the forecaster have the variate attention, as the 3 stacks of [L9] (9 + 9 layers). m_L = 5 / 2 is no
    integer, as 9 / 6 of [L9], and m_N = 1. Each residual branch of each layer of the 2 stacks and of the EMA teacher gets the
    factor 2 / 5 in the forward pass, as the code before the rules: the time attention, the variate attention and the
    feed-forward net. Each parameter of a block gets the AdamW epsilon 1e-8 / 2.5. Each other parameter keeps 1e-8. The
    rates, the weight decays and the init do not change."""
    layers = ["--encoder-layers", "5", "--forecaster-layers", "5"]
    completep, opt, _ = built(layers + COMPLETEP_E)
    old, old_opt, _ = built(layers + COMPLETEP_E, M.PAPER_RULE)
    rates, old_rates = rates_of(completep, opt), rates_of(old, old_opt)
    old_params = dict(old.named_parameters())
    for name, p in completep.named_parameters():
        assert torch.equal(p, old_params[name]), name
        if not name.startswith("teacher_"):
            eps = 1e-8 / 2.5 if name.startswith(STACKS) else 1e-8
            assert rates[name][:2] == old_rates[name][:2] == (1e-3, 0.1) and rates[name][2] == eps, name
    assert {rates[n][2] for n in rates if n.startswith(STACKS)} == {1e-8 / 2.5}
    # the layers of the encoder, of the forecaster and of the teacher
    assert [len(layer.attns) for layer in timestral_layers(completep)] == [1, 1, 1, 2, 1] + [1, 1, 2, 1, 1] + [
        1, 1, 1, 2, 1]
    assert all(layer.branch_scale == 2 / 5 for layer in timestral_layers(completep))
    calls, branch = [], TB.TimestralLayer.branch
    monkeypatch.setattr(TB.TimestralLayer, "branch", lambda self, out: calls.append((out, branch(self, out))) or
                        calls[-1][1])
    x = 10.0 + torch.cumsum(torch.randn(2, 48, 1, generator=torch.Generator().manual_seed(0)), dim=1)
    frozen_pass(completep.eval(), x)
    assert len(calls) == 2 * 5 * 2 + 2 and all(torch.equal(result, out * (2 / 5)) for out, result in calls)


def test_completep_at_twice_its_base_width_and_another_depth_in_each_stack():
    """CompleteP with m_N = 2 and m_L != 1 together: the FLAGS of [E] at width 32 with 5 encoder layers and 2
    forecaster layers, with --completep true based on [E] (width 16, 2 layers). Layer 3 of the encoder and of the EMA
    teacher has the variate attention, as the encoder of 9 layers before #534. Each stack has its m_L: 5 / 2 in the
    encoder, 1 in the forecaster. With m the fan-in factor of a weight matrix, Table 1 (alpha = 1) gives:
    - the branch factor 1 / m_L: 2 / 5 in the encoder and in the encoder of the EMA teacher, no scale in the forecaster,
    - the rate 1e-3 / m and the weight decay 0.1 m of each weight matrix of a block, with no depth factor. The other
      parameters of a block keep 1e-3 and 0.1,
    - the AdamW epsilon 1e-8 / (m m_L) of each weight matrix of a block, and 1e-8 / (m_N m_L) of each other parameter
      of a block,
    - the AdamW epsilon 1e-8 / m_N of the embeddings, with the rate 1e-3 and the weight decay 0.1."""
    layers = ["--encoder-layers", "5", "--forecaster-layers", "2"]
    completep, opt, _ = built(F + layers + COMPLETEP_E)
    base_params = dict(built(layers)[0].named_parameters())
    rates, m_l, seen = rates_of(completep, opt), dict(zip(STACKS, (5 / 2, 1.0))), set()
    for name, p in completep.named_parameters():
        stack = next((s for s in STACKS if name.startswith(s)), None)
        if stack is not None:
            seen.add(stack)
            m = fan_in(p) / fan_in(base_params[name]) if p.dim() == 2 else 2.0
            lr, decay = (1e-3 / m, 0.1 * m) if p.dim() == 2 else (1e-3, 0.1)
            assert rates[name] == pytest.approx((lr, decay, 1e-8 / (m * m_l[stack])), rel=1e-12, abs=0), name
    assert seen == set(STACKS)
    assert all(rates[name] == pytest.approx((1e-3, 0.1, 1e-8 / 2), rel=1e-12, abs=0) for name in EMBEDDINGS)
    encoder, teacher, forecaster = (completep.transformer.encoder_layers, completep.teacher_encoder_layers,
                                    completep.transformer.layers)
    assert [len(layer.attns) for layer in (*encoder, *teacher, *forecaster)] == [1, 1, 1, 2, 1] * 2 + [1, 1]
    assert all(layer.branch_scale == 2 / 5 and torch.equal(layer.residual_branch_scale, torch.tensor(2 / 5))
               for layer in (*encoder, *teacher))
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
    """[F] (width 32, muP based on [E]): M.load_backbone of its save, as in train_head.py and score.py. The save holds
    the arguments of muP, and the load applies them: each layer gets the attention scale sqrt(8) / 16 of the training,
    not 1 / sqrt(16) and not the float32 value of its buffer, and the frozen pass is that of the trained model bit for
    bit. A record with no rule (``record`` "old", the code before the rules) at the base depth is the model of --mup
    true: it loads as --mup true. A save with no muP arguments ("none": a save of the code before them) loads as
    before: the scales of its float32 buffers. Row 1 of the pass has no value in its first patch and in 4 values of
    its second patch."""
    model, path = saved(F + MUP_E, tmp_path, record)
    loaded = M.load_backbone(path)
    scale = ATTN_SCALE if record != "none" else float(torch.tensor(ATTN_SCALE))
    assert all(layer.attn_scale == scale and layer.branch_scale is None for layer in timestral_layers(loaded))
    assert M.mup_of(loaded.state_dict()) == (RECORD_E if record != "none" else None)
    x = 10.0 + torch.cumsum(torch.randn(3, 48, 1, generator=torch.Generator().manual_seed(0)), dim=1)
    x[1, :20] = math.nan
    for a, b in zip(frozen_pass(model, x), frozen_pass(loaded, x)):
        assert torch.equal(a, b)


@pytest.mark.parametrize("rule, scale", [("--mup", math.sqrt(2 / 5)), ("--completep", 2 / 5)])
def test_a_save_at_9_layers_loads_with_its_branch_scale(rule, scale, tmp_path):
    """--mup true and --completep true at 5 + 5 layers: the depth ratio 5 / 2 is no integer, as 9 / 6 before #534, and
    layer 3 of the encoder and of its EMA teacher and layer 2 of the forecaster have the variate attention. The load
    reads the rule of the save. It gives each layer the branch scale of the rule, sqrt(2 / 5) or 2 / 5, and the frozen
    pass of the trained model bit for bit."""
    model, path = saved(["--encoder-layers", "5", "--forecaster-layers", "5"] + RULES[rule], tmp_path, "rule")
    loaded = M.load_backbone(path)
    assert M.mup_of(loaded.state_dict()) == dict(BASE_E, rule=rule[2:])
    # the layers of the encoder, of the forecaster and of the teacher
    assert [len(layer.attns) for layer in timestral_layers(loaded)] == [1, 1, 1, 2, 1] + [1, 1, 2, 1, 1] + [
        1, 1, 1, 2, 1]
    assert all(layer.branch_scale == scale for layer in timestral_layers(loaded))
    x = 10.0 + torch.cumsum(torch.randn(2, 48, 1, generator=torch.Generator().manual_seed(0)), dim=1)
    for a, b in zip(frozen_pass(model, x), frozen_pass(loaded, x)):
        assert torch.equal(a, b)


@RUNS
def test_an_old_save_at_another_depth_stops(trained, tmp_path):
    """[L9]: a record with no rule (the code before the rules) at 3 + 3 layers with the base 2. That code mixed the muP
    width rules with the residual scale 2 / 3 of CompleteP, and no flag gives its model. Thus the load (train_head.py,
    score.py) and a --resume stop with the error. The AdamW state of the resume comes from the run of [E] with muP:
    the stop comes before the resume reads it."""
    _, path = saved(L9 + MUP_E, tmp_path, "old")
    with pytest.raises(ValueError, match="has no rule.*no flag gives this model"):
        M.load_backbone(path)
    folder, _ = trained("[E]", MUP_E)
    shutil.copy(folder / "t_0k_optimizer.pth", tmp_path / "f_optimizer.pth")
    with pytest.raises(ValueError, match="has no rule.*no flag gives this model"):
        run(E + L_REP["[E]"] + L9 + MUP_E + CORPUS + ["--steps", "2", "--save-dir", str(tmp_path / "run"), "--resume",
                                                      str(path)])


@RUNS
def test_a_resume_needs_the_mup_flags_of_its_save(trained, tmp_path):
    """--resume of a save of muP based on [E] with other muP flags stops before the stream starts: another base width,
    another init, or no muP. With the muP flags of the save, the resume runs. A save with no muP arguments (a save of
    the code before them) and a record with no rule at the base depth (the code before the rules) resume as before,
    and the saves of the resumed run hold the muP arguments of the command. The resume with the flags of the save
    trains steps 2 and 3: a later step of a run with covariates, and a second row of its losses CSV. The other resumes
    train step 2."""
    folder, _ = trained("[E]", MUP_E)
    resume = E + L_REP["[E]"] + CORPUS + ["--steps", "3", "--save-dir", str(tmp_path), "--resume",
                                          str(folder / "t_0k.pth")]
    other = {"--mup-base-width": "128", "--mup-init-input": "0.5"}
    for flag, value in other.items():
        flags = list(MUP_E)
        flags[flags.index(flag) + 1] = value
        with pytest.raises(SystemExit, match=f"the save has {flag} .*, and the command has {flag} {value}"):
            run(resume + flags)
    with pytest.raises(SystemExit, match="the save has --mup true, and the command has --mup false"):
        run(resume)
    run(resume + MUP_E)
    assert M.mup_of(torch.load(tmp_path / "t_final.pth")) == RECORD_E
    for record in ("none", "old"):
        old = tmp_path / record
        old.mkdir()
        state = dict(stored(folder / "t_0k.pth"))
        if record == "none":
            del state[M.MUP_RECORD]
        else:
            state[M.MUP_RECORD] = old_record()
        torch.save(state, old / "t_final.pth")
        shutil.copy(folder / "t_0k_optimizer.pth", old / "t_final_optimizer.pth")
        run(E + L_REP["[E]"] + CORPUS + ["--steps", "2", "--save-dir", str(old / "run"), "--resume",
                                         str(old / "t_final.pth")] + MUP_E)
        assert M.mup_of(torch.load(old / "run" / "t_final.pth")) == RECORD_E


@RUNS
def test_a_resume_with_another_rule_stops(trained, tmp_path):
    """A save of --mup true resumed with --completep true, and a save of --completep true resumed with --mup true, stop
    before the stream starts. A record with no rule at the base depth (the code before the rules) is --mup true: a
    resume of it with --completep true stops. With the rule of the save, a resume of --completep true runs, and its
    saves keep the rule and the AdamW epsilons."""
    mup, completep = trained("[E]", MUP_E)[0], trained("[E]", COMPLETEP_E)[0]
    old = tmp_path / "old"
    old.mkdir()
    state = dict(stored(mup / "t_0k.pth"))
    state[M.MUP_RECORD] = old_record()
    torch.save(state, old / "t_0k.pth")
    shutil.copy(mup / "t_0k_optimizer.pth", old / "t_0k_optimizer.pth")
    flags = {"--mup": "--mup true --completep false", "--completep": "--mup false --completep true"}
    for folder, saved_rule, rule in ((mup, "--mup", "--completep"), (completep, "--completep", "--mup"),
                                     (old, "--mup", "--completep")):
        with pytest.raises(SystemExit, match=f"the save has {flags[saved_rule]}, and the command has {flags[rule]}"):
            run(E + L_REP["[E]"] + CORPUS + RULES[rule] + ["--steps", "2", "--save-dir", str(tmp_path / "run"),
                                                          "--resume", str(folder / "t_0k.pth")])
    run(E + L_REP["[E]"] + CORPUS + COMPLETEP_E + ["--steps", "2", "--save-dir", str(tmp_path / "next"), "--resume",
                                                   str(completep / "t_0k.pth")])
    assert M.mup_of(torch.load(tmp_path / "next" / "t_final.pth")) == dict(BASE_E, rule=M.COMPLETEP_RULE)


@RUNS
@pytest.mark.parametrize("flags", [[], MUP_E], ids=["no muP", "the code before the record"])
def test_a_save_with_no_mup_record_does_not_resume_with_completep(flags, trained, tmp_path):
    """A save with no muP record: a save of no muP, or a save of muP of the code before the record. No code before
    --completep had CompleteP, thus a --resume of this save with --completep true stops. With --mup true, it resumes as
    before (test_a_resume_needs_the_mup_flags_of_its_save)."""
    folder = trained("[E]", flags)[0]
    state = dict(stored(folder / "t_0k.pth"))
    state.pop(M.MUP_RECORD, None)
    torch.save(state, tmp_path / "t_final.pth")
    shutil.copy(folder / "t_0k_optimizer.pth", tmp_path / "t_final_optimizer.pth")
    text = r"the save has --completep \(no record\), and the command has --completep true"
    with pytest.raises(SystemExit, match=text):
        run(E + L_REP["[E]"] + CORPUS + COMPLETEP_E + ["--steps", "2", "--save-dir", str(tmp_path / "run"),
                                                       "--resume", str(tmp_path / "t_final.pth")])
