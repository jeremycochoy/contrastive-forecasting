"""The latent sphere of the Timestral backbone (#513), the default of --arch timestral. The forecaster reads the latents
h of the encoder on the sphere of radius sqrt(width), and its output f is on this sphere. SIGReg reads e and h before
the sphere. The patch embedding e and the query tokens are learned input embeddings: they do not go on the sphere.
The query vector forecast_query starts at 0, and a sphere keeps a token of 0 at 0 and multiplies its gradient by
sqrt(width) / 1e-12. --latent-sphere false turns the sphere off (tests/test_defaults.py), and then a step gives the
numbers of the code before the sphere was the default (tests/test_numbers.py).

A model of sphere_model has random RMSNorm scales and a random query vector. Thus no latent has the norm sqrt(width)
before the sphere, and a test sees a sphere that is missing or one too many.

The rows have 128 values (8 patches), the training window of FLAGS. No check reads the length of a row: each check
reads all the patches, and the first row has left padding (step). The tests of one model read one step (the fixture
recorded): its hooks change no output."""
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import loss as L  # noqa: E402
import model as M  # noqa: E402
import train  # noqa: E402

# 2 + 2 layers: in training, the first layer of the forecaster runs under a gradient checkpoint, and the fourth block
# (the last forecaster layer) has the variate attention. A window of 128 values: 8 patches. The query tokens
# (QUERY_TOKENS) have blocks of 1 to 2 patches.
FLAGS = ["--arch", "timestral", "--width", "32", "--heads", "2", "--encoder-layers", "2", "--forecaster-layers", "2",
         "--window", "128", "--device", "cpu"]
QUERY_TOKENS = ("--query-tokens", "--forecast-block", "2")


def sphere_model(*flags):
    """(model, args): a backbone of train.py with the default sphere, in training mode. The RMSNorm at the end of each
    stack has a random scale, and the query vector has a norm near 0.6 (the radius is 5.7)."""
    args = train.parse_args(FLAGS + list(flags))
    torch.manual_seed(0)
    model, _ = train.build(args, torch.device("cpu"))
    with torch.no_grad():
        for norm in (model.transformer.encoder_norm, model.transformer.forecaster_norm, model.teacher_encoder_norm):
            norm.scale.uniform_(0.5, 1.5)
        if model.query_tokens:
            model.transformer.forecast_query.normal_(std=0.1)
    return model.train(), args


def step(model, args):
    """The loss of one training step (train.latent_objective) on 3 random walks of 128 values. The first one has NaN in
    its first 37 values: values that are not observed. They fill 2 patches and a part of the third patch."""
    g = torch.Generator().manual_seed(0)
    x = 10.0 + torch.cumsum(torch.randn(3, 128, 1, generator=g), dim=1)
    x[0, :37] = math.nan
    ids = torch.zeros(3, dtype=torch.long)
    return train.latent_objective(model, x, ids, ids, None, None, args)[0]


def first_output(store, key):
    """A forward hook: store[key] is the first output of the module. The hook changes no output."""
    def hook(module, args, out):
        store.setdefault(key, out)
    return hook


def first_input(store, key):
    """A forward pre-hook: store[key] is the first tensor that the module reads. The hook changes no input."""
    def hook(module, args):
        store.setdefault(key, args[0])
    return hook


def record_forecaster(model, monkeypatch):
    """([the input of the first forecaster layer], [f]) of each pass of the forecaster (run_forecaster)."""
    read, given, run = [], [], model.run_forecaster
    model.transformer.layers[0].register_forward_pre_hook(lambda module, args: read.append(args[0]))
    monkeypatch.setattr(model, "run_forecaster", lambda *a, **k: given.append(run(*a, **k)) or given[-1])
    return read, given


def record_step(*flags):
    """The record of one step of sphere_model(*flags): (model, args, seen, read, given, sigreg_read). seen: the first
    output of the patch embedding ("student e", "teacher e") and the first input of the first encoder layer
    ("student x", "teacher x") of the student and of the teacher, and the first output of the RMSNorm of the encoder
    ("h"). read and given: record_forecaster. sigreg_read: the latents of each call of loss.sigreg."""
    model, args = sphere_model(*flags)
    seen, sigreg_read, sigreg = {}, [], L.sigreg
    for name, embedding, layers in (("student", model.transformer.input_to_latent, model.transformer.encoder_layers),
                                    ("teacher", model.teacher_input_to_latent, model.teacher_encoder_layers)):
        embedding.register_forward_hook(first_output(seen, f"{name} e"))
        layers[0].register_forward_pre_hook(first_input(seen, f"{name} x"))
    model.transformer.encoder_norm.register_forward_hook(first_output(seen, "h"))
    with pytest.MonkeyPatch.context() as mp:
        read, given = record_forecaster(model, mp)
        mp.setattr(L, "sigreg", lambda z, pad, **kw: sigreg_read.append(z) or sigreg(z, pad, **kw))
        step(model, args)
    return model, args, seen, read, given, sigreg_read


@pytest.fixture(scope="module")
def recorded():
    """recorded(*flags): record_step(*flags), one step for each set of flags in a module."""
    records = {}

    def get(*flags):
        if flags not in records:
            records[flags] = record_step(*flags)
        return records[flags]
    return get


def norms(tokens):
    return tokens.detach().double().norm(dim=-1)


def assert_on_sphere(tokens, width):
    torch.testing.assert_close(norms(tokens), torch.full_like(norms(tokens), math.sqrt(width)), rtol=1e-5, atol=0)


def test_the_encoder_reads_the_patch_embedding_as_it_is(recorded):
    # The student and the teacher: the input of the first encoder layer is the patch embedding e, with no change.
    _, _, seen, _, _, _ = recorded(*QUERY_TOKENS)
    for name in ("student", "teacher"):
        e = seen[f"{name} e"]
        B, T, C, H = e.shape
        assert torch.equal(seen[f"{name} x"], e.permute(0, 2, 1, 3).reshape(B * C, T, H)), name
        assert not torch.allclose(norms(e), torch.full_like(norms(e), math.sqrt(H))), name   # a sphere changes e


@pytest.mark.parametrize("flags", [[], QUERY_TOKENS], ids=["rolled forecaster", "query tokens"])
def test_the_forecaster_reads_h_and_gives_f_on_the_sphere(flags, recorded):
    # Our forecaster: f and its 3 rolled copies, one pass each. A rolled copy goes back in as a latent. The query
    # tokens: one pass of the context h, then one query token for each patch. Each context token of the first layer
    # has the norm sqrt(width), and so has each f.
    model, args, _, read, given, _ = recorded(*flags)
    assert len(read) == len(given) == (1 if model.query_tokens else args.horizons)
    for tokens in read:
        assert_on_sphere(tokens[:, :tokens.shape[1] // 2] if model.query_tokens else tokens, model.width)
    for f in given:
        assert_on_sphere(f, model.width)


def test_the_query_tokens_reach_the_first_forecaster_layer_unchanged(recorded):
    model, _, _, read, _, _ = recorded(*QUERY_TOKENS)
    (tokens,) = read
    T, query = tokens.shape[1] // 2, model.transformer.forecast_query.detach()
    assert torch.equal(tokens[:, T:], query.expand(len(tokens), T, -1))
    assert abs(float(query.norm()) - math.sqrt(model.width)) > 1   # a sphere changes the query tokens


def first_step(sphere):
    """(the gradient of forecast_query, its AdamW state, all gradients finite) of one training step from init."""
    args = train.parse_args(FLAGS + [*QUERY_TOKENS, "--latent-sphere", sphere])
    torch.manual_seed(0)
    model, opt = train.build(args, torch.device("cpu"))
    query = model.transformer.forecast_query
    assert not query.any()   # 0 at init, as forecast_query of Timestral
    step(model.train(), args).backward()
    finite = all(bool(p.grad.isfinite().all()) for p in model.parameters() if p.grad is not None)
    grad = query.grad.clone()
    opt.step()
    return grad, opt.state[query], finite


def test_one_step_from_init_gives_finite_gradients_and_finite_adamw_states_of_the_query_vector():
    # A sphere on the query tokens multiplies the gradient of forecast_query by about 1e12 on the CPU: it stays finite
    # there. Thus the gradient must also stay below 10 times that of the same model with no sphere.
    grad, state, finite = first_step("true")
    grad_off, _, _ = first_step("false")
    assert finite and bool(grad.isfinite().all()) and float(grad.abs().max()) > 0
    assert float(grad.abs().max()) <= 10 * float(grad_off.abs().max())
    assert {"exp_avg", "exp_avg_sq"} <= set(state) and all(bool(v.isfinite().all()) for v in state.values())


def test_sigreg_reads_e_and_h_before_the_sphere(recorded):
    _, _, seen, _, _, read = recorded(*QUERY_TOKENS)
    e, h = read
    B, T, C, H = e.shape
    assert torch.equal(e, seen["student e"]) and torch.equal(h, seen["h"].reshape(B, C, T, H).permute(0, 2, 1, 3))
    assert not torch.allclose(norms(h), torch.full_like(norms(h), math.sqrt(H)))   # h is not on the sphere


@pytest.mark.parametrize("flags, sphere", [([], True), (["--latent-sphere", "false"], False)])
def test_a_save_loads_with_the_sphere_of_its_run(flags, sphere, tmp_path):
    # A save with no buffer latent_sphere, as each save of the runs before the sphere was the default, loads with no
    # sphere. The head and the score read a backbone with M.load_backbone.
    model, _ = sphere_model(*flags)
    torch.save(model.state_dict(), tmp_path / "t.pth")
    backbone = M.load_backbone(str(tmp_path / "t.pth"))
    assert backbone.sphere_on == sphere and ("transformer.latent_sphere" in backbone.state_dict()) == sphere
