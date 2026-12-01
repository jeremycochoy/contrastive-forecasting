"""The reconstruction head of #486: a residual block that reads one forecaster
latent and gives the 9 quantiles of the 16 values of one patch.

Groups, all on the CPU:

1. The head: the block of TimesFM in the other direction, and its output at
   position t reads the latent at position t only.
2. The frozen latents and the loss: the rolled copies with the feedback of
   the eval and their difference from its rollout, the target of each copy,
   the padding, one loss at depth 0 with the forecast branch, the head bank,
   and the draws of the rows.
3. The head trainer: the flags and their refusals, the kinds of backbone,
   the seed of the head, the speed record, and the control head as before.
4. The shared trainer: one backbone pass for each backbone and step, each
   head takes the steps of its solo run, bit for bit, and the clock of each
   job waits for the GPU.
5. The eval: the head off its keys, B4 one window at a time and in batches,
   the bank of a mean/std backbone, and the wall time.
6. The scripts of the report.
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import src.forecasting_head as fh
from src.forecasting_head import (ForecastingHeadBank,
                                  LinearQuantileForecastingHead,
                                  ResidualBlockQuantileHead,
                                  TransformerQuantileForecastingHead,
                                  bank_quantile_loss, bank_training_inputs,
                                  compute_valid_targets, context_latent_norm,
                                  extract_encoder_latents,
                                  extract_forecaster_latents, forecast_B4,
                                  forecast_B4_windows, masked_quantile_loss,
                                  rollout_forecaster_latents, rollout_latent,
                                  valid_target_keep)
from src.encoders import GRUEncoder
from src.latent_head import (LatentGroup, bank_groups, copy_mean,
                             copy_weights, forecaster_groups,
                             latent_copy_loss, latent_head_losses, row_draws,
                             set_pass_dtype)
from src.models import ConfigurableModel, count_parameters
from tests import test_425_encoder_reconstruction as base
from tests.test_425_encoder_reconstruction import (  # noqa: F401
    CPU, OLD_DATA, Q, REPO_ROOT, SIZES, OracleHead, bank_model, corpus_flags,
    ewma_bank_model, ewma_model, labels_of, load_eval_module, meanstd_model,
    run_files, saved, shifted, train_shared, train_solo, walk, windows)

H = W = 16
PATCHES = base.T // W
REPORT = REPO_ROOT / "reports" / "2026-11-28_reconstruction_head"


def load_script(name):
    """A script of the report folder."""
    spec = importlib.util.spec_from_file_location(
        f"{name}_486", REPORT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def resblock(size=W, hidden=None, seed=1, blocks=1, norm="none", dropout=0.0,
             gated=False):
    torch.manual_seed(seed)
    return ResidualBlockQuantileHead(H=H, forecast_len=size, hidden_dim=hidden,
                                     num_blocks=blocks, norm=norm,
                                     dropout=dropout, gated=gated)


def linear(size=W, seed=1):
    torch.manual_seed(seed)
    return LinearQuantileForecastingHead(H=H, forecast_len=size)


def sphere_model():
    """The kind of the reference of #482: EWMA, zero padding, the sphere."""
    torch.manual_seed(0)
    return ConfigurableModel(
        C=1, H=H, W=W, encoder_type="gru", num_layers=1, nhead=2,
        ffn_mult=4.0, activation="gelu", depthwise_conv=3, dropout=0.1,
        rev_norm_kind="ewma", rev_norm_span=128, num_encoder_layers=1,
        freq_emb_dim=3, seasonality_emb_dim=3, num_freqs=15,
        rev_norm_skip_leading_zeros=True, latent_sphere=True).eval()


# ---------------------------------------------------------------------------
# 1. The head
# ---------------------------------------------------------------------------

def test_the_head_is_the_residual_block_in_the_other_direction():
    """One latent to 9 quantiles of 16 values: ``output_layer(SiLU(
    hidden_layer(x))) + residual_layer(x)``, with no layer normalisation and
    the names of the encoder block of #482."""
    head, x = resblock(hidden=40), torch.randn(3, 7, H)
    assert set(head.state_dict()) == {
        f"{layer}.{part}" for layer in ("hidden_layer.0", "output_layer",
                                        "residual_layer")
        for part in ("weight", "bias")}
    assert head.hidden_layer[0].weight.shape == (40, H)
    assert head.output_layer.weight.shape == (Q * W, 40)
    assert head.residual_layer.weight.shape == (Q * W, H)
    hidden = torch.nn.functional.silu(
        x @ head.hidden_layer[0].weight.T + head.hidden_layer[0].bias)
    want = (hidden @ head.output_layer.weight.T + head.output_layer.bias
            + x @ head.residual_layer.weight.T + head.residual_layer.bias)
    assert torch.allclose(head(x), want.view(3, 7, Q, W), atol=1e-6)


def test_the_hidden_width_is_h_by_default():
    assert resblock().hidden_layer[0].weight.shape == (H, H)
    assert count_parameters(ResidualBlockQuantileHead(
        H=320, forecast_len=16)) == 195_168
    assert count_parameters(ResidualBlockQuantileHead(
        H=320, forecast_len=16, hidden_dim=1280)) == 641_568


def test_the_first_of_two_blocks_adds_to_the_latent():
    """x + S1(x), as a transformer, and then the block of one latent."""
    head, x = resblock(hidden=40, blocks=2), torch.randn(3, 7, H)
    (first,) = head.latent_blocks
    inner, outer = first.hidden_layer[0], first.output_layer
    assert [m.weight.shape for m in (inner, outer)] == [(40, H), (H, 40)]
    silu = torch.nn.functional.silu
    h = x + outer(silu(inner(x)))
    want = (head.output_layer(silu(head.hidden_layer[0](h)))
            + head.residual_layer(h))
    assert torch.allclose(head(x), want.view(3, 7, Q, W), atol=1e-6)
    assert count_parameters(ResidualBlockQuantileHead(
        H=320, forecast_len=16, hidden_dim=1280, num_blocks=2)) == 1_462_368


def test_one_block_keeps_the_keys_and_the_init_of_the_trial_head():
    """The init of the last block does not depend on the blocks before it."""
    one, two = resblock(hidden=40), resblock(hidden=40, blocks=2)
    assert not any(k.startswith("latent_blocks") for k in one.state_dict())
    for key, value in one.state_dict().items():
        assert torch.equal(two.state_dict()[key], value), key


def test_the_layer_norm_is_before_each_block_and_off_the_residual():
    head, x = resblock(hidden=40, blocks=2, norm="layer"), torch.randn(3, 7, H)
    silu, (first,) = torch.nn.functional.silu, head.latent_blocks
    h = x + first.output_layer(silu(first.hidden_layer[0](first.norm(x))))
    want = (head.output_layer(silu(head.hidden_layer[0](head.norm(h))))
            + head.residual_layer(h))
    assert torch.allclose(head(x), want.view(3, 7, Q, W), atol=1e-6)


def test_the_final_norm_is_on_both_branches_of_the_last_block():
    head, x = resblock(hidden=40, blocks=2, norm="final"), torch.randn(3, 7, H)
    silu, (first,) = torch.nn.functional.silu, head.latent_blocks
    h = head.norm(x + first.output_layer(silu(first.hidden_layer[0](
        first.norm(x)))))
    want = (head.output_layer(silu(head.hidden_layer[0](h)))
            + head.residual_layer(h))
    assert torch.allclose(head(x), want.view(3, 7, Q, W), atol=1e-6)
    assert "final_norm" in head.state_dict()


def test_the_sphere_is_after_each_block_that_adds_to_the_latent():
    head, x = resblock(hidden=40, blocks=2, norm="sphere"), torch.randn(3, 7, H)
    plain = resblock(hidden=40, blocks=2)
    (first,) = head.latent_blocks
    h = first(x)
    h = h * (H ** 0.5 / h.norm(dim=-1, keepdim=True))
    assert torch.allclose(h.norm(dim=-1), torch.full((3, 7), H ** 0.5))
    plain.latent_blocks = torch.nn.ModuleList()
    assert torch.allclose(head(x), plain(h), atol=1e-6)
    # The keys of the file name the sphere.
    assert "latent_sphere" in head.state_dict()


def test_the_gate_multiplies_the_hidden_units_of_each_block():
    head, x = resblock(hidden=40, blocks=2, gated=True), torch.randn(3, 7, H)
    plain = resblock(hidden=40, blocks=2)
    silu, (first,) = torch.nn.functional.silu, head.latent_blocks
    inner = first.hidden_layer[0]
    h = x + first.output_layer(silu(inner(x)) * first.gate_layer(x))
    want = (head.output_layer(silu(head.hidden_layer[0](h)) * head.gate_layer(h))
            + head.residual_layer(h))
    assert torch.allclose(head(x), want.view(3, 7, Q, W), atol=1e-6)
    # A gated head has the keys of the plain head, and the gates more.
    assert set(head.state_dict()) - set(plain.state_dict()) == {
        "gate_layer.weight", "gate_layer.bias",
        "latent_blocks.0.gate_layer.weight", "latent_blocks.0.gate_layer.bias"}
    for key, value in plain.state_dict().items():
        assert torch.equal(head.state_dict()[key], value), key


def test_the_dropout_of_the_blocks_is_off_in_the_eval_and_by_default():
    head, x = resblock(hidden=40, blocks=2, dropout=0.5), torch.randn(3, 7, H)
    assert not torch.equal(head(x), head(x))
    plain = resblock(hidden=40, blocks=2)
    assert torch.equal(head.eval()(x), plain.eval()(x))
    assert torch.equal(plain.train()(x), plain(x))
    assert head.state_dict().keys() == plain.state_dict().keys()


@pytest.mark.parametrize("blocks,norm", [(1, "none"), (1, "layer"),
                                         (2, "none"), (2, "layer"),
                                         (2, "final"), (2, "sphere")])
def test_the_output_at_t_reads_the_latent_at_t_only(blocks, norm):
    head, x, t = resblock(blocks=blocks, norm=norm), torch.randn(2, 9, H), 4
    moved = x.clone()
    moved[:, t] += 5.0
    before, after = head(x), head(moved)
    others = [s for s in range(9) if s != t]
    assert torch.equal(before[:, others], after[:, others])
    assert not torch.allclose(before[:, t], after[:, t])
    x.requires_grad_(True)
    head(x)[:, t].sum().backward()
    assert x.grad[:, t].abs().min() > 0 and x.grad[:, others].abs().max() == 0


def test_the_decode_of_the_rolled_latents_reads_no_context():
    """B4 hands the head [the context, the rolled latents]."""
    head, seq = resblock().eval(), torch.randn(2, 9, H)
    out = fh._b_variant_decode(head, seq[:, :6], seq[:, 6:], 6)
    assert torch.equal(out, head(seq[:, 6:])) and out.shape == (2, 3, Q, W)


# ---------------------------------------------------------------------------
# 2. The frozen latents and the loss
# ---------------------------------------------------------------------------

LABELS = dict(zip(("freq_ids", "seasonality_ids"), labels_of()))


def labels_for(model):
    """The labels of the test windows. The vocabulary v1 has 10 frequencies."""
    rows = model.freq_embedding.embedding.num_embeddings
    return dict(LABELS, freq_ids=LABELS["freq_ids"] % rows)


def one_size(model, depth=0, pass_rows=1000):
    groups = forecaster_groups(model, windows(), W, pass_rows,
                               **labels_for(model))
    for group in groups:
        group.roll(model, depth)
    return groups


@pytest.mark.parametrize("make", [sphere_model, lambda: ewma_model(True)])
def test_copy_0_is_the_forecaster_latent_of_the_forecast_branch(make):
    model = make()
    (group,) = one_size(model)
    f_bc, x_norm = extract_forecaster_latents(model, windows(), **LABELS)
    targets, n = compute_valid_targets(x_norm, W=W, forecast_len=W)
    assert (group.size, group.share, n) == (W, 1.0, PATCHES - 1)
    assert len(group.copies) == 1 and torch.equal(group.copies[0], f_bc)
    assert torch.equal(group.targets, targets)
    assert torch.equal(group.keep, valid_target_keep(
        model.rev_norm.pad_mask, W, W))
    assert not any(t.requires_grad for t in group.copies)


def test_a_pass_of_a_few_rows_gives_the_same_latents():
    """The GRU takes the memory of a pass (4.8 GiB for 256 windows), so the
    pass runs on a few windows at a time."""
    model = sphere_model()
    for pass_rows in (1, 3):
        for a, b in zip(one_size(model, 2, pass_rows), one_size(model, 2)):
            for x, y in zip(a.copies, b.copies):
                assert torch.allclose(x, y, atol=1e-5)
            assert torch.equal(a.targets, b.targets)
            assert torch.equal(a.keep, b.keep)


@pytest.mark.parametrize("make", [sphere_model, lambda: ewma_model(True),
                                  ewma_model])
def test_the_rolled_copies_use_the_feedback_of_the_eval(make):
    """Each copy goes back in at the mean norm of the encoder latents of its
    window, over the patches that hold data: the scale that the eval rollout
    takes from its context."""
    model = make()
    (group,) = one_size(model, depth=3)
    f_bc, _, e_bc = extract_forecaster_latents(
        model, windows(), with_encoder=True, **labels_for(model))
    scale = context_latent_norm(model, e_bc)
    want = rollout_forecaster_latents(model, f_bc.unsqueeze(2), 3,
                                      scale=scale.unsqueeze(2))
    assert len(group.copies) == 4
    for got, copy in zip(group.copies, [f_bc.unsqueeze(2), *want]):
        assert torch.allclose(got, copy.squeeze(2), atol=1e-5)
    assert not torch.allclose(group.copies[1], group.copies[3])
    assert not any(t.requires_grad for t in group.copies)


def test_the_rolled_copies_are_an_approximation_of_the_eval_rollout():
    """Copy j at position t and step j of the B4 rollout on the patches 0 to t
    decode the same patch. Copy 0 is step 0. The next copies are not the
    steps: the size of the difference, as a share of the norm of the step, is
    7%, 17% and 27% on this backbone (random weights).

    The cause is the prefix. The rollout keeps the encoder latents of the
    patches 0 to t, and a copy reads the previous copy in their place. With the
    previous copy as its prefix, the rollout gives the copy."""
    model, sizes = sphere_model(), []
    (group,) = one_size(model, depth=3)
    for t in (15, 31, 47, 63):
        context = windows()[:, :(t + 1) * W]
        e_ctx, _ = extract_encoder_latents(model, context, **LABELS)
        steps = rollout_latent(model, e_ctx, 4)
        copies = torch.stack([c[:, t] for c in group.copies], 1)
        size = (copies - steps).norm(dim=-1) / steps.norm(dim=-1)
        sizes.append(size[context[:, -1, 0] != 0])      # no padding at patch t
        for previous, copy in zip(group.copies, group.copies[1:]):
            (first,) = rollout_latent(model, previous[:, :t + 1], 1).unbind(1)
            assert torch.allclose(first, copy[:, t], atol=1e-5)
    sizes = torch.cat(sizes)
    assert sizes[:, 0].max() < 1e-5 and sizes[:, 1:].min() > 0.02
    np.testing.assert_allclose(sizes.mean(0), [0, 0.0723, 0.1671, 0.2728],
                               atol=5e-4)


def test_a_smaller_depth_reads_the_first_copies_of_a_larger_one():
    model = sphere_model()
    (deep,), (shallow,) = one_size(model, 3), one_size(model, 1)
    for a, b in zip(shallow.copies, deep.copies[:2], strict=True):
        assert torch.equal(a, b)


def oracle_group(depth, keep=None):
    """A group whose copy j at position t IS the values of patch t + 1 + j."""
    values = torch.randn(3, 10, W)                       # 10 patches
    targets = values[:, 1:]
    copies = []
    for j in range(depth + 1):
        copy = torch.full((3, 10, W), 99.0)
        copy[:, :9 - j] = values[:, 1 + j:]
        copies.append(copy)
    return LatentGroup(size=W, share=1.0, copies=copies, targets=targets,
                       keep=keep, encoder=None, pad=None)


def test_copy_j_at_position_t_decodes_patch_t_plus_1_plus_j():
    group = oracle_group(depth=3)
    losses = latent_head_losses(OracleHead(W, False), [group], 3)
    assert losses.tolist() == [0.0] * 4
    group.copies[2] = group.copies[2].roll(1, dims=1)
    losses = latent_head_losses(OracleHead(W, False), [group], 3)
    assert losses[2] > 0.1 and losses[[0, 1, 3]].tolist() == [0.0] * 3


def test_a_padded_target_is_in_no_term():
    """Padding up to the middle of patch 2: whatever the head gives for a
    padded value, no copy counts it. The first real value counts."""
    keep = torch.ones(3, 9, W, dtype=torch.bool)
    keep[0, 0] = False                        # the target of patch 1
    keep[0, 1, :8] = False                    # the first half of patch 2
    group = oracle_group(2, keep)
    group.copies[0][0, 0] = 50.0              # decodes patch 1
    group.copies[0][0, 1, :8] = -50.0         # decodes patch 2
    group.copies[1][0, 0, :8] = 50.0          # copy 1 decodes patch 2 at t 0
    losses = latent_head_losses(OracleHead(W, False), [group], 2)
    assert losses.tolist() == [0.0] * 3
    group.copies[1][0, 0, 8] += 1.0           # a real value
    assert latent_head_losses(OracleHead(W, False), [group], 2)[1] > 0


@pytest.mark.parametrize("make", [sphere_model, lambda: ewma_model(True),
                                  ewma_model])
@pytest.mark.parametrize("head", [resblock, linear])
def test_depth_0_is_the_loss_of_the_forecast_branch(make, head):
    """The frozen latents give the loss that the f_only forecast branch of
    the trainer gives, bit for bit."""
    model, head = make(), head()
    f_bc, x_norm = extract_forecaster_latents(model, windows(),
                                              **labels_for(model))
    targets, n = compute_valid_targets(x_norm, W=W, forecast_len=W)
    pad = model.rev_norm.pad_mask
    want = (fh.quantile_loss(head(f_bc)[:, :n], targets) if pad is None
            else masked_quantile_loss(head(f_bc)[:, :n], targets,
                                      valid_target_keep(pad, W, W)))
    losses = latent_head_losses(head, one_size(model), 0)
    assert losses.shape == (1,) and torch.equal(losses.mean(), want)


def test_a_depth_with_no_target_is_refused():
    model = sphere_model()
    groups = forecaster_groups(model, windows()[:, -3 * W:], W, 8, **LABELS)
    groups[0].roll(model, 2)
    with pytest.raises(ValueError, match="depth 2"):
        latent_head_losses(resblock(), groups, 2)


def bank_of(head, sizes):
    return ForecastingHeadBank({p: head(p, seed=p) for p in sizes})


BANKS = {"patch sizes, mean/std": (bank_model, SIZES),
         "patch sizes, EWMA": (ewma_bank_model, SIZES),
         "one size, mean/std (row 4 of #482)": (meanstd_model, (W,))}


@pytest.mark.parametrize("kind", BANKS)
@pytest.mark.parametrize("head", [resblock, linear])
def test_depth_0_of_a_bank_is_the_loss_of_the_bank(kind, head):
    """Each row trains the head of its patch size, on the split of its
    window, with the loss of the head bank, bit for bit."""
    make, sizes = BANKS[kind]
    model, bank = make(), bank_of(head, sizes)
    model_sizes = model.multi_patch_sizes
    with row_draws(7, 3):
        x_norm, drawn, keep = bank_training_inputs(
            model, windows(), LABELS["freq_ids"], model_sizes)
    want = bank_quantile_loss(model, bank, x_norm, drawn, keep, **LABELS)
    with row_draws(7, 3):
        groups = bank_groups(model, windows(), model_sizes, 1000, **LABELS)
    losses = latent_head_losses(bank, groups, 0)
    assert torch.equal(losses.mean(), want)
    assert sum(g.share for g in groups) == pytest.approx(1.0)
    losses.mean().backward()
    trained = {g.size for g in groups}
    for size in sizes:
        grads = [p.grad for p in bank.head_for(size).parameters()]
        assert all((g is not None) == (size in trained) for g in grads), size


@pytest.mark.parametrize("kind", BANKS)
def test_the_copies_of_a_bank_decode_the_patches_of_its_size(kind):
    make, sizes = BANKS[kind]
    model, bank = make(), bank_of(resblock, sizes)
    with row_draws(7, 3):
        groups = bank_groups(model, windows(), model.multi_patch_sizes, 3,
                             **LABELS)
    for group in groups:
        group.roll(model, 2)
        patches = base.T // group.size
        assert len(group.copies) == 3
        assert all(c.shape == (len(group.targets), patches, H)
                   for c in group.copies)
        assert group.targets.shape[1:] == (patches - 1, group.size)
    losses = latent_head_losses(bank, groups, 2)
    assert losses.shape == (3,) and torch.isfinite(losses).all()


def test_the_draws_of_the_rows_come_from_the_seed_and_the_step():
    """The same rows for each head of one stream, whatever its init and its
    dropout drew. The random state of the head does not move."""
    def draw(seed, step):
        with row_draws(seed, step):
            return torch.rand(4)
    torch.manual_seed(0)
    state = torch.get_rng_state()
    a = draw(5, 1)
    assert torch.equal(torch.get_rng_state(), state)
    torch.manual_seed(9)
    assert torch.equal(draw(5, 1), a)
    assert not torch.equal(draw(5, 2), a) and not torch.equal(draw(6, 1), a)


# ---------------------------------------------------------------------------
# 3. The head trainer
# ---------------------------------------------------------------------------

NOT_LATENT = ("--head-arch", "--head-num-layers", "--head-nhead",
              "--head-ffn-mult", "--head-causal", "--head-train-input",
              "--head-dropout", "--reconstruction")
# The flags of the control head at the tiny shape, with no head arch.
PROTOCOL = [flag for i, flag in enumerate(base.HEAD_PROTOCOL)
            if flag not in NOT_LATENT
            and (i == 0 or base.HEAD_PROTOCOL[i - 1] not in NOT_LATENT)]
CONTROL = [flag for i, flag in enumerate(base.HEAD_PROTOCOL)
           if "--reconstruction" not in (
               flag, base.HEAD_PROTOCOL[max(i - 1, 0)])]
# The variations of the trial, at the tiny shape.
BLOCK, WIDE = ("--head-arch", "resblock"), ("--head-hidden-dim", "40")
DEEP = BLOCK + WIDE + ("--head-blocks", "3", "--head-norm", "layer",
                       "--head-block-dropout", "0.2")
ARMS = {"block": BLOCK, "block_wide": BLOCK + WIDE,
        "block_k3": BLOCK + ("--head-rollout-depth", "3"),
        "block_wide_k3": BLOCK + WIDE + ("--head-rollout-depth", "3"),
        "linear": ("--head-arch", "linear"), "deep_drop": DEEP}
STEPS = 4


def latent_argv(folder, backbone, name, arm, seed, *stream):
    """The flags of one solo run of one variation, four steps."""
    return ["--backbone-path", backbone, *PROTOCOL, *ARMS[arm],
            "--head-seed", str(seed), "--total-steps", str(STEPS),
            "--save-dir", str(folder / name), "--run-name", name, *stream]


def control_argv(folder, backbone, name, *stream):
    return ["--backbone-path", backbone, *CONTROL, "--total-steps",
            str(STEPS), "--save-dir", str(folder / name), "--run-name", name,
            *stream]


SOLO = """
import json, sys
sys.path.insert(0, sys.argv[1])
import train_forecasting_head as trainer
for argv in json.loads(sys.stdin.read()):
    sys.argv = ["train_forecasting_head.py", *argv]
    trainer.main()
"""


def train_solos(argvs):
    """Each job alone, one after the other in one process."""
    r = subprocess.run([sys.executable, "-c", SOLO, str(base.GIFT_SCRIPTS)],
                       input=json.dumps(argvs), capture_output=True,
                       text=True, env=base.trainer_env(), timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r


def speed_of(folder, name):
    return json.loads((folder / name / f"{name}_speed.json").read_text())


def test_the_copy_share_weights_the_rolled_copies():
    losses = torch.tensor([4.0, 1.0, 2.0, 3.0])
    assert copy_mean(losses) == 2.5
    assert copy_mean(losses, 0.25) == 0.75 * 4.0 + 0.25 * 2.0
    assert copy_mean(losses[:1], 0.25) == 4.0
    assert copy_weights(3) == [0.25] * 4 and copy_weights(0, 0.5) == [1.0]
    assert copy_weights(2, 0.5) == [0.5, 0.25, 0.25]


def test_the_backward_of_each_copy_alone_is_that_of_the_weighted_loss(
        tmp_path, corpus_flags):
    """A run with K > 0 makes one backward pass for each copy."""
    model = sphere_model()
    x = walk(1024, 5).view(1, 1024, 1).repeat(4, 1, 1)
    group = forecaster_groups(model, x, W, 128)[0]
    group.roll(model, 3)
    heads = [resblock(hidden=40, seed=2) for _ in range(2)]
    copy_mean(latent_head_losses(heads[0], [group], 3), 0.25).backward()
    for j, weight in enumerate(copy_weights(3, 0.25)):
        (weight * latent_copy_loss(heads[1], [group], j)).backward()
    for a, b in zip(heads[0].parameters(), heads[1].parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad, rtol=1e-4, atol=1e-6)


def test_the_flags_are_off_by_default():
    trainer = base.load_head_trainer()
    args = trainer.parse_args(["--backbone-path", "unused.pth", *CONTROL])
    assert (args.head_rollout_depth, args.head_seed, args.head_hidden_dim) == (
        0, None, None)
    assert (args.head_blocks, args.head_norm, args.head_block_dropout,
            args.head_copy_share, args.head_gated, args.pass_dtype) == (
        1, "none", 0.0, None, False, "fp32")
    assert not trainer.is_latent_run(args)
    linear_args = trainer.parse_args(["--backbone-path", "unused.pth",
                                      *PROTOCOL, "--head-arch", "linear"])
    assert not trainer.is_latent_run(linear_args)


@pytest.mark.parametrize("flags,why", [
    (("--head-rollout-depth", "3"), "reads one latent"),
    (("--head-seed", "1"), "reads one latent"),
    (("--head-arch", "gru", "--head-rollout-depth", "3"), "reads one latent"),
    ((*BLOCK, "--head-rollout-depth", "-1"), "--head-rollout-depth"),
    ((*BLOCK, "--pass-rows", "0"), "--pass-rows"),
    ((*BLOCK, "--reconstruction", "encoder"), "--reconstruction"),
    ((*BLOCK, "--mixed-rollout", "4"), "--mixed-rollout"),
    ((*BLOCK, "--freq-family", "heads"), "--freq-family"),
    ((*BLOCK, "--head-block-sizes", "16,32"), "--head-block-sizes"),
    ((*BLOCK, "--head-train-input", "e_then_f"), "takes no mask"),
    (("--head-arch", "linear", "--head-hidden-dim", "40"),
     "--head-hidden-dim"),
    (("--head-arch", "linear", "--head-blocks", "2"), "--head-blocks"),
    (("--head-arch", "linear", "--head-norm", "layer"), "--head-norm"),
    (("--head-arch", "linear", "--head-block-dropout", "0.1"),
     "--head-block-dropout"),
    (("--head-arch", "linear", "--head-gated"), "--head-gated"),
    ((*BLOCK, "--head-blocks", "0"), "--head-blocks"),
    ((*BLOCK, "--head-norm", "sphere"), "--head-norm sphere"),
    ((*BLOCK, "--head-block-dropout", "1"), "--head-block-dropout"),
    ((*BLOCK, "--head-copy-share", "0.5"), "--head-copy-share"),
    ((*BLOCK, "--head-rollout-depth", "1", "--head-copy-share", "1"),
     "--head-copy-share"),
    (("--head-arch", "gru", "--head-copy-share", "0.3"), "--head-copy-share"),
    (("--head-arch", "linear", "--head-copy-share", "0.3"),
     "--head-copy-share"),
    (("--head-arch", "linear", "--pass-dtype", "fp16"), "--pass-dtype")])
def test_the_trainer_refuses_a_latent_run_that_it_cannot_train(flags, why):
    trainer = base.load_head_trainer()
    arch = () if "--head-arch" in flags else ("--head-arch", "transformer")
    args = trainer.parse_args(["--backbone-path", "unused.pth", *PROTOCOL,
                               *arch, *flags])
    with pytest.raises(SystemExit, match=why):
        trainer.refuse_latent_flags(args)
        trainer.refuse_head_input(args)


def test_a_point_head_of_one_latent_is_refused():
    trainer = base.load_head_trainer()
    flags = [f for f in PROTOCOL if f != "--quantile-head"]
    args = trainer.parse_args(["--backbone-path", "unused.pth", *flags,
                               *BLOCK])
    with pytest.raises(SystemExit, match="--quantile-head"):
        trainer.refuse_latent_flags(args)


# One run of each kind: the model, the flags of its stream (None: the stream
# of #419) and the patch sizes of its head bank.
RUN_KINDS = {
    "the sphere, EWMA, zero padding (the reference of #482)": (
        sphere_model, None, ()),
    "one size, mean/std (row 4 of #482)": (meanstd_model, None, (16,)),
    "patch sizes, mean/std": (bank_model, None, SIZES),
    "one size, EWMA, old data": (ewma_model, OLD_DATA, ())}


@pytest.mark.parametrize("kind", RUN_KINDS)
def test_the_trainer_trains_the_block_on_each_kind_of_backbone(
        tmp_path, corpus_flags, kind):
    make, stream, sizes = RUN_KINDS[kind]
    bb = saved(tmp_path, "bb.pth", make())
    r = train_solo(latent_argv(tmp_path, bb, "q", "block_wide_k3", 5,
                               *(corpus_flags if stream is None else stream)))
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    rows, head = run_files(tmp_path, "q")
    names = resblock(hidden=40).state_dict()
    assert set(head) == ({f"heads.{p}.{k}" for p in sizes for k in names}
                         if sizes else set(names))
    prefix = f"heads.{sizes[-1]}." if sizes else ""
    assert head[prefix + "hidden_layer.0.weight"].shape == (40, H)
    assert rows[0] == ["step", "loss", "hf_rows_consumed", "loss_f0",
                       "loss_f1", "loss_f2", "loss_f3"]
    values = np.array([[float(v) for v in row] for row in rows[1:]])
    assert len(values) == STEPS and np.isfinite(values).all()
    np.testing.assert_allclose(values[:, 1], values[:, 3:].mean(1), rtol=1e-5)


def test_a_run_of_depth_0_keeps_the_columns_of_the_control(tmp_path,
                                                           corpus_flags):
    bb = saved(tmp_path, "bb.pth", sphere_model())
    r = train_solo(latent_argv(tmp_path, bb, "q", "block", 5, *corpus_flags))
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    rows, _ = run_files(tmp_path, "q")
    assert rows[0] == ["step", "loss", "hf_rows_consumed"]


def test_the_trainer_builds_the_deep_head(tmp_path):
    trainer = base.load_head_trainer()
    args = trainer.parse_args(["--backbone-path", "unused.pth", *PROTOCOL,
                               *BLOCK, *WIDE, "--head-blocks", "2",
                               "--head-norm", "layer",
                               "--head-block-dropout", "0.2"])
    trainer.refuse_latent_flags(args)
    head, kind = trainer.build_head(args, {"H": H}, W)
    (block,) = head.latent_blocks
    assert block.hidden_layer[0].out_features == 40
    assert isinstance(block.norm, torch.nn.LayerNorm)
    assert block.dropout.p == head.hidden_layer[2].p == 0.2
    assert kind == ("residual block quantile (hidden 2 x 40, norm layer, "
                    "dropout 0.2, 9 levels)")


@pytest.mark.parametrize("make", [sphere_model, meanstd_model, ewma_model,
                                  bank_model])
def test_the_fp16_pass_keeps_the_residual_stream_and_the_latents_in_fp32(make):
    """It reaches the GRU and each layer of the two stacks, and no other
    part. On the CPU the autocast of the GPU is off: the latents stay."""
    model, fp32 = make(), make()
    set_pass_dtype(model, "fp16")
    stacks = [*model.transformer.layers, *model.transformer.encoder_layers]
    assert len(stacks) > 1
    for layer in stacks:
        assert (layer.attn_dtype, layer.ffn_dtype, layer.conv_dtype) == (
            "fp16",) * 3
        assert layer.residual_dtype == "fp32"
    grus = [m for m in model.modules() if isinstance(m, GRUEncoder)]
    assert grus and all(m.patch_emb_dtype == "fp16" for m in grus)
    x = walk(1024, 3).view(1, 1024, 1)
    kwargs = dict(with_encoder=True, patch_size=16) if (
        model.multi_patch_sizes) else dict(with_encoder=True)
    for got, want in zip(fh.extract_forecaster_latents(model, x, **kwargs),
                         fh.extract_forecaster_latents(fp32, x, **kwargs),
                         strict=True):
        assert got.dtype == torch.float32
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def test_the_pass_dtype_is_in_the_pass_key(tmp_path):
    """A job with the fp16 pass shares no pass with a job of the fp32 pass."""
    trainer = base.load_head_trainer()
    bb = saved(tmp_path, "bb.pth", sphere_model())
    fp32, fp16 = (job_of(trainer, bb, tmp_path, "block", "--pass-dtype", d)
                  for d in ("fp32", "fp16"))
    assert fp32.pass_key() != fp16.pass_key()
    assert fp32.backbone.transformer.layers[0].attn_dtype == "fp32"
    assert fp16.backbone.transformer.layers[0].attn_dtype == "fp16"


def job_of(trainer, backbone, tmp_path, arm, *flags):
    return trainer.HeadJob(trainer.parse_args([
        "--backbone-path", backbone, *PROTOCOL, *ARMS[arm],
        "--save-dir", str(tmp_path / "jobs"), *flags]))


def test_the_head_seed_moves_the_init_of_the_head_only(tmp_path,
                                                       corpus_flags):
    """Runs that differ in the head seed read the same batches and share
    the backbone pass. The seed of the stream does not move the init."""
    trainer = base.load_head_trainer()
    bb = saved(tmp_path, "bb.pth", sphere_model())
    a, b, c, d = (job_of(trainer, bb, tmp_path, "block", *flags) for flags in (
        ("--head-seed", "1"), ("--head-seed", "2"),
        ("--head-seed", "1", "--seed", "3"), ()))
    weight = "hidden_layer.0.weight"
    assert torch.equal(a.head.state_dict()[weight], c.head.state_dict()[weight])
    assert not torch.equal(a.head.state_dict()[weight],
                           b.head.state_dict()[weight])
    assert a.data_key() == b.data_key() and a.pass_key() == b.pass_key()
    assert a.data_key() != c.data_key() and a.pass_key() != c.pass_key()
    # With no --head-seed, --seed is the seed of the init too.
    e = job_of(trainer, bb, tmp_path, "block", "--head-seed", "20260722")
    assert torch.equal(d.head.state_dict()[weight], e.head.state_dict()[weight])


def test_the_pass_key_names_what_decides_the_latents(tmp_path):
    trainer = base.load_head_trainer()
    bb = saved(tmp_path, "bb.pth", sphere_model())
    other = saved(tmp_path, "other.pth", shifted(sphere_model(), 0.01))
    key = job_of(trainer, bb, tmp_path, "block").pass_key()
    assert key == job_of(trainer, bb, tmp_path, "block_wide_k3").pass_key()
    assert key == job_of(trainer, bb, tmp_path, "linear", "--head-seed",
                         "4").pass_key()
    assert key != job_of(trainer, other, tmp_path, "block").pass_key()
    assert job_of(trainer, bb, tmp_path, "linear").pass_key() is None


def test_each_run_writes_its_speed(tmp_path, corpus_flags):
    bb = saved(tmp_path, "bb.pth", sphere_model())
    r = train_solos([latent_argv(tmp_path, bb, "q", "block", 5, *corpus_flags),
                     control_argv(tmp_path, bb, "control", *corpus_flags)])
    for name, params in (("q", count_parameters(resblock())),
                         ("control", None)):
        speed = speed_of(tmp_path, name)
        assert speed["run"] == name and speed["steps"] == STEPS
        assert speed["head_seed"] == {"q": 5, "control": None}[name]
        assert speed["rollout_depth"] == 0
        assert speed["steps_per_second"] == pytest.approx(
            STEPS / speed["seconds"], rel=1e-3)
        assert speed["device"] == "cpu" and speed["jobs"] == 1
        assert speed["head_params"] == (params or speed["head_params"])
        # A solo run has no clock of the two parts.
        assert (speed["pass_seconds"], speed["clock_sync"]) == (None, None)
    assert f"Speed: {STEPS} steps in" in r.stdout


# The losses of four heads of before #486, from origin/experiments (9f22948f)
# on the CPU of elisa. The jobs are those of nonregression_check.py, which
# compares 21 heads of two code folders bit for bit.
FROZEN = {
    "control": [0.4625743329524994, 0.4600992500782013, 0.4564467966556549,
                0.45258864760398865],
    "bank": [0.45892420411109924, 0.4405685067176819, 0.4575585126876831,
             0.4757423400878906],
    "recon_linear_bank": [0.45708274841308594, 0.4394429922103882,
                          0.4646923243999481, 0.4834170937538147],
    "gru": [0.4006727635860443, 0.3969036638736725, 0.39303773641586304,
            0.38744479417800903]}


@pytest.mark.parametrize("name", FROZEN)
def test_a_head_of_before_trains_as_before(tmp_path, name):
    pytest.importorskip("pyarrow")
    check = load_script("nonregression_check")
    streams = check.make_inputs(REPO_ROOT, tmp_path)
    argv = check.argv_of(name, tmp_path, tmp_path / "runs", streams)
    (tmp_path / "runs").mkdir()
    check.run(REPO_ROOT, "train_forecasting_head.py", argv,
              tmp_path / "run.log")
    rows, _ = run_files(tmp_path / "runs", name)
    np.testing.assert_allclose([float(row[1]) for row in rows[1:]],
                               FROZEN[name], rtol=1e-5)


# ---------------------------------------------------------------------------
# 4. The shared trainer
# ---------------------------------------------------------------------------

def load_shared_trainer():
    sys.path.insert(0, str(base.GIFT_SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location("shared_486",
                                                      base.SHARED_PY)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(base.GIFT_SCRIPTS))
    return module


def stream_batch(n=6):
    freq, seasonality = labels_of(base.FREQS[:n])
    return windows(base.LENGTHS[:n]), freq, seasonality


def members_of(shared, folder, jobs, *stream):
    """Members of ``(backbone path, arm, head seed)`` jobs, that can step."""
    members = [shared.Member(latent_argv(folder, bb, f"{arm}_{seed}_{i}", arm,
                                         seed, *stream))
               for i, (bb, arm, seed) in enumerate(jobs)]
    shared.share_backbones(members)
    for member in members:
        with member.turn() as job:
            job.start()
    return members


def test_the_heads_of_one_backbone_share_one_pass_per_step(tmp_path,
                                                           corpus_flags):
    shared = load_shared_trainer()
    bbs = [saved(tmp_path, "a.pth", sphere_model()),
           saved(tmp_path, "b.pth", shifted(sphere_model(), 0.01))]
    members = members_of(
        shared, tmp_path, [(bbs[0], "block", 1), (bbs[1], "block", 1),
                           (bbs[0], "block_k3", 1), (bbs[0], "linear", 2)],
        *corpus_flags)
    groups = shared.step_groups(members)
    assert [len(g) for g in groups] == [3, 1]
    assert len({id(m.job.backbone) for m in groups[0]}) == 1
    assert groups[0][0].job.backbone is not groups[1][0].job.backbone
    calls = {"pass": 0, "forecaster": 0}
    transformer = groups[0][0].job.backbone.transformer
    forecaster = transformer.forecaster_forward

    def count_forecaster(*args, **kwargs):
        calls["forecaster"] += 1
        return forecaster(*args, **kwargs)
    transformer.forecaster_forward = count_forecaster
    transformer.register_forward_hook(
        lambda *_: calls.__setitem__("pass", calls["pass"] + 1))
    before = [{k: v.clone() for k, v in m.job.head.state_dict().items()}
              for m in members]
    for step in (1, 2):
        shared.step_group(groups[0], step, stream_batch())
    # One pass of the transformer per step, and one forecaster pass for each
    # of the three copies of block_k3.
    assert calls == {"pass": 2, "forecaster": 2 * (1 + 3)}
    for member, old in zip(members, before):
        moved = any(not torch.equal(v, member.job.head.state_dict()[k])
                    for k, v in old.items())
        assert moved == (member in groups[0])


def test_the_frozen_latents_hold_no_graph(tmp_path, corpus_flags):
    """Each head frees its graph before the next head steps."""
    shared = load_shared_trainer()
    bb = saved(tmp_path, "a.pth", sphere_model())
    (member,) = members_of(shared, tmp_path, [(bb, "block_k3", 1)],
                           *corpus_flags)
    with member.turn() as job:
        groups = job.frozen_pass(1, stream_batch())
        job.roll(groups, 3)
    tensors = [t for g in groups for t in (*g.copies, g.targets, g.encoder)]
    assert all(t.grad_fn is None and not t.requires_grad for t in tensors)


class GpuMember:
    """The stub of a job on a GPU. Each call of the job, and each wait for the
    GPU, goes into ``events``."""

    def __init__(self, events, latent):
        self.job, self.events = self, events
        self.latent_run, self.depth = latent, 0
        self.device = torch.device("cuda")
        self.pass_seconds = self.head_seconds = 0.0

    def __getattr__(self, name):
        return lambda *_: self.events.append(name)

    @contextlib.contextmanager
    def turn(self):
        yield self


@pytest.mark.parametrize("latent,calls", [
    (False, ["train_step"]),
    (True, ["frozen_pass", "roll", "latent_step"])])
def test_the_clock_of_each_job_waits_for_the_gpu(monkeypatch, latent, calls):
    """The GPU ends its work after the call that starts it. Without a wait at
    both ends of a job, the work that it starts last (the backward pass and
    the optimizer step) can end during the wait for the stream, and no clock
    counts it. The control head is a job that is not a latent run."""
    shared, events = load_shared_trainer(), []
    monkeypatch.setattr(torch.cuda, "synchronize",
                        lambda device: events.append("wait"))
    shared.step_group([GpuMember(events, latent)], 1, torch.zeros(1))
    assert events == ["wait"] + [e for call in calls for e in (call, "wait")]


@pytest.mark.parametrize("flags,sync", [((), True),
                                        (("--no-clock-sync",), False)])
def test_the_speed_record_says_if_the_clock_waited_for_the_gpu(
        tmp_path, corpus_flags, flags, sync):
    """With --no-clock-sync, ``head_seconds`` holds the time of the backbone
    pass. Each record of the process says if its clock waited for the GPU."""
    bb = saved(tmp_path, "bb.pth", sphere_model())
    jobs = tmp_path / "jobs.jsonl"
    jobs.write_text("".join(json.dumps(latent_argv(
        tmp_path, bb, name, "block", 1, *corpus_flags)) + "\n"
        for name in ("a", "b")))
    r = subprocess.run([sys.executable, str(base.SHARED_PY), "--jobs",
                        str(jobs), *flags], capture_output=True, text=True,
                       env=base.trainer_env(), timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert [speed_of(tmp_path, name)["clock_sync"] for name in "ab"] == [
        sync, sync]


@pytest.fixture(scope="module")
def solo_and_shared(tmp_path_factory, corpus_flags):
    """The five variations on one backbone with a second head seed, the two
    kinds of head bank, a second backbone and a control head: each alone,
    then all of them in one process."""
    folder = tmp_path_factory.mktemp("latent_runs")
    bb = {name: saved(folder, f"{name}.pth", model) for name, model in {
        "ref": sphere_model(), "other": shifted(sphere_model(), 0.01),
        "row4": meanstd_model(), "bank": bank_model()}.items()}
    jobs = [("ref", arm, 11) for arm in ARMS] + [
        ("ref", "block_k3", 12), ("ref", "linear", 12),
        ("row4", "block", 11), ("row4", "block_k3", 12),
        ("row4", "linear", 12), ("bank", "block_wide_k3", 11),
        ("bank", "block", 12), ("other", "block_k3", 11),
        ("row4", "deep_drop", 12)]

    def argvs(root):
        # The control head draws its dropout, and the set-up of each later
        # job moves the random state.
        return [control_argv(root, bb["ref"], "control", *corpus_flags)] + [
            latent_argv(root, bb[b], f"{b}_{arm}_{seed}", arm, seed,
                        *corpus_flags) for b, arm, seed in jobs]
    train_solos(argvs(folder / "solo"))
    r = train_shared(folder / "shared", argvs(folder / "shared"))
    names = ["control"] + [f"{b}_{arm}_{seed}" for b, arm, seed in jobs]
    return folder, names, r


def test_each_head_of_a_shared_pass_takes_the_steps_of_its_solo_run(
        solo_and_shared):
    folder, names, r = solo_and_shared
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    for name in names:
        base.assert_same_run(folder / "solo", folder / "shared", name)
    assert "16 jobs on one stream" in r.stdout
    assert "latent runs: 15, backbone passes in a step: 4" in r.stdout


def test_the_variations_train_other_heads(solo_and_shared):
    folder, names, r = solo_and_shared
    assert r.returncode == 0, r.stderr[-3000:]
    losses = {name: tuple(row[1] for row in run_files(
        folder / "shared", name)[0][1:]) for name in names}
    assert len(set(losses.values())) == len(names)


def test_a_shared_run_times_the_pass_and_the_step_of_each_head(
        solo_and_shared):
    """The pass of a head with rolled copies holds the time of the copies."""
    folder, _, r = solo_and_shared
    assert r.returncode == 0, r.stderr[-3000:]
    flat, rolled, control = (speed_of(folder / "shared", name) for name in (
        "ref_block_11", "ref_block_k3_11", "control"))
    for speed in (flat, rolled):
        assert speed["jobs"] == 16 and speed["head_seconds"] > 0
        compute = speed["pass_seconds"] + speed["head_seconds"]
        assert 0 < compute < speed["seconds"]
        assert speed["compute_steps_per_second"] == pytest.approx(
            STEPS / compute, rel=1e-2)
    assert rolled["pass_seconds"] > flat["pass_seconds"] > 0
    # The pass of the control head is in its own steps.
    assert control["pass_seconds"] == 0.0 < control["head_seconds"]


# ---------------------------------------------------------------------------
# 5. The eval
# ---------------------------------------------------------------------------

HORIZON = 40                       # three rolled patches, the last one cut
TOL = dict(rtol=1e-4, atol=1e-3)


def contexts(n=256):
    """``(4, n, 1)`` raw windows: a plain walk, another level, left zero
    padding that ends inside a patch, and padding only."""
    rows = torch.stack([walk(n, s, level) for s, level in (
        (0, 50.0), (1, 1e3), (2, 50.0), (3, 50.0))])
    rows[2, :100] = 0.0
    rows[3] = 0.0
    return rows.unsqueeze(-1)


def head_of(model, head=resblock, freq="h"):
    """The head that scores a config of ``freq``: one head, or the head of
    its patch size in the bank of a mean/std or a patch-size backbone."""
    sizes = model.multi_patch_sizes or (W,)
    if model.rev_norm_kind != "meanstd" and not model.multi_patch_sizes:
        return head().eval()
    return bank_of(head, sizes).eval().for_frequency(model, freq)


EVAL_KINDS = {"the sphere": sphere_model, "EWMA": lambda: ewma_model(True),
              "the bank of row 4 of #482": meanstd_model,
              "the bank of patch sizes": bank_model}


@pytest.mark.parametrize("kind", EVAL_KINDS)
@pytest.mark.parametrize("head", [resblock, linear])
def test_a_batch_of_windows_is_the_windows_one_by_one(kind, head):
    model = EVAL_KINDS[kind]()
    h = head_of(model, head)
    batch = forecast_B4_windows(model, h, contexts(), HORIZON, CPU)
    assert batch.shape == (4, Q, HORIZON, 1)
    for i, context in enumerate(contexts()):
        one = forecast_B4(model, h, context, HORIZON, CPU)
        assert one.shape == (Q, HORIZON, 1) and np.isfinite(one).all()
        np.testing.assert_allclose(batch[i], one, **TOL)


@pytest.mark.parametrize("kind", ["the sphere", "the bank of row 4 of #482"])
def test_b4_decodes_each_rolled_latent_alone(kind):
    model = EVAL_KINDS[kind]()
    h, context = head_of(model), contexts()[:1]
    out = forecast_B4(model, h, context[0], HORIZON, CPU)
    with torch.no_grad():
        e_ctx, _ = extract_encoder_latents(model, context, patch_size=getattr(
            h, "patch_size", None))
        rolled = rollout_latent(model, e_ctx, 3)
        want = torch.cat([h(rolled[:, i:i + 1])[0, 0] for i in range(3)], -1)
        mean, stdev = (s[0, -1, 0] for s in (model.rev_norm.mean,
                                             model.rev_norm.stdev))
    want = want[:, :HORIZON] * stdev.clamp(min=1e-5) + mean
    np.testing.assert_allclose(out[..., 0], want.numpy(), **TOL)


def b4_args(module, monkeypatch, *extra):
    return base.eval_args(module, monkeypatch, "--strategy", "B4", *extra)


@pytest.mark.parametrize("hidden,blocks,norm,shape", [
    (None, 1, "none", f"{H}"), (40, 1, "none", "40"), (40, 2, "none", "2 x 40"),
    (40, 1, "layer", "40, norm layer"), (40, 3, "layer", "3 x 40, norm layer"),
    (40, 2, "final", "2 x 40, norm final"),
    (40, 2, "sphere", "2 x 40, norm sphere")])
@pytest.mark.parametrize("gated", [False, True])
def test_the_eval_builds_the_block_off_its_keys(tmp_path, monkeypatch, capsys,
                                                hidden, blocks, norm, shape,
                                                gated):
    module = load_eval_module()
    trained = resblock(hidden=hidden, seed=9, blocks=blocks, norm=norm,
                       gated=gated)
    bb = saved(tmp_path, "bb.pth", sphere_model())
    path = saved(tmp_path, "head.pth", trained)
    args = b4_args(module, monkeypatch, "--backbone-path", bb,
                   "--head-path", path, "--forecast-batch-size", "64")
    _, head = module.load_models(args, CPU)
    assert isinstance(head, ResidualBlockQuantileHead) and not head.training
    assert head.forecast_len == W
    assert head.hidden_layer[0].out_features == (hidden or H)
    assert head.state_dict().keys() == trained.state_dict().keys()
    for key, value in trained.state_dict().items():
        assert torch.equal(head.state_dict()[key], value)
    assert f"residual block head (hidden {shape})" in capsys.readouterr().out
    x = torch.randn(2, 5, H)
    assert torch.equal(head(x), trained.eval()(x))


def deep(size=W, seed=1):
    return resblock(size, hidden=24, seed=seed, blocks=3, norm="layer")


@pytest.mark.parametrize("make,sizes,kind", [
    (meanstd_model, (W,), resblock), (bank_model, SIZES, resblock),
    (bank_model, SIZES, deep)])
def test_the_eval_builds_a_bank_of_blocks_and_scores_b4(
        tmp_path, monkeypatch, make, sizes, kind):
    """The bank of a mean/std backbone under B4, one window at a time and in
    batches (--forecast-batch-size)."""
    import pandas as pd
    module = load_eval_module()
    bb = saved(tmp_path, "bb.pth", make())
    path = saved(tmp_path, "head.pth", bank_of(kind, sizes))
    args = b4_args(module, monkeypatch, "--backbone-path", bb, "--head-path",
                   path, "--forecast-batch-size", "64")
    backbone, bank = module.load_models(args, CPU)
    assert isinstance(bank, ForecastingHeadBank) and bank.sizes == sizes
    assert all(isinstance(h, ResidualBlockQuantileHead)
               for h in bank.heads.values())
    items = [{"target": walk(n, seed).numpy(),
              "start": pd.Period("2020-01-01 00:00", freq="h")}
             for seed, n in enumerate((1200, 700, 90))]
    kwargs = dict(prediction_length=48, device=CPU, strategy="B4",
                  context_pad=args.context_pad)
    head = bank.for_frequency(backbone, "h")
    batched = module.BatchedForecastPredictor(backbone, head, batch_size=2,
                                              **kwargs)
    one_by_one = module.ContrastiveForecasterPredictor(backbone, head,
                                                       **kwargs)
    for got, item in zip(batched.predict(items), items, strict=True):
        want = one_by_one.predict_item(item)
        assert want.forecast_array.shape == (1 + Q, 48)
        assert np.isfinite(want.forecast_array).all()
        np.testing.assert_allclose(got.forecast_array, want.forecast_array,
                                   **TOL)


def test_the_eval_scores_a_head_that_the_shared_trainer_saved(
        solo_and_shared, monkeypatch):
    folder, _, r = solo_and_shared
    assert r.returncode == 0, r.stderr[-3000:]
    module = load_eval_module()
    for bb, name, kind in (("ref", "ref_block_wide_k3_11",
                            ResidualBlockQuantileHead),
                           ("row4", "row4_block_k3_12", ForecastingHeadBank),
                           ("ref", "ref_linear_12",
                            LinearQuantileForecastingHead),
                           ("ref", "control",
                            TransformerQuantileForecastingHead)):
        args = b4_args(
            module, monkeypatch, "--backbone-path", str(folder / f"{bb}.pth"),
            "--head-path", str(folder / "shared" / name / f"{name}_final.pth"))
        _, head = module.load_models(args, CPU)
        assert isinstance(head, kind), name


def test_the_eval_logs_its_wall_time(tmp_path, monkeypatch, capsys):
    module = load_eval_module()
    bb = saved(tmp_path, "bb.pth", sphere_model())
    path = saved(tmp_path, "head.pth", resblock())
    b4_args(module, monkeypatch, "--backbone-path", bb, "--head-path", path,
            "--output-dir", str(tmp_path / "out"))
    monkeypatch.setattr(module, "get_all_dataset_configs", lambda: [])
    module.main()
    assert "Wall time of the eval: " in capsys.readouterr().out


# ---------------------------------------------------------------------------
# 6. The scripts of the report
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def make_jobs():
    return load_script("make_jobs")


def trial_jobs(make_jobs, heads, *flags):
    return make_jobs.make_jobs(make_jobs.parse_args([
        "--heads", str(heads), "--out", "unused", "--backbone", "bb=/x/bb.pth",
        *flags]))


def flag_dict(flags):
    """``{flag: value}`` of a list of flags. A flag with no value has None."""
    values = {}
    for i, flag in enumerate(flags):
        if flag.startswith("--"):
            follows = flags[i + 1] if i + 1 < len(flags) else "--"
            values[flag] = None if follows.startswith("--") else follows
    return values


def test_the_settings_of_the_jobs_are_those_of_the_control_head(make_jobs,
                                                                tmp_path):
    """The control head of the trial backbone as its box trained it. The jobs
    of the trial change the head, its seed, the paths and the run name."""
    box = flag_dict(json.loads(
        (REPORT / "results" / "control_job.jsonl").read_text()))
    (control,) = trial_jobs(make_jobs, tmp_path, "--variations", "control",
                            "--seeds", "20260722")
    paths = {"--backbone-path", "--save-dir", "--run-name"}
    control = flag_dict(control)
    assert control.keys() == box.keys()
    assert {k for k in box if control[k] != box[k]} == paths
    head = set(flag_dict(make_jobs.CONTROL))
    new = {"--head-arch", "--head-hidden-dim", "--head-rollout-depth",
           "--head-seed"}
    for job in map(flag_dict, trial_jobs(make_jobs, tmp_path)):
        assert {k: v for k, v in job.items() if k not in new | paths} == {
            k: v for k, v in box.items() if k not in head | paths}
        assert job["--run-name"].endswith("_s" + job["--head-seed"])


def test_the_trial_has_the_five_variations_with_three_head_seeds(make_jobs,
                                                                 tmp_path):
    trainer = base.load_head_trainer()
    jobs = trial_jobs(make_jobs, tmp_path)
    seen = set()
    for job in jobs:
        args = trainer.parse_args(job)
        trainer.refuse_latent_flags(args)
        assert trainer.is_latent_run(args) and args.seed == 20260722
        seen.add((args.head_arch, args.head_hidden_dim,
                  args.head_rollout_depth, args.head_seed))
    assert len(jobs) == 15 and seen == {
        (arch, hidden, depth, seed) for arch, hidden, depth in (
            ("resblock", None, 0), ("resblock", 1280, 0),
            ("resblock", None, 3), ("resblock", 1280, 3), ("linear", None, 0))
        for seed in (20260722, 20260723, 20260724)}
    assert len({job[job.index("--save-dir") + 1] for job in jobs}) == 15


def test_the_jobs_of_the_search_differ_from_the_control_in_the_head_only(
        make_jobs, tmp_path):
    """The same data, steps and optimizer as the control head."""
    trainer = base.load_head_trainer()
    names = ["b1_w1280", "b2_w1280_sphere", "b4_w1280_layer", "b8_w640",
             "b4_w1280_layer_drop10", "b4_w1280_k3", "b2_w320_layer_drop5_k1",
             "b4_w1280_layer_k3_c25", "b4_w1280_layer_gate",
             "b8_w1280_layer_lr5_warm1000_cosine"]
    jobs = trial_jobs(make_jobs, tmp_path, "--variations", ",".join(names),
                      "--seeds", "20260722")
    box = flag_dict(json.loads(
        (REPORT / "results" / "control_job.jsonl").read_text()))
    head = set(flag_dict(make_jobs.CONTROL)) | {
        "--head-hidden-dim", "--head-blocks", "--head-norm", "--head-seed",
        "--head-block-dropout", "--head-rollout-depth", "--head-copy-share",
        "--head-gated", "--pass-dtype"}
    rate = {"--lr", "--warmup-steps", "--schedule"}
    paths = {"--backbone-path", "--save-dir", "--run-name"}
    shapes = [(1, 1280, "none", 0.0, 0), (2, 1280, "sphere", 0.0, 0),
              (4, 1280, "layer", 0.0, 0), (8, 640, "none", 0.0, 0),
              (4, 1280, "layer", 0.1, 0), (4, 1280, "none", 0.0, 3),
              (2, 320, "layer", 0.05, 1), (4, 1280, "layer", 0.0, 3),
              (4, 1280, "layer", 0.0, 0), (8, 1280, "layer", 0.0, 0)]
    for job, shape in zip(jobs, shapes, strict=True):
        args = trainer.parse_args(job)
        trainer.refuse_latent_flags(args)
        assert args.pass_dtype == "fp16"
        assert shape == (args.head_blocks, args.head_hidden_dim,
                         args.head_norm, args.head_block_dropout,
                         args.head_rollout_depth)
        assert args.head_gated == ("--head-gated" in job)
        assert {k: v for k, v in flag_dict(job).items()
                if k not in head | paths | rate} == {
            k: v for k, v in box.items() if k not in head | paths | rate}
        assert (args.lr, args.warmup_steps, args.schedule) == (
            (1e-3, 0, "constant") if job is not jobs[-1]
            else (5e-4, 1000, "cosine"))


def test_fp32_at_the_end_of_a_name_changes_the_pass_and_the_name_only(
        make_jobs, tmp_path):
    """The fp32 check of the step-4 heads: the same head, seed, data and
    steps as the fp16 head, with a fp32 pass and a name of its own."""
    trainer = base.load_head_trainer()
    name = "b8_w1280_layer_k3_c25_lr5_warm1000_cosine"
    fp16, fp32 = (trial_jobs(make_jobs, tmp_path, "--variations", v,
                             "--seeds", "20260722")[0]
                  for v in (name, f"{name}_fp32"))
    assert trainer.parse_args(fp16).pass_dtype == "fp16"
    assert trainer.parse_args(fp32).pass_dtype == "fp32"
    names = {"--save-dir", "--run-name", "--pass-dtype"}
    assert {k: v for k, v in flag_dict(fp16).items() if k not in names} == {
        k: v for k, v in flag_dict(fp32).items() if k not in names}
    assert flag_dict(fp32)["--run-name"] == flag_dict(fp16)["--run-name"].replace(
        "_cosine_s", "_cosine_fp32_s")


def test_a_head_with_its_final_file_gets_no_job(make_jobs, tmp_path):
    tag = make_jobs.head_tag("bb", 30000, "linear", 20260723)
    (tmp_path / tag).mkdir()
    (tmp_path / tag / f"qhead_{tag}_final.pth").touch()
    jobs = trial_jobs(make_jobs, tmp_path, "--variations", "block,linear")
    assert len(jobs) == 5 and not any(tag in " ".join(job) for job in jobs)


@pytest.mark.parametrize("name,text", [
    ("b4_w848_layer_gate_lr5_warm1000_cosine", "4 blocks, width 848, "
     "LayerNorm, SwiGLU, rate 5e-4, warm-up, cosine rate"),
    ("b2_w1280_sphere_gate_drop10_k3_c25_wsd", "2 blocks, sphere, SwiGLU, "
     "dropout 0.1, 3 rolled latents (25%), final decay of the rate"),
    ("b4_w1280_layer_k1", "4 blocks, LayerNorm, 1 rolled latent (50%)"),
    ("b1_w1280_final_k3", "1 block, final LayerNorm, 3 rolled latents (75%)")])
def test_the_plot_of_the_search_labels_each_part_of_a_name(make_jobs, name,
                                                           text):
    plot = load_script("plot_search_losses")
    assert make_jobs.SEARCH.fullmatch(name)
    assert plot.label(name) == text
    assert "--heads <title>=<variation>,<variation>" in plot.__doc__


def test_the_shell_scripts_name_the_heads_as_the_jobs_do(make_jobs):
    scripts = REPORT / "scripts"
    for name in ("trial_env", "train_trial", "score_trial"):
        subprocess.run(["bash", "-n", str(scripts / f"{name}.sh")], check=True)
    r = subprocess.run(
        ["bash", "-c", f'HERE={scripts}; . "$HERE/trial_env.sh"; trial_tags; '
                       f'echo "$NAME"'],
        capture_output=True, text=True, check=True)
    *tags, name = r.stdout.split()
    assert tags == [make_jobs.head_tag(name, 30000, v, s)
                    for v in make_jobs.TRIAL for s in make_jobs.SEEDS]
    # The heads that the compile reads.
    heads = load_script("compile_trial").trial_heads(30000)
    assert [tag for tag, _, _ in heads] == tags


# In place of python3 for train_trial.sh: make_jobs.py runs, and the trainer
# becomes the header of the requests that its stream sends. It prints no token
# of the machine.
STUB_PYTHON = """#!/bin/bash
case "$*" in
  *make_jobs.py*) exec {python} "$@" ;;
esac
exec {python} -c "
from src.gift_pretrain import _session_and_headers
header = _session_and_headers()[1].get('authorization')
known = (None, 'Bearer ', 'Bearer hf_file')
print('authorization:', header if header in known else 'another token')"
"""


def train_trial(tmp_path, **settings):
    """train_trial.sh with the stub trainer, for one head of a stub backbone.
    The machine has a token in each place where the Hub client looks."""
    bin_dir, backbone = tmp_path / "bin", tmp_path / "bb.pth"
    bin_dir.mkdir(exist_ok=True)
    (bin_dir / "python3").write_text(STUB_PYTHON.format(python=sys.executable))
    (bin_dir / "python3").chmod(0o755)
    backbone.write_text("a backbone")
    (tmp_path / "cached").write_text("hf_cached")
    tokens = dict.fromkeys(("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN",
                            "HUGGINGFACE_TOKEN"), "hf_environment")
    env = {k: v for k, v in os.environ.items() if k not in (
        "CODE", "EXTRA", "BATCH", "STREAM_LOCK", "TOKEN_FILE",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN")}
    env.update(tokens, HF_TOKEN_PATH=str(tmp_path / "cached"),
               PATH=f"{bin_dir}:{os.environ['PATH']}", DEVICE="cpu",
               BB=str(backbone), BASE=str(tmp_path / "trial"), STEPS="4",
               BB_SHA=hashlib.sha256(b"a backbone").hexdigest(),
               VARIATIONS="linear", SEEDS="20260722", PROBE_STEPS="0")
    env.update(settings)
    r = subprocess.run(["bash", str(REPORT / "scripts" / "train_trial.sh")],
                       capture_output=True, text=True, env=env, timeout=300)
    return r, tmp_path / "trial" / "logs"


def test_the_trial_reads_the_stream_with_no_token(tmp_path):
    """The stream sends no token of the environment and no cached token: its
    requests have no authorization header."""
    pytest.importorskip("huggingface_hub")
    r, logs = train_trial(tmp_path)
    assert "train train: rc=0" in r.stdout, r.stdout + r.stderr
    assert (logs / "train.log").read_text() == "authorization: None\n"


def test_a_token_file_gives_the_token_of_the_stream(tmp_path):
    pytest.importorskip("huggingface_hub")
    (tmp_path / "token.txt").write_text("hf_file\n")
    r, logs = train_trial(tmp_path, TOKEN_FILE=str(tmp_path / "token.txt"))
    assert "train train: rc=0" in r.stdout, r.stdout + r.stderr
    assert (logs / "train.log").read_text() == "authorization: Bearer hf_file\n"
    r, _ = train_trial(tmp_path, TOKEN_FILE=str(tmp_path / "absent.txt"))
    assert r.returncode == 2 and "ABORT: no token file" in r.stdout


def test_the_speed_probe_is_in_the_folder_that_the_compile_reads(tmp_path):
    pytest.importorskip("huggingface_hub")
    _, logs = train_trial(tmp_path, PROBE_STEPS="3")
    (job,) = map(json.loads, (logs / "probe.jsonl").read_text().splitlines())
    folder = tmp_path / "trial" / load_script("compile_trial").PROBE
    assert Path(flag_dict(job)["--save-dir"]).parent == folder


def test_a_second_start_keeps_the_jobs_of_the_trial(tmp_path):
    """The Runner starts the script again for the speed probe. No head trains
    again, and the list of the jobs stays."""
    pytest.importorskip("huggingface_hub")
    _, logs = train_trial(tmp_path)
    jobs = (logs / "train.jsonl").read_text()
    (job,) = map(json.loads, jobs.splitlines())
    folder = Path(flag_dict(job)["--save-dir"])
    folder.mkdir(parents=True)
    (folder / f"qhead_{folder.name}_final.pth").write_text("a head")
    r, _ = train_trial(tmp_path, PROBE_STEPS="3")
    assert "SKIP train" in r.stdout and "train probe: rc=0" in r.stdout
    assert r.returncode == 0, r.stdout + r.stderr
    assert (logs / "train.jsonl").read_text() == jobs


def naive_table():
    with open(REPO_ROOT / "paper/data/gift_eval/seasonal_naive.csv") as f:
        return list(csv.DictReader(f))


def eval_folder(gift, mase, crps):
    """An eval folder whose GM-Relative MASE and CRPS are ``mase``/``crps``,
    with the log of a shard that took 2.5 s for each config."""
    (gift / "shard_0").mkdir(parents=True)
    rows = naive_table()
    with open(gift / "all_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row, **{
                "eval_metrics/MASE[0.5]": mase * float(
                    row["eval_metrics/MASE[0.5]"]),
                "eval_metrics/mean_weighted_sum_quantile_loss": crps * float(
                    row["eval_metrics/mean_weighted_sum_quantile_loss"])}))
    (gift / "shard_0" / "shard.log").write_text("".join(
        f"  [{i + 1:3d}/97] {row['dataset']:45s} MASE=  1.0000  (2.5s)\n"
        for i, row in enumerate(rows)))


def loss_file(path, value, depth=0):
    copies = [f"loss_f{j}" for j in range(depth + 1)] if depth else []
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "loss", "hf_rows_consumed", *copies])
        for step in range(1, 2001):
            early = 10.0 if step <= 1000 else 0.0
            writer.writerow([step, value + early, step,
                             *[value - 0.01 + early for _ in copies]])


def speed_file(path, seconds=100.0, **changes):
    path.write_text(json.dumps(dict(
        dict(run="x", head="a head", head_params=195_168, steps=2000,
             seconds=seconds, steps_per_second=2000 / seconds, jobs=15,
             pass_seconds=40.0, head_seconds=10.0,
             compute_steps_per_second=40.0, device="RTX 4090"), **changes)))


# GM-Relative MASE of the first seed of each variation. The next seeds have
# 0.02 and 0.04 more.
MASE = {"block": 0.95, "block_wide": 0.94, "block_k3": 0.9,
        "block_wide_k3": 0.89, "linear": 0.97}


def trial_tag(variation, seed):
    """The name of a head of 2,000 steps on the trial backbone."""
    name = load_script("compile_trial").NAME
    return load_script("make_jobs").head_tag(name, 2000, variation, seed)


@pytest.fixture()
def trial_folder(tmp_path, make_jobs):
    """The 15 heads of the trial, the control head and its speed probe."""
    root = tmp_path / "trial" / "heads"
    for variation, mase in MASE.items():
        for i, seed in enumerate(make_jobs.SEEDS):
            tag, by = trial_tag(variation, seed), 0.02 * i
            eval_folder(root / tag / "gift", mase + by, 0.6 + by)
            loss_file(root / tag / f"qhead_{tag}_losses.csv", 0.17,
                      3 if variation.endswith("k3") else 0)
            speed_file(root / tag / f"qhead_{tag}_speed.json")
    control = tmp_path / "control_head"
    eval_folder(control / "gift", 0.93, 0.66)
    loss_file(control / "qhead_c_losses.csv", 0.165)
    (tmp_path / "control.log").write_text(
        "Forecasting head [transformer-q]: 2,512,784 trainable params\n"
        "[shared] 1000 steps: 12.59 steps/s since the start, 15.5 steps/s\n"
        "[shared] 2000 steps: 8.00 steps/s since the start, 7.7 steps/s\n")
    probe = tmp_path / "trial" / "probe_sync" / "c"
    probe.mkdir(parents=True)
    speed_file(probe / "qhead_c_speed.json", compute_steps_per_second=10.0)
    return tmp_path


def compiled(trial_folder, out, *flags):
    compile_trial = load_script("compile_trial")
    compile_trial.main([
        "--base", str(trial_folder / "trial"), "--out", str(out), "--control",
        str(trial_folder / "control_head"), "--control-log",
        str(trial_folder / "control.log"), "--steps", "2000", *flags])
    return compile_trial


def test_compile_writes_one_line_for_each_head_and_the_control(
        trial_folder, tmp_path, make_jobs):
    pytest.importorskip("gift_eval")
    compiled(trial_folder, tmp_path / "report")
    results = tmp_path / "report" / "results"
    rows = list(csv.DictReader(open(results / "trial_scores.csv")))
    assert [(r["variation"], r["seed"]) for r in rows] == [
        (v, str(s)) for v in make_jobs.TRIAL for s in make_jobs.SEEDS] + [
        ("control", "20260722")]
    assert [float(r["gm_mase"]) for r in rows] == pytest.approx(
        [MASE[v] + by for v in make_jobs.TRIAL for by in (0.0, 0.02, 0.04)]
        + [0.93], rel=1e-5)
    assert [float(r["gm_crps"]) for r in rows] == pytest.approx(
        [0.6, 0.62, 0.64] * 5 + [0.66], rel=1e-5)
    first, k3, control = rows[0], rows[6], rows[15]
    assert all(r["configs"] == "97" for r in rows)
    assert float(first["train_loss"]) == pytest.approx(0.17)
    assert float(first["train_loss_f0"]) == pytest.approx(0.17)
    assert float(k3["train_loss_f0"]) == pytest.approx(0.16)
    assert float(first["eval_seconds"]) == pytest.approx(97 * 2.5)
    assert (first["params"], first["steps"], first["jobs"]) == (
        "195168", "2000", "15")
    assert float(first["compute_seconds"]) == 50.0
    assert float(first["steps_per_second"]) == 20.0
    assert (control["params"], control["steps"]) == ("2512784", "2000")
    assert float(control["steps_per_second"]) == 8.0
    assert float(control["train_seconds"]) == 250.0
    # The speed probe of the control head, for its 2,000 steps.
    assert float(control["compute_steps_per_second"]) == 10.0
    assert float(control["compute_seconds"]) == 200.0


def test_compile_gives_the_spread_of_each_variation(trial_folder, tmp_path,
                                                    make_jobs):
    pytest.importorskip("gift_eval")
    compiled(trial_folder, tmp_path / "report")
    rows = {r["variation"]: r for r in csv.DictReader(open(
        tmp_path / "report" / "results" / "trial_variations.csv"))}
    assert list(rows) == make_jobs.TRIAL + ["control"]
    for variation in make_jobs.TRIAL:
        assert rows[variation]["heads"] == "3"
        assert float(rows[variation]["gm_mase"]) == pytest.approx(
            MASE[variation] + 0.02, rel=1e-5)
        assert float(rows[variation]["gm_mase_std"]) == pytest.approx(
            0.02, rel=1e-4)
    assert rows["control"]["gm_mase_std"] == ""


def test_compile_divides_each_config_by_the_control_head(trial_folder,
                                                         tmp_path, make_jobs):
    pytest.importorskip("gift_eval")
    compile_trial = compiled(trial_folder, tmp_path / "report")
    lines = [dict(head=trial_tag("block", s), variation="block")
             for s in make_jobs.SEEDS[:2]]
    table = compile_trial.ratios(trial_folder / "trial", lines,
                                 trial_folder / "control_head")
    assert list(table) == ["block"] and len(table["block"]) == 97
    want = (0.95 * 0.97) ** 0.5 / 0.93
    assert all(r == pytest.approx(want) for r in table["block"].values())
    groups = compile_trial.by_horizon(table["block"])
    assert [h for h, _, _ in groups] == [1, 2, 3, 4, 30, 38, 45, 57]
    assert sum(n for _, _, n in groups) == 97
    plot = tmp_path / "report" / "plots" / "trial_mase_by_horizon.png"
    assert plot.stat().st_size > 10_000


def keep_configs(table, keep, rename=None):
    """Cut a result table to its first ``keep`` configs. ``rename`` is the new
    name of the first one."""
    rows = list(csv.DictReader(open(table)))[:keep]
    if rename is not None:
        rows[0]["dataset"] = rename
    with open(table, "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


TABLE = "gift/all_results.csv"
# What is wrong in the folder of one head, and what the stop says of it.
BROKEN = {
    "no folder": (lambda d: shutil.rmtree(d), "no gift/all_results.csv"),
    "no score": (lambda d: (d / TABLE).unlink(), "no gift/all_results.csv"),
    "no eval log": (lambda d: (d / "gift/shard_0/shard.log").unlink(),
                    "no gift/shard_0/shard.log"),
    "no losses": (lambda d: next(d.glob("*_losses.csv")).unlink(),
                  "no qhead_losses.csv"),
    "no speed": (lambda d: next(d.glob("*_speed.json")).unlink(),
                 "no qhead_speed.json"),
    "a score that stopped": (lambda d: keep_configs(d / TABLE, 96),
                             "96 configs, not 97"),
    "another config": (lambda d: keep_configs(d / TABLE, 97, "a/H/short"),
                       "not in the control head: a/H/short")}


@pytest.mark.parametrize("kind", BROKEN)
def test_compile_stops_with_the_name_of_a_head_that_is_not_complete(
        trial_folder, tmp_path, kind):
    """No mean over other heads, other seeds or other configs."""
    spoil, why = BROKEN[kind]
    heads = trial_folder / "trial" / "heads"
    spoil(heads / trial_tag("block_wide", 20260723))
    with pytest.raises(SystemExit) as stop:
        compiled(trial_folder, tmp_path / "report")
    (line,) = [x for x in str(stop.value).splitlines() if "block" in x]
    assert "block_wide_s20260723: " in line and why in line
    assert not (tmp_path / "report").exists()


def test_compile_names_each_head_that_is_not_complete(trial_folder, tmp_path):
    heads = trial_folder / "trial" / "heads"
    keep_configs(heads / trial_tag("block", 20260722) / TABLE, 3)
    shutil.rmtree(heads / trial_tag("linear", 20260724))
    with pytest.raises(SystemExit) as stop:
        compiled(trial_folder, tmp_path / "report")
    assert "block_s20260722: 3 configs, not 97" in str(stop.value)
    assert "linear_s20260724: no gift/all_results.csv" in str(stop.value)


def test_compile_stops_with_no_probe_or_with_a_cut_control(trial_folder,
                                                           tmp_path):
    """The probe of commit 29a4a81f has a clock that does not wait for the
    GPU. Its folder `probe` gives no speed."""
    trial = trial_folder / "trial"
    (trial / "probe_sync").rename(trial / "probe")
    with pytest.raises(SystemExit, match="control: 0 speed probes in"):
        compiled(trial_folder, tmp_path / "report")
    (trial / "probe").rename(trial / "probe_sync")
    keep_configs(trial_folder / "control_head" / TABLE, 96)
    with pytest.raises(SystemExit, match="control: 96 configs, not 97"):
        compiled(trial_folder, tmp_path / "report")


def test_compile_takes_a_dry_run_with_its_flag_only(trial_folder, tmp_path):
    """score_trial.sh of a dry run gives 2 configs of the control head."""
    pytest.importorskip("gift_eval")
    for table in (trial_folder / "trial").glob("heads/*/" + TABLE):
        keep_configs(table, 2)
    with pytest.raises(SystemExit, match="2 configs, not 97"):
        compiled(trial_folder, tmp_path / "report")
    compiled(trial_folder, tmp_path / "report", "--configs", "2")
    rows = list(csv.DictReader(open(
        tmp_path / "report" / "results" / "trial_scores.csv")))
    assert [r["configs"] for r in rows] == ["2"] * 15 + ["97"]
    keep_configs(next((trial_folder / "trial").glob("heads/*/" + TABLE)), 1)
    with pytest.raises(SystemExit, match="1 configs, not 2"):
        compiled(trial_folder, tmp_path / "report", "--configs", "2")


def test_the_horizon_of_a_config_is_the_one_of_gift_eval():
    """The table of lengths against the datasets of GIFT-Eval."""
    module = load_eval_module()
    compile_trial = load_script("compile_trial")
    gift_eval = pytest.importorskip("gift_eval.data")
    checked = 0
    for dataset in ("m4_yearly", "m4_monthly", "m4_daily", "m4_weekly",
                    "m4_hourly", "ett1/15T", "ett1/H", "ett1/D", "ett1/W",
                    "hospital", "us_births/M", "bizitobs_application"):
        terms = ("short", "medium", "long") if dataset in (
            module.MED_LONG_DATASETS.split()) else ("short",)
        for term in terms:
            try:
                length = gift_eval.Dataset(name=dataset,
                                           term=term).prediction_length
            except (FileNotFoundError, TypeError):
                pytest.skip("no GIFT-Eval data on this machine")
            config, _ = module.get_ds_config_name(dataset, term)
            assert compile_trial.horizon_patches(config) == -(-length // W)
            checked += 1
    assert checked == 18


# The source of a step-4 stop (collect_step4.py). The box copy has copies of
# the elisa score files, with no head folder next to them.
STEP4_RUN = "g166b_x_ab99_test"


def step4_stop(folder, k, mase, crps=0.66, head=True):
    """One stop of a step-4 folder: its score file and, with ``head``, its
    head folder with the eval table. Returns the score file."""
    collect = load_script("collect_step4")
    tag = (f"{STEP4_RUN}_bb{k}k_h{collect.HEAD_STEPS}_{collect.VARIATION}"
           f"_s{collect.SEED}")
    if head:
        eval_folder(folder / STEP4_RUN / "heads" / tag / "gift", mase, crps)
    score = folder / STEP4_RUN / "results" / f"score_{tag}.txt"
    score.parent.mkdir(parents=True, exist_ok=True)
    score.write_text(f"{mase:.4f}\n")
    return score


@pytest.fixture()
def step4_folders(tmp_path, monkeypatch):
    """elisa: 75k and 166k. The box copy: 10k and 25k, the copies of the 2
    elisa score files, and a stopped run with a head folder and no score."""
    collect = load_script("collect_step4")
    eval_folder(tmp_path / "control" / "gift", 0.93, 0.66)
    monkeypatch.setattr(collect, "CONTROL", tmp_path / "control")
    elisa, box = tmp_path / "step4b", tmp_path / "step4box"
    for k, mase in ((75, 0.95), (166, 0.94)):
        step4_stop(elisa, k, mase, crps=0.65)
        step4_stop(box, k, mase, head=False)
    for k, mase in ((10, 1.02), (25, 0.97)):
        step4_stop(box, k, mase, crps=0.70)
    (box / "g166b_x_ab98_stopped" / "heads" / "a_tag").mkdir(parents=True)
    return collect, elisa, box


def test_each_step4_stop_comes_from_the_folder_of_its_head(step4_folders,
                                                           tmp_path):
    collect, elisa, box = step4_folders
    for folders in ([elisa, box], [box, elisa]):
        out = tmp_path / f"report_{folders[0].name}"
        collect.collect_step4(folders, out)
        rows = list(csv.DictReader(open(out / "results/step4_scores.csv")))
        assert [(r["run"], r["stop_k"]) for r in rows] == [
            (STEP4_RUN, str(k)) for k in (10, 25, 75, 166)]
        assert [float(r["gm_mase"]) for r in rows] == pytest.approx(
            [1.02, 0.97, 0.95, 0.94], rel=1e-6)
        # The eval table of each stop is that of its source.
        assert [float(r["gm_crps"]) for r in rows] == pytest.approx(
            [0.70, 0.70, 0.65, 0.65], rel=1e-6)
        configs = out / "results" / "step4_per_config"
        assert sorted(p.name for p in configs.iterdir()) == [
            f"{STEP4_RUN}.csv"]
        assert len(list(csv.DictReader(open(
            configs / f"{STEP4_RUN}.csv")))) == 4 * 97


def test_a_step4_stop_with_two_sources_or_no_source_stops(step4_folders,
                                                          tmp_path):
    collect, elisa, box = step4_folders
    out = tmp_path / "report"
    copy = step4_stop(box, 75, 0.95)  # the box also has the head of 75k
    with pytest.raises(SystemExit, match=f"two sources of {STEP4_RUN} at 75k"):
        collect.collect_step4([elisa, box], out)
    shutil.rmtree(copy.parents[1] / "heads" / copy.stem[len("score_"):])
    copy.write_text("0.9600\n")
    with pytest.raises(SystemExit, match="not the score file of its source"):
        collect.collect_step4([elisa, box], out)
    copy.write_text("0.9500\n")
    with pytest.raises(SystemExit, match=f"no source of {STEP4_RUN} at 75k"):
        collect.collect_step4([box], out)
    assert not out.exists()


def test_the_margin_is_the_signed_distance_of_the_deciding_gap_to_the_noise():
    """step4_verdicts.py: positive for "worse" and "better", negative or 0
    for "no clear difference", and its size is the distance to the
    nearest threshold."""
    verdicts = load_script("step4_verdicts")
    assert verdicts.margin([0.03, 0.05], 0.02) == pytest.approx(0.01)
    assert verdicts.margin([-0.05, -0.03], 0.02) == pytest.approx(0.01)
    assert verdicts.margin([0.015, 0.03], 0.02) == pytest.approx(-0.005)
    assert verdicts.margin([-0.03, -0.018], 0.02) == pytest.approx(-0.002)
    rng = np.random.default_rng(0)
    for _ in range(200):
        gaps = list(rng.normal(0, 0.02, 6))
        word = verdicts.RULE.verdict(gaps, 0.02, True)
        assert (verdicts.margin(gaps, 0.02) > 0) == (word != "no clear difference")


def skip_log(path, run, stops, steps=(), starts=1, variation=None):
    """A train log of step 4: the lines "Training for" of the heads of
    ``stops`` and, in each start, a skip line of each head at each step."""
    collect = load_script("collect_step4")
    variation = variation or collect.VARIATION
    tags = [f"{run}_bb{k}k_h30k_{variation}_s{collect.SEED}" for k in stops]
    lines = []
    for _ in range(starts):
        lines.append("train_heads_tf32: TF32 on in matmul and cuDNN\n")
        lines += [f"[qhead_{t}] Training for 30000 steps, bs=256\n" for t in tags]
        lines += [f"[qhead_{t}]   [step {s}] NaN/Inf loss detected, skipping "
                  f"batch (total skips: {i + 1})\n"
                  for i, s in enumerate(steps) for t in tags]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines))


def scores_file(path, stops_of_run):
    """A step4_scores.csv with one line for each run and stop."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["series", "run", "stop_k", "gm_mase", "gm_crps",
                         "configs"])
        for run, stops in stops_of_run.items():
            writer.writerows([run, run, k, 0.95, 0.66, 97] for k in stops)


def test_the_skip_steps_of_each_head_are_in_one_line(tmp_path, capsys):
    """step4_skips.py: one line for each head with skips, with its steps.
    A step of two starts is one step. A run with no skip has no line."""
    skips = load_script("step4_skips")
    elisa, box, out = tmp_path / "step4b", tmp_path / "step4box", tmp_path / "out"
    scores_file(out / "results" / "step4_scores.csv",
                {"g166b_x_ab04": [10, 25, 75, 166], "g166b_x_ab05": [10, 25]})
    skip_log(elisa / "g166b_x_ab04/logs/train_75_166.log", "g166b_x_ab04",
             [75, 166], [92, 500])
    skip_log(box / "g166b_x_ab04/logs/train_10_25.log", "g166b_x_ab04",
             [10, 25], [92, 500], starts=2)
    skip_log(box / "g166b_x_ab05/logs/train_10_25.log", "g166b_x_ab05", [10, 25])
    skips.main(["--scores", str(out / "results" / "step4_scores.csv"),
                "--out", str(out), str(elisa), str(box)])
    rows = list(csv.DictReader(open(out / "results" / "step4_skip_steps.csv")))
    assert [(r["run"], r["stop_k"], r["folder"], r["skipped_batches"], r["steps"])
            for r in rows] == [("g166b_x_ab04", str(k), folder, "2", "92 500")
                               for k, folder in ((10, "step4box"), (25, "step4box"),
                                                 (75, "step4b"), (166, "step4b"))]
    assert "g166b_x_ab04: 4 of 4 heads skip, the same steps" in capsys.readouterr().out
    lines = list(csv.DictReader(open(out / "results" / "step4_skips.csv")))
    assert [(l["folder"], l["run"], l["skipped_batches"]) for l in lines] == [
        ("step4b", "g166b_x_ab04", "2"), ("step4box", "g166b_x_ab04", "2"),
        ("step4box", "g166b_x_ab05", "0")]
    skip_log(elisa / "g166b_x_ab04/logs/train_75_166.log", "g166b_x_ab04",
             [75, 166], [92, 501])
    skips.main(["--scores", str(out / "results" / "step4_scores.csv"),
                "--out", str(out), str(elisa), str(box)])
    assert "4 of 4 heads skip, not the same steps" in capsys.readouterr().out


# The fp32 check of ab04 (step4_fp32.py). The two references have a gap of
# 0.01 (GM-MASE) and 0.005 (GM-CRPS): the noise of the rule. The fp16 run is
# "no clear difference" on GM-MASE (margin -0.008) and "better" on GM-CRPS
# (+0.0011). The fp32 run has 0.0005 less GM-MASE and 0.002 more GM-CRPS.
FP32_STOPS = [10, 25, 50, 75, 100, 125, 150, 166]
FP16_GAPS = {"gm_mase": [0.02, 0.01, -0.004, -0.006, -0.005, -0.003, -0.002, -0.007],
             "gm_crps": [0.01, 0.005, -0.0062, -0.0061, -0.007, -0.008, -0.009,
                         -0.0075]}
REFS = {"gm_mase": (0.95, 0.96), "gm_crps": (0.66, 0.665)}
FP32_SHIFT = {"gm_mase": -0.0005, "gm_crps": 0.002}


def fp16_value(metric, i):
    return sum(REFS[metric]) / 2 + FP16_GAPS[metric][i]


@pytest.fixture()
def fp32_check(tmp_path, monkeypatch):
    """A report folder with the files of the fp16 run, and a fp32 folder
    with the 8 fp32 heads: their scores and 2 train logs. The fp32 head of
    25k skips one batch (step 92, in 2 starts)."""
    fp32 = load_script("step4_fp32")
    run = fp32.RUN
    eval_folder(tmp_path / "control" / "gift", 0.93, 0.66)
    monkeypatch.setattr(fp32.collect_step4, "CONTROL", tmp_path / "control")
    results = tmp_path / "report" / "results"
    results.mkdir(parents=True)
    with open(results / "step4_scores.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["series", "run", "stop_k", "gm_mase", "gm_crps", "configs"])
        for seed, (series, name) in enumerate(((fp32.step4_verdicts.SEED1, "ref1"),
                                              (fp32.step4_verdicts.SEED2, "ref2"))):
            writer.writerows([series, name, k, f"{REFS['gm_mase'][seed]:.6f}",
                              f"{REFS['gm_crps'][seed]:.6f}", 97] for k in FP32_STOPS)
        writer.writerows(["Instance normalization", run, k,
                          f"{fp16_value('gm_mase', i):.6f}",
                          f"{fp16_value('gm_crps', i):.6f}", 97]
                         for i, k in enumerate(FP32_STOPS))
    (results / "search_scores.csv").write_text(
        "variation,seed,gm_mase,gm_crps\n"
        + "".join(f"{fp32.SELECTED},{s},{m},{c}\n" for s, m, c in (
            (1, 0.927, 0.652), (2, 0.928, 0.6525), (3, 0.929, 0.653)))
        + "b4_w1280,1,0.99,0.70\n")
    (results / "step4_skip_steps.csv").write_text(
        "run,stop_k,folder,log,skipped_batches,steps\n"
        + "".join(f"{run},{k},step4b,train.log,3,92 295 527\n" for k in FP32_STOPS)
        + "g166b_x_ab05,10,step4b,train.log,5,1 2 3 4 5\n")
    (results / "step4_verdicts.csv").write_text(
        "metric,row,verdict,margin\ngm_mase,4,no clear difference,-0.0080\n"
        "gm_mase,5,worse,+0.0100\ngm_crps,4,better,+0.0011\n")
    folder = tmp_path / "step4_fp32"
    for i, k in enumerate(FP32_STOPS):
        tag = f"{run}_bb{k}k{fp32.HEAD}"
        mase, crps = (fp16_value(m, i) + FP32_SHIFT[m] for m in fp32.METRICS)
        eval_folder(folder / run / "heads" / tag / "gift", mase, crps)
        score = folder / run / "results" / f"score_{tag}.txt"
        score.parent.mkdir(parents=True, exist_ok=True)
        score.write_text(f"{mase:.4f}\n")
    logs = folder / run / "logs"
    skip_log(logs / "train_10_25_50_75.log", run, [10, 25, 50, 75],
             variation=fp32.VARIATION)
    with open(logs / "train_10_25_50_75.log", "a") as f:
        for start in range(2):
            f.write(f"[qhead_{run}_bb25k{fp32.HEAD}]   [step 92] NaN/Inf loss "
                    f"detected, skipping batch (total skips: 1)\n")
    skip_log(logs / "train_100_125_150_166.log", run, [100, 125, 150, 166],
             variation=fp32.VARIATION)
    return fp32, tmp_path / "report", folder


def test_the_fp32_check_gives_each_stop_and_both_verdicts(fp32_check):
    fp32, report, folder = fp32_check
    fp32.main(["--out", str(report), str(folder)])
    rows = list(csv.DictReader(open(report / "results" / "step4_fp32.csv")))
    assert list(rows[0]) == fp32.COLUMNS
    assert [(r["metric"], int(r["stop_k"])) for r in rows] == [
        (m, k) for m in fp32.METRICS for k in FP32_STOPS]
    for r in rows:
        m, i = r["metric"], FP32_STOPS.index(int(r["stop_k"]))
        assert float(r["fp16"]) == pytest.approx(fp16_value(m, i), abs=1e-6)
        assert float(r["fp32"]) == pytest.approx(fp16_value(m, i) + FP32_SHIFT[m],
                                                 abs=1e-6)
        assert float(r["fp32_minus_fp16"]) == pytest.approx(FP32_SHIFT[m], abs=2e-6)
        # the standard deviation of the 3 seeds of the selected head only
        assert r["head_seed_noise"] == {"gm_mase": "0.001000", "gm_crps": "0.000500"}[m]
        assert r["head_seed_noise_source"] == (
            f"results/search_scores.csv: the standard deviation of the 3 head "
            f"seeds of {fp32.SELECTED} (1 2 3)")
        assert r["above_noise"] == {"gm_mase": "no", "gm_crps": "yes"}[m]
        assert r["skipped_fp16"] == "3"
        assert r["skipped_fp32"] == ("1" if r["stop_k"] == "25" else "0")
        assert r["fp32_missing_stops"] == ""
    verdicts = {(r["metric"], r["verdict_fp16"], r["margin_fp16"], r["verdict_fp32"],
                 r["margin_fp32"]) for r in rows}
    assert verdicts == {
        ("gm_mase", "no clear difference", "-0.0080", "no clear difference", "-0.0075"),
        ("gm_crps", "better", "+0.0011", "no clear difference", "-0.0009")}


def test_the_fp32_check_stops_with_a_missing_stop_or_head(fp32_check):
    fp32, report, folder = fp32_check
    args = ["--out", str(report), str(folder)]
    last = next((folder / fp32.RUN / "results").glob("score_*_bb166k_*.txt"))
    last.rename(folder / "removed.txt")
    with pytest.raises(SystemExit, match="no fp32 score at 166k"):
        fp32.main(args)
    fp32.main(["--allow-missing", *args])
    rows = list(csv.DictReader(open(report / "results" / "step4_fp32.csv")))
    assert len(rows) == 2 * 7
    assert {(r["verdict_fp32"], r["margin_fp32"], r["fp32_missing_stops"])
            for r in rows} == {("partial", "", "166k")}
    (folder / "removed.txt").rename(last)
    (folder / fp32.RUN / "logs" / "train_100_125_150_166.log").unlink()
    with pytest.raises(SystemExit, match="no train log .* 100k, 125k, 150k, 166k"):
        fp32.main(args)


@pytest.mark.parametrize("stop,verdicts", [
    (75, {("gm_mase", "partial", ""), ("gm_crps", "partial", "")}),
    (10, {("gm_mase", "no clear difference", "-0.0075"),
          ("gm_crps", "no clear difference", "-0.0009")})])
def test_a_missing_stop_from_50k_on_makes_the_fp32_verdict_partial(
        fp32_check, stop, verdicts):
    """The rule of #482 for a row with no 166k score: "partial", no effect
    stated. With no 75k score (a deciding stop of the fp16 "better"), the
    verdict of the other stops looks complete, so it must be "partial". A
    stop before 50k is not in the rule. The CSV names the missing stop."""
    fp32, report, folder = fp32_check
    args = ["--out", str(report), str(folder)]
    score = next((folder / fp32.RUN / "results").glob(f"score_*_bb{stop}k_*.txt"))
    score.unlink()
    with pytest.raises(SystemExit, match=f"no fp32 score at {stop}k$"):
        fp32.main(args)
    fp32.main(["--allow-missing", *args])
    rows = list(csv.DictReader(open(report / "results" / "step4_fp32.csv")))
    assert [int(r["stop_k"]) for r in rows] == [k for k in FP32_STOPS if k != stop] * 2
    assert {(r["metric"], r["verdict_fp32"], r["margin_fp32"]) for r in rows} == verdicts
    assert {r["fp32_missing_stops"] for r in rows} == {f"{stop}k"}
    assert {(r["verdict_fp16"], r["margin_fp16"]) for r in rows} == {
        ("no clear difference", "-0.0080"), ("better", "+0.0011")}


def test_the_head_seed_noise_is_that_of_the_seeds_of_the_selected_head(
        fp32_check):
    """The yardstick of fp32 minus fp16 comes from search_scores.csv: the
    standard deviation of the head seeds of the selected head only. Here the
    GM-CRPS noise 0.003 is above the shift 0.002, so above_noise is "no". The
    4-block head has a spread of 0.02 and does not count."""
    fp32, report, folder = fp32_check
    (report / "results" / "search_scores.csv").write_text(
        "variation,seed,gm_mase,gm_crps\n"
        + "".join(f"{fp32.SELECTED},{s},{m},{c}\n" for s, m, c in (
            (11, 0.926, 0.649), (12, 0.928, 0.652), (13, 0.930, 0.655)))
        + "".join(f"b4_w1280_layer,{s},{m},{c}\n" for s, m, c in (
            (11, 0.90, 0.60), (12, 0.92, 0.62), (13, 0.94, 0.64))))
    fp32.main(["--out", str(report), str(folder)])
    rows = list(csv.DictReader(open(report / "results" / "step4_fp32.csv")))
    for r in rows:
        assert r["head_seed_noise"] == {"gm_mase": "0.002000",
                                        "gm_crps": "0.003000"}[r["metric"]]
        assert r["above_noise"] == "no"
        assert r["head_seed_noise_source"] == (
            f"results/search_scores.csv: the standard deviation of the 3 head "
            f"seeds of {fp32.SELECTED} (11 12 13)")


def test_the_head_seed_noise_of_the_search_is_the_one_of_the_annex():
    """On the real search_scores.csv: 0.0013 GM-MASE and 0.0006 GM-CRPS, the
    "±" of the selected head in the Annex of the report. The 4-block head of
    round 3 gives 0.0017 and 0.0012, the margins of the selection rule."""
    fp32 = load_script("step4_fp32")
    path = REPORT / "results" / "search_scores.csv"
    noise, source = fp32.head_seed_noise(path)
    assert {m: f"{v:.4f}" for m, v in noise.items()} == {
        "gm_mase": "0.0013", "gm_crps": "0.0006"}
    assert source.endswith(f"3 head seeds of {fp32.SELECTED} "
                           f"(20260722 20260723 20260724)")
    noise4, _ = fp32.head_seed_noise(path, "b4_w1280_layer")
    assert {m: f"{v:.4f}" for m, v in noise4.items()} == {
        "gm_mase": "0.0017", "gm_crps": "0.0012"}


def test_the_fp32_check_stops_when_the_fp16_verdict_is_not_the_one_of_step4(
        fp32_check):
    fp32, report, folder = fp32_check
    path = report / "results" / "step4_verdicts.csv"
    path.write_text(path.read_text().replace("better,+0.0011", "better,+0.0010"))
    with pytest.raises(SystemExit, match="gm_crps: fp16 margin [+]0.0011"):
        fp32.main(["--out", str(report), str(folder)])
