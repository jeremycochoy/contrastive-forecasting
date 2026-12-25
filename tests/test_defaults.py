"""The defaults of all trainings (issue #513): no DropKey, no time-scale embedding, and the resblock head. The paper
commands of README.md (--mix paper) keep the settings of the paper runs: DropKey 0.7 and the learned time-scale
embedding. The Timestral backbone has the latent sphere (tests/test_sphere.py)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train  # noqa: E402
import train_head  # noqa: E402


def test_defaults_of_all_trainings():
    args = train.parse_args([])
    assert (args.arch, args.dropkey, args.time_scale_embedding) == ("ours", 0.0, "zero")
    assert train_head.parse_args(["--backbone", "X.pth"]).head == "resblock"


@pytest.mark.parametrize("loss", ["align", "contrastive", "values"])
def test_paper_mix_keeps_the_paper_model(loss):
    args = train.parse_args(["--mix", "paper", "--loss", loss])
    assert (args.dropkey, args.time_scale_embedding) == (0.7, "learned")


def test_a_flag_wins_over_the_paper_mix():
    # Ablation rows 5 and 9 of README.md.
    assert train.parse_args(["--mix", "paper", "--time-scale-embedding", "zero"]).time_scale_embedding == "zero"
    assert train.parse_args(["--mix", "paper", "--dropkey", "0"]).dropkey == 0.0


@pytest.mark.parametrize("flags", [["--query-tokens"], ["--qk-norm", "true"], ["--attn-out-norm", "true"],
                                   ["--block-norm", "layer"], ["--ffn", "gelu"], ["--mup", "true"],
                                   ["--completep", "true"], ["--norm", "timestral"], ["--patch-embedding", "timestral"],
                                   ["--forecast-block", "8"]])
def test_the_timestral_flags_need_the_timestral_backbone(flags):
    with pytest.raises(SystemExit):
        train.parse_args(flags)


def test_the_forecast_block_of_the_query_tokens():
    # 8 of the 64 patches of a window: the share of Timestral (32 of 256 patches).
    assert train.parse_args(["--arch", "timestral", "--query-tokens"]).forecast_block == 8
    assert train.parse_args(["--arch", "timestral", "--query-tokens", "--forecast-block", "4"]).forecast_block == 4
    assert train.parse_args([]).horizons == 4


@pytest.mark.parametrize("flags", [["--forecast-block", "8"], ["--query-tokens", "--horizons", "8"],
                                   ["--query-tokens", "--horizon-weights", "halving"],
                                   ["--query-tokens", "--forecast-block", "0"],
                                   ["--query-tokens", "--forecast-block", "64"]])
def test_the_limits_of_the_query_tokens(flags):
    # --forecast-block needs --query-tokens. The query tokens have one pooled term: no horizon. A pass of the score
    # reads 64 - K latents: K is 1 to 63.
    with pytest.raises(SystemExit):
        train.parse_args(["--arch", "timestral"] + flags)


def test_the_defaults_of_the_timestral_backbone():
    args = train.parse_args(["--arch", "timestral"])
    assert (args.heads, args.norm, args.patch_embedding, args.latent_sphere, args.dropout, args.dropkey) == (
        5, "timestral", "timestral", "true", 0.0, 0.0)
    assert (args.qk_norm, args.attn_out_norm, args.block_norm, args.ffn, args.conv_kernel) == (
        False, False, "rms", "swiglu", 3)
    assert (args.mup, args.completep, args.mup_rule) == (False, False, None)
    assert (args.query_tokens, args.time_scale_embedding, args.width) == (False, "zero", 320)


# The FLAGS of run C of cf#513 (window 32,768, width 256), with no --data-root.
RUN_C = ["--query-tokens", "--rep-weight", "0", "--ema-schedule", "ramp", "--window", "32768", "--batch-size", "64",
         "--covariates", "--arma-ratio", "0.03125", "--composite-ratio", "0.0625", "--crossfade-ratio", "0.078125",
         "--mixup-p", "0.3", "--seed", "1", "--steps", "80000", "--lr", "1e-3", "--warmup", "10000", "--schedule",
         "linear", "--width", "256", "--heads", "8", "--patch", "16", "--forecast-block", "64", "--late-queries", "off"]


@pytest.mark.parametrize("flags, sphere", [([], "true"), (RUN_C, "true"), (["--latent-sphere", "false"], "false"),
                                           (RUN_C + ["--latent-sphere", "false"], "false")])
def test_the_timestral_backbone_has_the_latent_sphere_unless_the_command_turns_it_off(flags, sphere):
    # The runs before the sphere was the default had no sphere: --latent-sphere false gives their model.
    assert train.parse_args(["--arch", "timestral"] + flags).latent_sphere == sphere


@pytest.mark.parametrize("flags", [["--loss", "values"], ["--norm", "instance"], ["--mup", "true"],
                                   ["--completep", "true"], ["--width", "100"]])
def test_the_limits_of_the_timestral_backbone(flags):
    # --mup true and --completep true need a count of heads that divides 64 (5 heads at width 320), and the width
    # needs --heads when it is not a multiple of 64.
    with pytest.raises(SystemExit):
        train.parse_args(["--arch", "timestral"] + flags)
