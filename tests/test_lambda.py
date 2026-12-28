"""--lambda (#528, train.py): the loss is lambda x (the SIGReg terms at their weights) + (1 - lambda) x L_align. The
tests run the torch code of a tiny model on the CPU."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train  # noqa: E402

TINY = ["--arch", "timestral", "--query-tokens", "--rep-weight", "0", "--teacher", "none", "--width", "32", "--heads",
        "2", "--encoder-layers", "1", "--forecaster-layers", "1", "--window", "256", "--device", "cpu"]
RSPHERE = ["--sigreg-h", "0", "--sigreg-t", "1", "--sigreg-batch", "1", "--sigreg-residual", "1"]
CLEAN = RSPHERE + ["--residual-before-sphere", "true", "--residual-variance", "0.73", "--sigreg-f-t", "1",
                   "--sigreg-f-batch", "1"]


def loss(flags):
    """(the loss, its terms) of one train.latent_objective of a tiny model, with the draws of fixed seeds."""
    args = train.parse_args(TINY + ["--batch-size", "3"] + flags)
    torch.manual_seed(0)
    model, _ = train.build(args, torch.device("cpu"))
    x = 10.0 + torch.cumsum(torch.randn(3, 256, 1, generator=torch.Generator().manual_seed(1)), dim=1)
    ids = torch.zeros(3, dtype=torch.long)
    torch.manual_seed(2)
    total, terms, _ = train.latent_objective(model.train(), x, ids, ids, None, None, args)
    return total, terms


@pytest.mark.parametrize("flags", [RSPHERE, CLEAN])
def test_lambda_one_half_gives_half_the_loss_of_the_weight_1_of_l_align(flags):
    """--align-weight 0.25 gives L_align the weight 1. lambda 1/2 halves each weight, and a factor 1/2 changes no
    rounding: the loss is half, bit for bit. The terms do not change."""
    total, terms = loss(flags + ["--lambda", "0.5"])
    base_total, base_terms = loss(flags + ["--align-weight", "0.25"])
    assert torch.equal(total, 0.5 * base_total)
    assert terms.keys() == base_terms.keys()
    for name in terms:
        assert torch.equal(terms[name], base_terms[name])


def test_lambda_1_41_gives_the_default_loss_divided_by_41():
    """The default weights, 40 x L_align and 1 x each SIGReg term, are lambda 1/41 times 41."""
    total, _ = loss(RSPHERE + ["--lambda", str(1 / 41)])
    base_total, _ = loss(RSPHERE)
    torch.testing.assert_close(41 * total, base_total, rtol=1e-6, atol=0.0)


def test_lambda_keeps_the_sigreg_weights_and_gives_l_align_the_weight_1():
    args = train.parse_args(TINY + CLEAN + ["--lambda", "0.1", "--sigreg-e", "2"])
    assert args.align_weight == 1.0
    assert [getattr(args, name) for name in train.SIGREG_WEIGHTS] == [2.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]


@pytest.mark.parametrize("flags", [RSPHERE, CLEAN])
def test_the_loss_is_lambda_times_the_sigreg_terms_and_1_minus_lambda_times_l_align(flags):
    """Each SIGReg term of these flags has the weight 1."""
    total, terms = loss(flags + ["--lambda", "0.01"])
    sigreg = sum(terms[name] for name in train.SIGREG_WEIGHTS if name in terms)
    torch.testing.assert_close(total, 0.01 * sigreg + 0.99 * terms["l_align"], rtol=1e-6, atol=0.0)


def test_with_no_lambda_the_weights_stay():
    args = train.parse_args(TINY + CLEAN)
    assert args.sigreg_lambda is None
    assert args.align_weight == 10.0
    assert [getattr(args, name) for name in train.SIGREG_WEIGHTS] == [1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]


@pytest.mark.parametrize("flags", [
    ["--arch", "timestral", "--query-tokens", "--rep-weight", "0", "--lambda", "0"],
    ["--arch", "timestral", "--query-tokens", "--rep-weight", "0", "--lambda", "1"],
    ["--arch", "timestral", "--query-tokens", "--rep-weight", "0", "--lambda", "0.1", "--align-weight", "1"],
    ["--arch", "timestral", "--query-tokens", "--lambda", "0.1"],
    ["--arch", "timestral", "--rep-weight", "0", "--lambda", "0.1"],
    ["--arch", "timestral", "--query-tokens", "--loss", "contrastive", "--lambda", "0.1"],
    ["--loss", "values", "--lambda", "0.1"]])
def test_lambda_refuses_its_limits_align_weight_l_rep_no_query_tokens_and_the_other_losses(flags, capsys):
    with pytest.raises(SystemExit):
        train.parse_args(["--device", "cpu"] + flags)
    assert "--lambda" in capsys.readouterr().err
