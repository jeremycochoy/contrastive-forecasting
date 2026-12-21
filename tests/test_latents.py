"""The latents of latents.py: the state of the last context token of each window after each encoder layer, then h. The
last state is the h of the B4 pass of score.py."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import latents  # noqa: E402
import model as M  # noqa: E402
import score  # noqa: E402

NAN = float("nan")


def timestral_backbone(layers=3):
    """A small Timestral backbone with the rules of Timestral for the missing values, as the runs of #513."""
    torch.manual_seed(0)
    return M.TimestralBackbone(width=32, heads=2, encoder_layers=layers, forecaster_layers=1, query_tokens=True,
                               block_size=4, window=8, dtype="fp32", missing="timestral").eval()


def windows(n=3, T=128, seed=0):
    """[n, T, 1]: random walks. Row 1 has NaN on the left, as score.context gives for a short series, and row 2 has
    one NaN inside."""
    g = torch.Generator().manual_seed(seed)
    x = 10.0 + torch.cumsum(torch.randn(n, T, 1, generator=g), dim=1)
    x[1, :50] = NAN
    x[2, 70] = NAN
    return x


def test_the_states_have_one_row_for_each_encoder_layer_then_h():
    backbone = timestral_backbone()
    out = latents.layer_states(backbone, windows(), "H")
    assert out.shape == (3, 4, 32) and out.dtype == torch.float32
    assert bool(torch.isfinite(out).all())
    # h is the RMSNorm of the state after the last layer, token by token.
    torch.testing.assert_close(backbone.transformer.encoder_norm(out[:, 2]), out[:, 3])
    assert not torch.allclose(out[:, 0], out[:, 1])


def test_the_last_state_is_the_h_of_the_b4_pass_of_score(monkeypatch):
    """Forecaster.b4 calls score.encode: a spy keeps its output and stops the pass."""
    backbone, x = timestral_backbone(), windows()
    real, seen = score.encode, []

    class Stop(Exception):
        pass

    def spy(*args, **kwargs):
        seen.append(real(*args, **kwargs))
        raise Stop

    monkeypatch.setattr(score, "encode", spy)
    with pytest.raises(Stop):
        score.Forecaster(backbone, None, 16, "H", "cpu").b4(x)
    monkeypatch.setattr(score, "encode", real)
    out = latents.layer_states(backbone, x, "H")
    torch.testing.assert_close(out[:, -1], seen[0][:, -1].float())


def test_the_states_of_a_window_do_not_depend_on_the_other_windows():
    backbone, x = timestral_backbone(), windows()
    torch.testing.assert_close(latents.layer_states(backbone, x[1:2], "H")[0],
                               latents.layer_states(backbone, x, "H")[1])


def test_the_states_of_our_backbone_end_with_h():
    """Our backbone has no norm after its encoder: h is the state after its last layer."""
    torch.manual_seed(0)
    backbone = M.Backbone(width=32, heads=2, encoder_layers=2, forecaster_layers=1, dtype="fp32").eval()
    x = 10.0 + torch.cumsum(torch.randn(2, 128, 1, generator=torch.Generator().manual_seed(1)), dim=1)
    out = latents.layer_states(backbone, x, "H")
    assert out.shape == (2, 3, 32)
    torch.testing.assert_close(out[:, 1], out[:, 2])
