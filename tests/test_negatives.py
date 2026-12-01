"""--negatives: the losses without a negative family equal the full losses with the logits of that
family at minus infinity. No run of the paper drops a family, so no stored numbers cover a subset."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import loss as L  # noqa: E402

LSE = {"channels": "xx_lse", "times": "hh_lse", "series": "xs_lse", "forecasts": "zy_lse", "rows": "cross_batch_lse"}


def latents(B=4, T=6, C=2, H=8):
    g = torch.Generator().manual_seed(0)
    f, h, teacher, f1 = (torch.randn(B, T, C, H, generator=g) for _ in range(4))
    pad = torch.zeros(B, T, C, dtype=torch.bool)
    pad[0, :2] = True                                   # the left padding of a short series
    return f, h, teacher, [f1], pad


def losses(negatives=L.NEGATIVES):
    f, h, teacher, rollout, pad = latents()
    return torch.stack(L.contrastive_losses(f, h, teacher, rollout, pad, 0.3, negatives)
                       + [L.rep_loss(h, teacher, pad, 1.0, negatives)])


@pytest.mark.parametrize("family", L.NEGATIVES)
def test_drop_family(family, monkeypatch):
    full = losses()
    dropped = losses(tuple(n for n in L.NEGATIVES if n != family))
    assert not torch.allclose(dropped, full)
    lse = getattr(L, LSE[family])
    monkeypatch.setattr(L, LSE[family], lambda *a: torch.full_like(lse(*a), float("-inf")))
    torch.testing.assert_close(dropped, losses(), rtol=1e-6, atol=0)
