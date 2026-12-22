"""The latents of latents.py: the state of the last context token of each window after each encoder layer, then h. The
last state is the h of the B4 pass of score.py. Then the identity of a window, and the folder of the latents of a
run."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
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


# ----------------------------------------------------------------------------- the identity of a window

def test_the_window_id_is_the_same_for_identical_windows_only():
    x = np.array([np.nan, np.nan, 1.0, 2.5], dtype=np.float32)
    assert latents.window_id(x.copy()) == latents.window_id(x) and len(latents.window_id(x)) == 16
    other_nan = x.copy()
    other_nan[0] = np.array([0x7FC00001], dtype=np.uint32).view(np.float32)[0]   # a NaN with other bits
    other_nan[1] = np.inf
    assert latents.window_id(other_nan) == latents.window_id(x)   # each value that is not finite is the same NaN
    assert latents.window_id(np.array([np.nan, 1.0, np.nan, 2.5], dtype=np.float32)) != latents.window_id(x)
    changed = x.copy()
    changed[3] = np.nextafter(np.float32(2.5), np.float32(3.0))
    assert latents.window_id(changed) != latents.window_id(x)
    assert latents.window_id(x.astype(np.float64)) == latents.window_id(x)


# ----------------------------------------------------------------------------- the folder of the latents of a run

def test_the_file_sha256_is_the_sha256_of_the_bytes(tmp_path):
    path = tmp_path / "save.pth"
    path.write_bytes(b"abc" * 100_000)
    assert latents.file_sha256(path) == hashlib.sha256(b"abc" * 100_000).hexdigest()


def run_files():
    """(arrays, labels): the latents of 2 models for 3 windows."""
    arrays = {"one": np.zeros((3, 2, 4), np.float32), "two": np.ones((3, 3, 5), np.float32)}
    return arrays, pd.DataFrame({"series": ["s0", "s1", "NA"], "term": ["short", "long", "short"]})


def test_the_latents_go_to_a_new_folder_and_come_back(tmp_path):
    arrays, labels = run_files()
    folder = tmp_path / "latents"
    latents.save_latents(folder, arrays, labels, {"code": "abc"})
    assert sorted(p.name for p in tmp_path.iterdir()) == ["latents"]
    assert sorted(p.name for p in folder.iterdir()) == ["labels.csv", "meta.json", "one.npy", "two.npy"]
    back, loaded = latents.load_latents(folder, ["one", "two"])
    pd.testing.assert_frame_equal(back, labels)   # "NA" stays a text
    assert loaded["two"].dtype == np.float64 and loaded["two"].shape == (3, 3, 5)
    assert json.loads((folder / "meta.json").read_text()) == {"code": "abc"}
    with pytest.raises(FileExistsError):   # a folder holds one run only
        latents.save_latents(folder, arrays, labels, {})


class Stop(Exception):
    pass


def test_an_interrupted_save_leaves_no_folder(tmp_path, monkeypatch):
    """The save stops after the first array: no folder, and no temporary folder."""
    arrays, labels = run_files()
    real, calls = np.save, []

    def save_once(*args, **kwargs):
        if calls:
            raise Stop
        calls.append(real(*args, **kwargs))

    monkeypatch.setattr(np, "save", save_once)
    with pytest.raises(Stop):
        latents.save_latents(tmp_path / "latents", arrays, labels, {})
    assert len(calls) == 1 and list(tmp_path.iterdir()) == []


def test_the_load_stops_on_an_array_without_the_rows_of_the_labels_or_with_values_that_are_not_finite(tmp_path):
    arrays, labels = run_files()
    latents.save_latents(tmp_path / "rows", {**arrays, "two": arrays["two"][:2]}, labels, {})
    with pytest.raises(ValueError, match="rows"):
        latents.load_latents(tmp_path / "rows", ["one", "two"])
    bad = arrays["one"].copy()
    bad[1, 0, 2] = np.nan
    latents.save_latents(tmp_path / "nan", {**arrays, "one": bad}, labels, {})
    with pytest.raises(ValueError, match="finite"):
        latents.load_latents(tmp_path / "nan", ["one", "two"])
