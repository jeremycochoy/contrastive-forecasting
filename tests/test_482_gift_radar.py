"""#482: the radar of the paper (paper/scripts/plot_gift_eval_radar.py). The tests write small tables in temp folders."""
import csv
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "paper" / "scripts" / "plot_gift_eval_radar.py"
spec = importlib.util.spec_from_file_location("plot_gift_eval_radar_482", SCRIPT)
radar = importlib.util.module_from_spec(spec)
spec.loader.exec_module(radar)

CONFIGS = ["a/H", "a/D", "b/W", "c/M"]


def write_table(folder, name, value):
    with open(folder / f"{name}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset"] + [column for column, *_ in radar.METRICS.values()])
        writer.writerows([config] + [value] * len(radar.METRICS) for config in CONFIGS)


@pytest.fixture
def tables(tmp_path, monkeypatch):
    """The tables of the 6p6 model set and of the seasonal naive, and the figures in a temp folder."""
    monkeypatch.setattr(radar, "DATA", tmp_path)
    metrics = {m: (c, g, tmp_path / f"{m}.png", t, l, s) for m, (c, g, _, t, l, s) in radar.METRICS.items()}
    monkeypatch.setattr(radar, "METRICS", metrics)
    write_table(tmp_path, "seasonal_naive", 2.0)
    for name, *_ in radar.MODEL_SETS["6p6"]:
        write_table(tmp_path, name, 1.0)
    return tmp_path


def test_the_radar_is_the_geometric_mean_of_the_ratios_per_dataset(tables):
    naive = radar.read_metric("seasonal_naive", radar.METRICS["mase"][0])
    logs = radar.relative_logs("ours_w320e6f6_seed1_166k", naive, radar.METRICS["mase"][0])
    assert radar.per_dataset(logs) == {"a": pytest.approx(0.5), "b": pytest.approx(0.5), "c": pytest.approx(0.5)}


@pytest.mark.parametrize("metric", ["mase", "crps"])
def test_main_draws_the_three_models(tables, metric):
    radar.main(["--metric", metric])
    assert (tables / f"{metric}.png").stat().st_size > 10_000


def test_a_missing_table_stops_the_script(tables):
    (tables / "value_space_w384_166k.csv").unlink()
    with pytest.raises(FileNotFoundError):
        radar.main(["--metric", "mase"])
