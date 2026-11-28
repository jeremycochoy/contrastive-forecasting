"""#482: the noise figure (reports/2026-11-27_paper_ablations/scripts/plot_noise.py).

The tests write score files in the layout of the follower in temp folders: the
reference and its cooldowns in one folder, the second training in another.
"""
import importlib.util
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "reports" / "2026-11-27_paper_ablations" / "scripts"
spec = importlib.util.spec_from_file_location("plot_noise_482", SCRIPTS / "plot_noise.py")
noise = importlib.util.module_from_spec(spec)
spec.loader.exec_module(noise)


def write(ff, run, values):
    for k, value in values.items():
        path = ff / "results" / f"score_{run}_bb{k}k_h30k_control.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{value:.4f}\n")


def test_the_three_kinds_of_gap():
    ref = {10: 0.98, 50: 0.93, 75: 0.94, 100: 0.935}
    ref2 = {10: 0.97, 50: 0.935}
    cool1, cool2 = {140: 0.926, 150: 0.937}, {140: 0.927, 150: 0.931}
    (full, full_stops), (seed, seed_stops), (step, _) = noise.gaps(ref, ref2, cool1, cool2)
    assert full == pytest.approx([0.01, 0.005]) and full_stops == [10, 50]
    assert seed == pytest.approx([0.001, 0.006]) and seed_stops == [140, 150]
    # From 50k on: 50 -> 75 and 75 -> 100 of the reference only (no cooldown)
    assert step == pytest.approx([0.01, 0.005])


def test_main_draws_the_figure_with_a_partial_second_training(tmp_path):
    ref_ff, abl_ff, out = tmp_path / "ref", tmp_path / "abl", tmp_path / "out"
    write(ref_ff, noise.REF, {10: 0.986, 25: 0.951, 50: 0.9325, 100: 0.9345, 125: 0.9412})
    write(ref_ff, noise.REF + "_cd125to1em6", {140: 0.926, 150: 0.9368})
    write(ref_ff, noise.REF + "_cd125to1em6_seed2", {140: 0.9274, 150: 0.9315})
    write(abl_ff, noise.REF2, {10: 0.9748})
    noise.main(["--ref-ff", str(ref_ff), "--ablation-ff", str(abl_ff), "--out", str(out)])
    assert (out / "plots" / "noise_of_one_training.png").stat().st_size > 10_000


def test_the_crps_figure_reads_the_crps_table(tmp_path):
    import csv
    table, out = tmp_path / "gm_crps.csv", tmp_path / "out"
    with open(table, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["series", "run", "stop_k", "gm_crps", "gm_mase", "configs"])
        for series in ("Reference, seed 1", "Reference, seed 2", "Reference cooldown cd125to1em6",
                       "Reference cooldown cd125to1em6_seed2"):
            for k in (10, 50, 140, 150):
                writer.writerow([series, "r", k, 0.66 + k / 1e5, 0.93, 97])
    noise.main(["--metric", "crps", "--crps-table", str(table), "--out", str(out)])
    assert (out / "plots" / "noise_of_one_training_crps.png").stat().st_size > 10_000
