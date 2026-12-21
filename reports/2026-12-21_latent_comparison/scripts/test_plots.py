"""The labels of plots.py (issue #525).

    python3 -m pytest reports/2026-12-21_latent_comparison/scripts
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plots  # noqa: E402


def test_the_ridge_is_the_linear_reference():
    """Ridge minimizes only the squared error: on cosine and top-1 it can score lower than the rotation
    (tests/test_latent_metrics.py)."""
    label = plots.ROTATION_MARKS["ridge"][0]
    assert "linear reference" in label and "upper" not in label
