"""Tests for tests/losses_csv.py: the compare of two losses CSVs.

A u_* column agrees within a tolerance (#477 changed its last digits). Each
other cell is the same text.
"""

import pytest

from tests.losses_csv import all_rows, assert_same_losses, rows_to_compare

HEADER = ["step", "loss", "u_batch", "r2_random"]
OLD = [HEADER, ["1", "0.5", "0.24847173690795898", "0.1"]]


def rows(loss="0.5", u_batch="0.24847173690795898", r2="0.1", header=HEADER):
    return [header, ["1", loss, u_batch, r2]]


def test_the_same_rows_are_equal():
    assert_same_losses(rows(), OLD)


def test_a_u_column_agrees_within_the_tolerance():
    assert_same_losses(rows(u_batch="0.24847185611724854"), OLD)


@pytest.mark.parametrize("new", [
    rows(u_batch="0.2485"),                      # beyond the tolerance
    rows(loss="0.5000001"),                      # another column, by the text
    rows(r2="0.1000001"),                        # the column is no u_* column
    rows(header=["step", "loss", "u_batch", "x"]),   # another header
    rows(u_batch=""),                                # a blank cell
])
def test_a_real_difference_fails(new):
    with pytest.raises(AssertionError):
        assert_same_losses(new, OLD)


def test_a_missing_row_fails():
    with pytest.raises(AssertionError):
        assert_same_losses([HEADER], OLD)


def test_rows_to_compare_drops_the_q_random_column(tmp_path):
    path = tmp_path / "r_losses.csv"
    path.write_text("\n".join(",".join(r) for r in OLD) + "\n")
    assert all_rows(path) == OLD
    assert rows_to_compare(path)[0] == HEADER[:3]
