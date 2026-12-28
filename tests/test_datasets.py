import csv

import pytest

from mcqlint.datasets import Item, read_mmmlu

ENGLISH = [
    Item("anatomy/test/0", "q0", ("a", "b", "c", "d"), 0),
    Item("virology/test/0", "q1", ("a", "b", "c", "d"), 1),
]


def write(path, subjects):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["", "Question", "A", "B", "C", "D", "Answer", "Subject"])
        for number, subject in enumerate(subjects):
            writer.writerow([number, "q", "a", "b", "c", "d", "A", subject])


def test_mmmlu_rows_pair_by_position_when_subjects_agree(tmp_path):
    path = tmp_path / "mmlu_XX.csv"
    write(path, ["anatomy", "virology_test.csv_XX.csv"])
    assert [item.id for item in read_mmmlu(path, ENGLISH)] == ["anatomy/test/0", "virology/test/0"]


def test_mmmlu_file_out_of_order_is_rejected(tmp_path):
    path = tmp_path / "mmlu_XX.csv"
    write(path, ["virology", "anatomy"])
    with pytest.raises(ValueError, match="row 0"):
        read_mmmlu(path, ENGLISH)
