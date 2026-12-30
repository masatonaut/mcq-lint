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


def test_jmmlu_ids_count_rows_from_one(tmp_path):
    import zipfile

    from mcqlint.datasets import read_jmmlu

    path = tmp_path / "JMMLU.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("JMMLU/test/anatomy.csv", "question,A,B,C,D,answer\nq1,a,b,c,d,B\nq2,a,a,c,d,A\n")
        archive.writestr("__MACOSX/JMMLU/test/._anatomy.csv", "junk")
    assert [(item.id, item.answer) for item in read_jmmlu(path)] == [("anatomy/1", 1), ("anatomy/2", 0)]
