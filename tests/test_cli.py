import json

import pyarrow as pa
import pyarrow.parquet as pq

from mcqlint.cli import main
from mcqlint.datasets import read_mmlu_prox


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def test_check_command_reports_and_writes_findings(tmp_path, capsys):
    english = tmp_path / "en.jsonl"
    translated = tmp_path / "ja.jsonl"
    write_jsonl(english, [
        {"id": "q1", "question": "Which switch turns it off?", "options": ["On", "Off"], "answer": 1},
        {"id": "q2", "question": "Pick the larger number.", "options": ["1", "2"], "answer": 1},
    ])
    write_jsonl(translated, [
        {"id": "q1", "question": "どのスイッチで止まる？", "options": ["オンスイッチ", "オンスイッチ"], "answer": 1},
    ])

    main(["--out", str(tmp_path / "results"), "check", str(translated), "--reference", str(english)])

    printed = capsys.readouterr().out
    assert "keyed option duplicated: 1 item-language cases" in printed
    assert "missing: 1" in printed
    missing, finding = [json.loads(line) for line in
                 (tmp_path / "results" / "ja" / "findings.jsonl").read_text(encoding="utf-8").splitlines()]
    assert (missing["check"], missing["id"]) == ("missing", "q2")
    assert finding["id"] == "q1"
    assert finding["options"] == ["A", "B"]
    assert finding["translation"] == ["オンスイッチ", "オンスイッチ"]


def test_mmlu_prox_drops_only_the_unused_trailing_columns(tmp_path):
    row = {"question_id": "1", "question": "?", "answer_index": "2"}
    options = ["a", "None", "c"] + [None] * 7
    row |= {f"option_{i}": value for i, value in enumerate(options)}
    path = tmp_path / "test.parquet"
    pq.write_table(pa.Table.from_pylist([row]), path)

    [item] = read_mmlu_prox(path)

    assert item.options == ("a", "None", "c")
    assert item.answer == 2
