"""The check command as a step before a dataset is published."""

import hashlib
import json
from pathlib import Path

import pytest

from mcqlint import __version__
from mcqlint.checks import Item, check_item, match
from mcqlint.cli import main

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
# The checks the README suggests before a release.
GATE = ("keyed_option_duplicated,answer_missing,empty_field,option_count_differs,"
        "repeated_id,missing,not_in_english")
ENGLISH = [{"id": "q1", "question": "Which switch?", "options": ["On", "Off", "Red", "Blue"], "answer": 1}]


def lines(path, rows):
    path.write_text("".join((row if isinstance(row, str) else json.dumps(row, ensure_ascii=False)) + "\n"
                            for row in rows), encoding="utf-8")
    return str(path)


def item(options, answer=1, name="q1"):
    return {"id": name, "question": "どのスイッチ？", "options": options, "answer": answer}


@pytest.fixture
def check(tmp_path):
    def run(rows, *flags, reference=None):
        arguments = ["--out", str(tmp_path / "out"), "check", lines(tmp_path / "ja.jsonl", rows), *flags]
        if reference is not None:
            arguments += ["--reference", lines(tmp_path / "en.jsonl", reference)]
        return main(arguments)
    run.out = tmp_path / "out" / "ja"
    return run


def findings(check):
    return [{"english": None} | json.loads(line)
            for line in (check.out / "findings.jsonl").read_text(encoding="utf-8").splitlines()]


def test_a_finding_fails_the_run_only_when_asked(check):
    broken = [item(["オン", "オン", "赤", "青"])]
    assert check(broken, reference=ENGLISH) == 0
    assert check(broken, "--fail-on", "answer_missing", reference=ENGLISH) == 0
    assert check(broken, "--fail-on", "answer_missing,keyed_option_duplicated", reference=ENGLISH) == 1
    assert check([item(["オン", "オフ", "赤", "青"])], "--fail-on", "keyed_option_duplicated", reference=ENGLISH) == 0


def test_the_log_names_the_item_and_does_not_print_its_text(check, capsys):
    check([item(["オン", "オン", "赤", "青"])], "--fail-on", "keyed_option_duplicated", reference=ENGLISH)
    printed = capsys.readouterr().out
    assert "keyed_option_duplicated: q1 (A, B)" in printed
    assert "オン" not in printed


def test_the_key_of_the_translation_decides_what_counts_as_keyed():
    english = Item("1", "?", ("On", "Off", "Red", "Blue"), 1)
    reordered = Item("1", "?", ("赤", "オン", "オン", "オフ"), 3)
    assert check_item(english, reordered) == [
        ("other_options_duplicated", [1, 2], "exact"), ("answer_differs", [], "")]


def test_both_keys_are_kept_in_a_finding(check):
    check([item(["赤", "オン", "オン", "オフ"], answer=3)], reference=ENGLISH)
    assert {(f["check"], f["key"], f["english_key"]) for f in findings(check)} == {
        ("other_options_duplicated", "D", "B"), ("answer_differs", "D", "B")}


def test_an_answer_outside_the_options_is_missing_not_different(check):
    assert check([item(["オン", "オフ", "赤", "青"], answer=9)], "--fail-on", "answer_missing", reference=ENGLISH) == 1
    assert [f["check"] for f in findings(check)] == ["answer_missing"]


def test_match_separates_identical_text_from_folded_text():
    assert match("x2", "x2") == "exact"
    assert match("x2", " x2 ") == "spacing"
    assert match("\u00e9", "e\u0301") == "spacing"  # the same letter, stored in two ways
    assert match("x\u00b2", "x2") == "folded"


def test_folded_text_is_reported_but_never_fails(check):
    assert check([item(["x²", "x2", "c", "d"])], "--fail-on", "keyed_option_duplicated") == 0
    assert [(f["check"], f["match"]) for f in findings(check)] == [("keyed_option_duplicated", "folded")]


@pytest.mark.parametrize("reference", [None, [ENGLISH[0] | {"options": ["On", "Off", "Red"], "answer": 0}]])
@pytest.mark.parametrize("options, keyed, others", [
    (["x²", "x2", "x2"], 0, 1),  # the key only folds onto two wrong options that are the same
    (["x2", "x2", "c"], 1, 0),
    (["x2", " x2", "c"], 1, 0),
    (["c", "x2", "x2"], 0, 1),
])
def test_the_exit_code_follows_the_pairs_the_check_is_about(check, reference, options, keyed, others):
    rows = [item(options, answer=0)]
    assert check(rows, "--fail-on", "keyed_option_duplicated", reference=reference) == keyed
    assert check(rows, "--fail-on", "other_options_duplicated", reference=reference) == others


def test_an_item_that_only_the_translation_has_is_still_checked(check, capsys):
    rows = [item(["オン", "オフ", "赤", "青"]), item(["", ""], answer=99, name="extra")]
    assert check(rows, "--fail-on", "answer_missing,empty_field", reference=ENGLISH) == 1
    assert [(f["check"], f["id"], f["english"]) for f in findings(check)] == [
        ("not_in_english", "extra", None), ("answer_missing", "extra", []), ("empty_field", "extra", [])]
    assert "1 not in English: only the checks that need no source were run" in capsys.readouterr().out


def test_another_number_of_options_does_not_hide_an_empty_or_repeated_one(check):
    empty = [item(["オン", "オフ", "赤", "青", ""])]
    assert check(empty, "--fail-on", "empty_field", reference=ENGLISH) == 1
    repeated = [item(["オン", "オフ", "赤", "青", "オフ"])]
    assert check(repeated, "--fail-on", "keyed_option_duplicated", reference=ENGLISH) == 1


def test_null_text_is_an_empty_field_and_not_an_error(check):
    assert check([item(["オン", None, "赤", "青"])], "--fail-on", "empty_field", reference=ENGLISH) == 1
    assert check([item(["a", "b"]) | {"question": None}], "--fail-on", "empty_field") == 1


def test_a_whole_number_id_matches_the_same_id_as_text(check):
    assert check([item(["オン", "オフ", "赤", "青"], name=1)], "--fail-on", "missing,not_in_english",
                 reference=[ENGLISH[0] | {"id": "1"}]) == 0


def test_ids_that_do_not_line_up(check):
    good = ["オン", "オフ", "赤", "青"]
    rows = [item(good), item(good), item(good, name="extra")]
    reference = ENGLISH + [ENGLISH[0] | {"id": "q2"}]
    assert check(rows, "--fail-on", "repeated_id,missing,not_in_english", reference=reference) == 1
    assert [(f["check"], f["id"]) for f in findings(check)] == [
        ("repeated_id", "q1"), ("missing", "q2"), ("not_in_english", "extra")]


def test_repeated_id_without_a_source(check):
    rows = [item(["a", "b"]), item(["a", "b"])]
    assert check(rows, "--fail-on", "repeated_id") == 1


def test_files_with_no_id_in_common_are_an_error(check, capsys):
    assert check([item(["オン", "オフ", "赤", "青"], name="other")], reference=ENGLISH) == 2
    assert "nothing was compared" in capsys.readouterr().err


@pytest.mark.parametrize("row, message", [
    ("{broken", "line 1: not valid JSON"),
    ("[]", "line 1: expected an object"),
    ({"question": "?", "options": ["a", "b"], "answer": 0}, 'line 1: "id" is missing'),
    ({"id": "1", "question": "?", "options": ["a", "b"]}, 'line 1: "answer" is missing'),
    (item("abcd"), 'line 1: "options" must be a list of 2 to 26 texts'),
    (item(["a"]), 'line 1: "options" must be a list of 2 to 26 texts'),
    (item(["a", ["b"]]), 'line 1: "options" must be a list of 2 to 26 texts'),
    (item(["1", 2]), 'line 1: "options" must be a list of 2 to 26 texts'),
    (item(["a", True]), 'line 1: "options" must be a list of 2 to 26 texts'),
    (item(["a", "b"]) | {"question": {"ja": "?"}}, 'line 1: "question" must be text'),
    (item(["a", "b"]) | {"context": 3}, 'line 1: "context" must be text'),
    (item(["a", "b"], name=None), 'line 1: "id" must be text or a whole number'),
    (item(["a", "b"], name=True), 'line 1: "id" must be text or a whole number'),
    (item(["a", "b"], name=""), 'line 1: "id" must be text or a whole number'),
    ("1" * 5000, "line 1: not valid JSON"),
    (item(["a", "b"], answer="B"), 'line 1: "answer" must be a position, where the first option is 0'),
    (item(["a", "b"], answer=True), 'line 1: "answer" must be a position, where the first option is 0'),
    (item(["a", "b"], answer=1.9), 'line 1: "answer" must be a position, where the first option is 0'),
])
def test_a_malformed_line_is_an_error_with_its_place(check, capsys, row, message):
    assert check([row]) == 2
    assert f"ja.jsonl {message}" in capsys.readouterr().err


def test_an_empty_or_absent_file_is_an_error(check, tmp_path, capsys):
    assert check([]) == 2
    assert "no items" in capsys.readouterr().err
    assert main(["check", str(tmp_path / "absent.jsonl")]) == 2


def test_text_that_cannot_be_written_is_an_error_not_a_finding(check):
    assert check(['{"id": "1", "question": "?", "options": ["\\ud800", "\\ud800"], "answer": 0}']) == 2


def test_an_unusable_fail_on_is_an_error(check, capsys):
    good = [item(["a", "b"])]
    assert check(good, "--fail-on", "typo") == 2
    assert "unknown check: typo" in capsys.readouterr().err
    assert check(good, "--fail-on", "answer_differs") == 2
    assert "answer_differs needs --reference" in capsys.readouterr().err


def test_more_than_ten_options(check):
    assert check([item([str(n) for n in range(11)] + ["10"], answer=11)]) == 0
    assert findings(check)[0]["options"] == ["K", "L"]


def test_run_file_records_version_inputs_and_counts(check, tmp_path):
    check([item(["オン", "オン", "赤", "青"])], "--fail-on", "keyed_option_duplicated", reference=ENGLISH)
    run = json.loads((check.out / "run.json").read_text(encoding="utf-8"))
    assert run["schema"] == 1
    assert run["mcq_lint"] == __version__
    assert run["files"]["translated"] == {
        "name": "ja.jsonl", "sha256": hashlib.sha256((tmp_path / "ja.jsonl").read_bytes()).hexdigest()}
    assert run["items"] == 1
    assert run["counts"]["keyed_option_duplicated"] == 1
    assert (run["fail_on"], run["failures"]) == (["keyed_option_duplicated"], 1)


def test_examples(tmp_path, capsys):
    def example(name):
        return main(["--out", str(tmp_path), "check", str(EXAMPLES / name), "--reference",
                     str(EXAMPLES / "en.jsonl"), "--fail-on", GATE])
    assert example("ja.jsonl") == 0
    assert example("ja-broken.jsonl") == 1
    printed = capsys.readouterr().out
    for line in ("keyed_option_duplicated: switch (A, B)", "answer_missing: planet", "repeated_id: sum"):
        assert line in printed
