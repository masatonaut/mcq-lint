"""Read each benchmark into {item id: Item}. One language is the English reference."""

import csv
import io
import json
import string
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .checks import Item

LETTERS = string.ascii_uppercase
OPTIONS = ("A", "B", "C", "D")


class InputError(ValueError):
    """The input cannot be checked. The message says where and why."""


def key_position(letter: str) -> int:
    """Position of an answer letter, or -1 when the field is not a letter."""
    letter = str(letter).strip()
    return LETTERS.index(letter) if len(letter) == 1 and letter in LETTERS else -1


def text(value) -> str:
    return "" if value is None else str(value)


def parquet_rows(path: Path) -> list[dict]:
    try:
        import pyarrow.parquet as pq  # only the parquet benchmarks need it
    except ModuleNotFoundError:
        raise InputError('this benchmark needs pyarrow: pip install ".[benchmarks]"') from None

    return pq.read_table(path).to_pylist()


def read_global_mmlu(path: Path) -> list[Item]:
    return [
        Item(row["sample_id"], text(row["question"]),
             tuple(text(row[f"option_{c}"]) for c in "abcd"), key_position(row["answer"]))
        for row in parquet_rows(path)
    ]


def read_mmlu_prox(path: Path) -> list[Item]:
    """Ten option columns; unused ones at the end are null. The string "None" is a real option."""
    items = []
    for row in parquet_rows(path):
        options = [row[f"option_{i}"] for i in range(10)]
        while options and options[-1] is None:
            options.pop()
        items.append(Item(str(row["question_id"]), text(row["question"]),
                          tuple(text(o) for o in options), int(row["answer_index"])))
    return items


def read_belebele(path: Path) -> list[Item]:
    items = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            items.append(Item(
                f"{row['link']}#{row['question_number']}", text(row["question"]),
                tuple(text(row[f"mc_answer{n}"]) for n in range(1, 5)),
                int(row["correct_answer_num"]) - 1, text(row["flores_passage"]),
            ))
    return items


def read_mmlu_english(path: Path) -> list[Item]:
    """cais/mmlu test split; the id is the subject and the position inside it."""
    items, seen = [], {}
    for row in parquet_rows(path):
        subject = row["subject"]
        index = seen.get(subject, 0)
        seen[subject] = index + 1
        items.append(Item(f"{subject}/test/{index}", text(row["question"]),
                          tuple(text(c) for c in row["choices"]), int(row["answer"])))
    return items


def read_mmmlu(path: Path, english: list[Item]) -> list[Item]:
    """MMMLU rows carry no id; row i translates row i of the English test split.

    The Subject column must agree with the English subject. A reorder inside one
    subject cannot be seen this way; such rows tend to show up as answer_differs.
    """
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != len(english):
        raise ValueError(f"{path.name}: {len(rows)} rows, English has {len(english)}")
    items = []
    for number, (row, source) in enumerate(zip(rows, english)):
        # Some files keep the file name in Subject, such as "anatomy_test.csv_YO-NG.csv".
        subject, expected = row["Subject"].split("_test")[0], source.id.split("/")[0]
        if subject != expected:
            raise ValueError(f"{path.name} row {number}: subject {subject}, English has {expected}")
        items.append(Item(source.id, row["Question"], tuple(row[c] for c in OPTIONS),
                          key_position(row["Answer"])))
    return items


def read_jmmlu(path: Path) -> list[Item]:
    """JMMLU.zip: one CSV per subject. The id is subject/row, counting rows from 1."""
    items = []
    with zipfile.ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            if not (name.startswith("JMMLU/test/") and name.endswith(".csv")):
                continue
            subject = name.rsplit("/", 1)[1].removesuffix(".csv")
            with io.TextIOWrapper(archive.open(name), encoding="utf-8-sig", newline="") as handle:
                items += [
                    Item(f"{subject}/{number}", text(row["question"]),
                         tuple(text(row[c]) for c in OPTIONS), key_position(row["answer"]))
                    for number, row in enumerate(csv.DictReader(handle), 1)
                ]
    return items


def read_jsonl(path: Path) -> list[Item]:
    """One object per line: id, question, options (list), answer (position), context (optional)."""
    items = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                items.append(jsonl_item(json.loads(line)))
            except InputError as problem:
                raise InputError(f"{path.name} line {number}: {problem}") from None
            except ValueError:
                raise InputError(f"{path.name} line {number}: not valid JSON") from None
    if not items:
        raise InputError(f"{path.name}: no items")
    return items


def jsonl_item(row) -> Item:
    if not isinstance(row, dict):
        raise InputError("expected an object")
    for field in ("id", "question", "options", "answer"):
        if field not in row:
            raise InputError(f'"{field}" is missing')
    options, answer = row["options"], row["answer"]
    if (not isinstance(options, list) or not 2 <= len(options) <= len(LETTERS)
            or not all(option is None or isinstance(option, str) for option in options)):
        raise InputError(f'"options" must be a list of 2 to {len(LETTERS)} texts')
    if type(answer) is not int:
        raise InputError('"answer" must be a position, where the first option is 0')
    if type(row["id"]) not in (str, int) or row["id"] == "":
        raise InputError('"id" must be text or a whole number')
    for field in ("question", "context"):
        if not isinstance(row.get(field), (str, type(None))):
            raise InputError(f'"{field}" must be text')
    # null counts as empty text, so a gap is listed with the other findings.
    return Item(str(row["id"]), text(row["question"]), tuple(text(o) for o in options), answer,
                text(row.get("context")))


@dataclass(frozen=True)
class Benchmark:
    reference: str  # name of the English language file
    pattern: str
    language: Callable[[Path], str]
    read: Callable[..., list[Item]]


BENCHMARKS = {
    "global-mmlu": Benchmark("en", "*/test-00000-of-00001.parquet", lambda p: p.parent.name, read_global_mmlu),
    "mmlu-prox": Benchmark("en", "*/test-00000-of-00001.parquet", lambda p: p.parent.name, read_mmlu_prox),
    "belebele": Benchmark("eng_Latn", "data/*.jsonl", lambda p: p.stem, read_belebele),
    "mmmlu": Benchmark("en", "test/mmlu_*.csv", lambda p: p.stem.removeprefix("mmlu_"), read_mmmlu),
}


# Benchmarks that carry no English ids: (file under raw, reader).
ALONE = {"jmmlu": ("jmmlu/JMMLU.zip", read_jmmlu)}


def load(name: str, raw: Path):
    """(reference items, [(language, function returning its items)]) for one benchmark."""
    bench = BENCHMARKS[name]
    root = raw / name
    paths = {bench.language(p): p for p in sorted(root.glob(bench.pattern))}
    if not paths:
        raise InputError(f"no files under {root}; run scripts/download.py {name}")
    if name == "mmmlu":
        english = read_mmlu_english(root / "all" / "test-00000-of-00001.parquet")
        return english, [(lang, lambda p=p: read_mmmlu(p, english)) for lang, p in paths.items()]
    english = bench.read(paths.pop(bench.reference))
    return english, [(lang, lambda p=p: bench.read(p)) for lang, p in paths.items()]
