"""Command line.

    mcq-lint run global-mmlu [--languages ja ko]
    mcq-lint run jmmlu
    mcq-lint check TRANSLATED.jsonl [--reference ENGLISH.jsonl]
    mcq-lint show global-mmlu ja abstract_algebra/test/0
"""

import argparse
import csv
import json
from pathlib import Path

from . import datasets
from .checks import ALONE_CHECKS, CHECKS, Item, check_alone, check_item, keyed_duplicate_in_source

SOURCE_CHECK = "keyed_option_duplicated_in_english"
COLUMNS = ["language", "items", "missing", "not_in_english", "repeated_id", *CHECKS]


def by_id(items: list[Item]) -> tuple[dict[str, Item], int]:
    table: dict[str, Item] = {}
    for item in items:
        table.setdefault(item.id, item)
    return table, len(items) - len(table)


def record(language: str, check: str, english: Item, translated: Item, positions: list[int]) -> dict:
    out = {"language": language, "id": english.id, "check": check,
           "options": [datasets.LETTERS[i] for i in positions],
           "key": datasets.LETTERS[english.answer] if english.answer >= 0 else ""}
    if positions:
        out["english"] = [english.options[i] for i in positions]
        out["translation"] = [translated.options[i] for i in positions if i < len(translated.options)]
    else:
        out["english"] = [english.question]
        out["translation"] = [translated.question]
    return out


def compare(language: str, english: dict[str, Item], items: list[Item]) -> tuple[list[dict], dict]:
    translated, repeated = by_id(items)
    findings = []
    counts = dict.fromkeys(CHECKS, 0)
    for item_id, source in english.items():
        other = translated.get(item_id)
        if other is None:
            continue
        for check, positions in check_item(source, other):
            counts[check] += 1
            findings.append(record(language, check, source, other, positions))
    counts |= {"language": language, "items": len(english.keys() & translated.keys()),
               "missing": len(english.keys() - translated.keys()),
               "not_in_english": len(translated.keys() - english.keys()), "repeated_id": repeated}
    return findings, counts


def alone(name: str, items: list[Item], out: Path) -> None:
    """Checks that need no English source."""
    findings = []
    counts = dict.fromkeys(ALONE_CHECKS, 0)
    for item in items:
        for check, positions in check_alone(item):
            counts[check] += 1
            findings.append({
                "id": item.id, "check": check,
                "options": [datasets.LETTERS[i] for i in positions],
                "key": datasets.LETTERS[item.answer] if item.answer >= 0 else "",
                "text": [item.options[i] for i in positions] or [item.question],
            })
    write(out / name, findings, [counts | {"items": len(items)}], ["items", *ALONE_CHECKS])
    print(f"{name}: {len(items):,} items, no English source")
    for check in ALONE_CHECKS:
        if counts[check]:
            print(f"  {check}: {counts[check]}")


def write(out: Path, findings: list[dict], rows: list[dict], columns: list[str] = COLUMNS) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / "findings.jsonl").open("w", encoding="utf-8") as handle:
        for finding in findings:
            handle.write(json.dumps(finding, ensure_ascii=False) + "\n")
    with (out / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def report(name: str, findings: list[dict], rows: list[dict]) -> None:
    keyed = [f for f in findings if f["check"] == "keyed_option_duplicated" ]
    print(f"{name}: {len(rows)} languages, {sum(r['items'] for r in rows):,} translated items")
    print(f"  keyed option duplicated: {len(keyed)} item-language cases, "
          f"{len({f['id'] for f in keyed})} distinct items, {len({f['language'] for f in keyed})} languages")
    for check in (*CHECKS[1:], SOURCE_CHECK):
        hits = [f for f in findings if f["check"] == check]
        if hits:
            print(f"  {check}: {len(hits)}")
    short = {k: sum(r[k] for r in rows) for k in ("missing", "not_in_english", "repeated_id")}
    print("  " + ", ".join(f"{k}: {v}" for k, v in short.items()))


def run(name: str, raw: Path, out: Path, languages: list[str] | None) -> None:
    reference, others = datasets.load(name, raw)
    english, repeated = by_id(reference)
    findings = [record(datasets.BENCHMARKS[name].reference, SOURCE_CHECK, item, item, positions)
                for item in english.values() if (positions := keyed_duplicate_in_source(item))]
    rows = []
    for language, read in others:
        if languages and language not in languages:
            continue
        found, counts = compare(language, english, read())
        findings += found
        rows.append(counts)
    write(out / name, findings, rows)
    report(name, findings, rows)
    if repeated:
        print(f"  English ids repeated: {repeated}")


def show(name: str, raw: Path, language: str, item_id: str) -> None:
    reference, others = datasets.load(name, raw)
    english = by_id(reference)[0]
    translated = by_id(dict(others)[language]())[0]
    for label, item in (("English", english[item_id]), (language, translated[item_id])):
        print(f"--- {label}")
        if item.context:
            print(item.context)
        print(item.question)
        for i, option in enumerate(item.options):
            mark = "*" if i == english[item_id].answer else " "
            print(f" {mark}{datasets.LETTERS[i]}. {option}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="mcq-lint",
                                     description="Mechanical checks for translated multiple-choice benchmarks.")
    parser.add_argument("--raw", type=Path, default=Path("data/raw"), help="downloaded files")
    parser.add_argument("--out", type=Path, default=Path("results"))
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("run", help="check a known benchmark")
    p.add_argument("benchmark", choices=[*datasets.BENCHMARKS, *datasets.ALONE])
    p.add_argument("--languages", nargs="*")

    p = commands.add_parser("check", help="check your own questions (JSONL)")
    p.add_argument("translated", type=Path)
    p.add_argument("--reference", type=Path, help="the English items, when you have them")

    p = commands.add_parser("show", help="print one item next to its English source")
    p.add_argument("benchmark", choices=datasets.BENCHMARKS)
    p.add_argument("language")
    p.add_argument("id")

    args = parser.parse_args(argv)
    if args.command == "run" and args.benchmark in datasets.ALONE:
        file, read = datasets.ALONE[args.benchmark]
        alone(args.benchmark, read(args.raw / file), args.out)
    elif args.command == "run":
        run(args.benchmark, args.raw, args.out, args.languages)
    elif args.command == "show":
        show(args.benchmark, args.raw, args.language, args.id)
    elif args.reference is None:
        alone(args.translated.stem, datasets.read_jsonl(args.translated), args.out)
    else:
        english = by_id(datasets.read_jsonl(args.reference))[0]
        findings, counts = compare(args.translated.stem, english, datasets.read_jsonl(args.translated))
        write(args.out / args.translated.stem, findings, [counts])
        report(args.translated.stem, findings, [counts])


if __name__ == "__main__":
    main()
