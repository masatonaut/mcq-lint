"""Command line.

    mcq-lint run global-mmlu [--languages ja ko]
    mcq-lint run jmmlu
    mcq-lint check TRANSLATED.jsonl [--reference ENGLISH.jsonl] [--fail-on CHECK,CHECK]
    mcq-lint show global-mmlu ja abstract_algebra/test/0

Exit codes: 0 the checks ran, 1 a check named in --fail-on found something,
2 the input could not be checked.
"""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from . import __version__, datasets
from .checks import (ALONE_CHECKS, CHECKS, SOURCE_CHECK, Found, Item, check_alone, check_item,
                     check_source)
from .datasets import InputError

# Findings about ids. The check command lists them; run only counts them.
ID_CHECKS = ("repeated_id", "missing", "not_in_english")
SCHEMA = 1  # of findings.jsonl and run.json; goes up when a field changes meaning
COLUMNS = ["language", "items", "missing", "not_in_english", "repeated_id", *CHECKS]


def by_id(items: list[Item]) -> tuple[dict[str, Item], int]:
    table: dict[str, Item] = {}
    for item in items:
        table.setdefault(item.id, item)
    return table, len(items) - len(table)


def key_letter(item: Item) -> str:
    return datasets.LETTERS[item.answer] if 0 <= item.answer < len(item.options) else ""


def record(language: str, found: Found, english: Item | None, translated: Item) -> dict:
    """One line of findings.jsonl. English is None for an id that only the translation has."""
    def shown(item: Item | None) -> list[str]:
        if item is None:
            return []
        if found.options:
            return [item.options[i] for i in found.options if i < len(item.options)]
        return [item.question]

    return {"language": language, "id": translated.id, "check": found.check,
            "options": [datasets.LETTERS[i] for i in found.options],
            "key": key_letter(translated), "english_key": key_letter(english) if english else "",
            **({"match": found.match} if found.match else {}),
            "english": shown(english), "translation": shown(translated)}


def compare(language: str, english: dict[str, Item], items: list[Item]) -> tuple[list[dict], dict]:
    """Compare items by id. An item with no English source gets the checks that need none."""
    translated, repeated = by_id(items)
    findings = []
    for item_id, source in english.items():
        if other := translated.get(item_id):
            findings += [record(language, found, source, other) for found in check_item(source, other)]
    for item_id, other in translated.items():
        if item_id not in english:
            findings += [record(language, found, None, other) for found in check_alone(other)]
    counts = dict.fromkeys(CHECKS, 0) | Counter(finding["check"] for finding in findings)
    counts |= {"language": language, "items": len(english.keys() & translated.keys()),
               "missing": len(english.keys() - translated.keys()),
               "not_in_english": len(translated.keys() - english.keys()), "repeated_id": repeated}
    return findings, counts


def alone(name: str, items: list[Item], out: Path) -> tuple[list[dict], dict]:
    """Checks that need no English source."""
    findings = []
    counts = dict.fromkeys(ALONE_CHECKS, 0)
    for item in items:
        for check, positions, close in check_alone(item):
            counts[check] += 1
            findings.append({
                "id": item.id, "check": check,
                "options": [datasets.LETTERS[i] for i in positions],
                "key": key_letter(item), **({"match": close} if close else {}),
                "text": [item.options[i] for i in positions] or [item.question],
            })
    write(out / name, findings, [counts | {"items": len(items)}], ["items", *ALONE_CHECKS])
    print(f"{name}: {len(items):,} items, no English source")
    for check in ALONE_CHECKS:
        if counts[check]:
            print(f"  {check}: {counts[check]}")
    return findings, counts | {"items": len(items)}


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
    findings = [record(datasets.BENCHMARKS[name].reference, found, item, item)
                for item in english.values() for found in check_source(item)]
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
            mark = "*" if i == item.answer else " "
            print(f" {mark}{datasets.LETTERS[i]}. {option}")


def id_findings(language: str, items: list[Item], english: list[Item]) -> list[dict]:
    """Ids used twice in either file and, with a source, ids that only one file has."""
    def found(check: str, ids) -> list[dict]:
        return [{"language": language, "id": i, "check": check, "options": [], "key": ""} for i in ids]

    def repeated(ids: list[str]) -> list[str]:
        seen: set[str] = set()
        return list(dict.fromkeys(i for i in ids if i in seen or seen.add(i)))

    ours, theirs = [item.id for item in items], [item.id for item in english]
    out = found("repeated_id", dict.fromkeys(repeated(ours) + repeated(theirs)))
    if english:
        here, there = dict.fromkeys(ours), dict.fromkeys(theirs)
        out += found("missing", [i for i in there if i not in here])
        out += found("not_in_english", [i for i in here if i not in there])
    return out


def chosen_checks(names: str, with_source: bool) -> list[str]:
    """The checks in --fail-on. A name that could never fire is an error, not a silent pass."""
    chosen = [name.strip() for name in names.split(",") if name.strip()]
    without = {*ALONE_CHECKS, "repeated_id"}
    for name in chosen:
        if name not in {*CHECKS, SOURCE_CHECK, *ID_CHECKS}:
            raise InputError(f"unknown check: {name}")
        if not with_source and name not in without:
            raise InputError(f"{name} needs --reference")
    return chosen


def check_file(path: Path, reference: Path | None, fail_on: str, out: Path) -> int:
    """Check one JSONL file. The log names items and options and never prints their text."""
    chosen = chosen_checks(fail_on, reference is not None)
    items, name = datasets.read_jsonl(path), path.stem
    english = datasets.read_jsonl(reference) if reference else []
    ids = id_findings(name, items, english)
    repeated = sum(f["check"] == "repeated_id" for f in ids)
    if english:
        source = by_id(english)[0]
        findings, counts = compare(name, source, items)
        if not counts["items"]:
            raise InputError(f"no id is in both {path.name} and {reference.name}; nothing was compared")
        findings += [record("en", found, item, item) for item in source.values() for found in check_source(item)]
        counts["repeated_id"] = repeated
        report(name, findings, [counts])
        if counts["not_in_english"]:
            print(f"  {counts['not_in_english']} not in English: only the checks that need no source were run")
    else:
        findings, counts = alone(name, items, out)
        counts["repeated_id"] = repeated
        if repeated:
            print(f"  repeated_id: {repeated}")
    findings = ids + findings
    write(out / name, findings, [counts], COLUMNS if english else ["items", "repeated_id", *ALONE_CHECKS])

    failures = [f for f in findings if f["check"] in chosen and f.get("match") != "folded"]
    files = {"translated": path} | ({"reference": reference} if reference else {})
    (out / name / "run.json").write_text(json.dumps({
        "schema": SCHEMA, "mcq_lint": __version__,
        "files": {role: {"name": file.name, "sha256": hashlib.sha256(file.read_bytes()).hexdigest()}
                  for role, file in files.items()},
        "items": counts["items"],
        "counts": {k: v for k, v in counts.items() if k not in ("language", "items")},
        "fail_on": chosen, "failures": len(failures),
    }, indent=2) + "\n", encoding="utf-8")
    if failures:
        print(f"Failed: {len(failures)}")
        for f in failures[:20]:
            print(f"  {f['check']}: {f['id']}" + (f" ({', '.join(f['options'])})" if f["options"] else ""))
        if len(failures) > 20:
            print(f"  and {len(failures) - 20} more in {out / name / 'findings.jsonl'}")
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    args = parse(argv)
    try:
        if args.command == "check":
            return check_file(args.translated, args.reference, args.fail_on, args.out)
        if args.command == "show":
            show(args.benchmark, args.raw, args.language, args.id)
        elif args.benchmark in datasets.ALONE:
            file, read = datasets.ALONE[args.benchmark]
            alone(args.benchmark, read(args.raw / file), args.out)
        else:
            run(args.benchmark, args.raw, args.out, args.languages)
    except (InputError, OSError, UnicodeError) as problem:
        print(f"mcq-lint: {problem}", file=sys.stderr)
        return 2
    return 0


def parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="mcq-lint",
                                     description="Mechanical checks for translated multiple-choice benchmarks.")
    parser.add_argument("--version", action="version", version=f"mcq-lint {__version__}")
    parser.add_argument("--raw", type=Path, default=Path("data/raw"), help="downloaded files")
    parser.add_argument("--out", type=Path, default=Path("results"))
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("run", help="check a known benchmark")
    p.add_argument("benchmark", choices=[*datasets.BENCHMARKS, *datasets.ALONE])
    p.add_argument("--languages", nargs="*")

    p = commands.add_parser("check", help="check your own questions (JSONL)")
    p.add_argument("translated", type=Path)
    p.add_argument("--reference", type=Path, help="the English items, when you have them")
    p.add_argument("--fail-on", default="", metavar="CHECK,CHECK",
                   help="exit with 1 when one of these checks finds something (default: report only)")

    p = commands.add_parser("show", help="print one item next to its English source")
    p.add_argument("benchmark", choices=datasets.BENCHMARKS)
    p.add_argument("language")
    p.add_argument("id")

    return parser.parse_args(argv)


if __name__ == "__main__":
    sys.exit(main())
