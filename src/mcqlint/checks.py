"""Mechanical checks on translated multiple-choice questions.

Each translated item is compared with the English item it came from. A finding
states a fact about the text (two options read the same, the answer key
differs, a field is empty). It is not a judgement of translation quality.
"""

import re
import unicodedata
from dataclasses import dataclass

CHECKS = (
    "keyed_option_duplicated",
    "other_options_duplicated",
    "answer_missing",
    "answer_differs",
    "option_count_differs",
    "empty_field",
    "replacement_character",
    "question_in_english",
)

# The checks that work without an English source.
ALONE_CHECKS = (
    "keyed_option_duplicated",
    "other_options_duplicated",
    "answer_missing",
    "empty_field",
    "replacement_character",
)

# Code and equations often stay the same in every language.
CODE_OR_MATH = re.compile(r"\\[a-zA-Z]+|←|[{};=]|\w\(")


@dataclass(frozen=True)
class Item:
    id: str
    question: str
    options: tuple[str, ...]
    answer: int  # position of the keyed option
    context: str = ""  # reading passage, when the benchmark has one


def normalize(text: str) -> str:
    """NFKC and single spaces. Case is kept, because AA and aa can differ."""
    return " ".join(unicodedata.normalize("NFKC", text).split())


def match(texts: list[str]) -> str:
    """How close the closest two of these texts are, given that they read the same.

    "exact": the same characters. "spacing": the same letters, with other spaces
    or another encoding of an accent. "folded": the same only after NFKC, which
    also turns x\u00b2 into x2, so the two can differ in meaning.
    """
    def repeats(values: list[str]) -> bool:
        return len(set(values)) < len(values)

    if repeats(texts):
        return "exact"
    if repeats([" ".join(unicodedata.normalize("NFC", text).split()) for text in texts]):
        return "spacing"
    return "folded"


def loose(text: str) -> str:
    """Only a-z, digits and operators, lower case: where English options must differ."""
    return re.sub(r"[^a-z0-9<>=+\-*/^]", "", unicodedata.normalize("NFKC", text).lower())


def duplicated_pairs(english: Item, translated: Item) -> list[tuple[int, int]]:
    """Option positions that differ in English and read the same in the translation.

    English options that differ only in case, punctuation or characters outside
    a-z are skipped, so the result is a lower bound.
    """
    if len(english.options) != len(translated.options):
        return []
    shown = [normalize(option) for option in translated.options]
    source = [loose(option) for option in english.options]
    return [
        (i, j)
        for i in range(len(shown))
        for j in range(i + 1, len(shown))
        if shown[i] and shown[i] == shown[j] and source[i] != source[j]
    ]


def left_in_english(english: Item, translated: Item) -> bool:
    """A long English question, without code or equations, that was not translated."""
    if CODE_OR_MATH.search(english.question):
        return False
    if len(re.findall(r"[A-Za-z]{3,}", english.question)) < 8:
        return False
    return normalize(english.question) == normalize(translated.question)


def check_item(english: Item, translated: Item) -> list[tuple[str, list[int]]]:
    """(check name, option positions involved) for every check the item fails.

    "Keyed" means the key of the translated item, the one a model is scored with.
    """
    found: list[tuple[str, list[int]]] = []
    pairs = duplicated_pairs(english, translated)
    keyed = {i for pair in pairs if translated.answer in pair for i in pair}
    if keyed:
        found.append(("keyed_option_duplicated", sorted(keyed)))
    others = {i for pair in pairs if translated.answer not in pair for i in pair} - keyed
    if others:
        found.append(("other_options_duplicated", sorted(others)))

    if not 0 <= translated.answer < len(translated.options):
        found.append(("answer_missing", []))
    elif translated.answer != english.answer:
        found.append(("answer_differs", []))
    if len(translated.options) != len(english.options):
        found.append(("option_count_differs", []))

    empty = [i for i, (a, b) in enumerate(zip(english.options, translated.options))
             if a.strip() and not b.strip()]
    if empty or any(a.strip() and not b.strip() for a, b in
                    ((english.question, translated.question), (english.context, translated.context))):
        found.append(("empty_field", empty))

    def fields(item: Item) -> str:
        return "".join((item.question, item.context, *item.options))

    if "�" in fields(translated) and "�" not in fields(english):
        found.append(("replacement_character", []))
    if left_in_english(english, translated):
        found.append(("question_in_english", []))
    return found


def shown_twice(item: Item) -> list[tuple[int, int]]:
    """Option positions that read the same, when there is no source to compare with."""
    shown = [normalize(option) for option in item.options]
    return [(i, j) for i in range(len(shown)) for j in range(i + 1, len(shown))
            if shown[i] and shown[i] == shown[j]]


def check_alone(item: Item) -> list[tuple[str, list[int]]]:
    """The checks that need only the item itself. Same result shape as check_item."""
    found: list[tuple[str, list[int]]] = []
    pairs = shown_twice(item)
    keyed = {i for pair in pairs if item.answer in pair for i in pair}
    if keyed:
        found.append(("keyed_option_duplicated", sorted(keyed)))
    others = {i for pair in pairs if item.answer not in pair for i in pair} - keyed
    if others:
        found.append(("other_options_duplicated", sorted(others)))
    if not 0 <= item.answer < len(item.options):
        found.append(("answer_missing", []))
    empty = [i for i, option in enumerate(item.options) if not option.strip()]
    if empty or not item.question.strip():
        found.append(("empty_field", empty))
    if "\ufffd" in "".join((item.question, item.context, *item.options)):
        found.append(("replacement_character", []))
    return found


def keyed_duplicate_in_source(english: Item) -> list[int]:
    """Positions that read the same as the keyed option in the English item itself."""
    if not 0 <= english.answer < len(english.options):
        return []
    shown = [normalize(option) for option in english.options]
    same = [i for i, text in enumerate(shown) if text == shown[english.answer]]
    return same if len(same) > 1 else []
