"""Mechanical checks on translated multiple-choice questions.

Each translated item is compared with the English item it came from. A finding
states a fact about the text (two options read the same, the answer key
differs, a field is empty). It is not a judgement of translation quality.
"""

import re
import unicodedata
from dataclasses import dataclass
from typing import NamedTuple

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

# A finding about the English item, not about a translation.
SOURCE_CHECK = "keyed_option_duplicated_in_english"

# Code and equations often stay the same in every language.
CODE_OR_MATH = re.compile(r"\\[a-zA-Z]+|←|[{};=]|\w\(")


@dataclass(frozen=True)
class Item:
    id: str
    question: str
    options: tuple[str, ...]
    answer: int  # position of the keyed option
    context: str = ""  # reading passage, when the benchmark has one


class Found(NamedTuple):
    check: str
    options: list[int]  # positions involved, empty when the finding is about the whole item
    match: str = ""  # for duplicates: how close the texts are, one of CLOSENESS


def normalize(text: str) -> str:
    """NFKC and single spaces. Case is kept, because AA and aa can differ."""
    return " ".join(unicodedata.normalize("NFKC", text).split())


CLOSENESS = ("exact", "spacing", "folded")  # closest first


def match(a: str, b: str) -> str:
    """How close two texts are, given that they read the same.

    "exact": the same characters. "spacing": the same letters, with other spaces
    or another encoding of an accent. "folded": the same only after NFKC, which
    also turns x\u00b2 into x2, so the two can differ in meaning.
    """
    if a == b:
        return "exact"
    if " ".join(unicodedata.normalize("NFC", a).split()) == " ".join(unicodedata.normalize("NFC", b).split()):
        return "spacing"
    return "folded"


def loose(text: str) -> str:
    """Only a-z, digits and operators, lower case: where English options must differ."""
    return re.sub(r"[^a-z0-9<>=+\-*/^]", "", unicodedata.normalize("NFKC", text).lower())


def repeated_pairs(item: Item) -> list[tuple[int, int]]:
    """Option positions that read the same."""
    shown = [normalize(option) for option in item.options]
    return [(i, j) for i in range(len(shown)) for j in range(i + 1, len(shown))
            if shown[i] and shown[i] == shown[j]]


def duplicated_pairs(english: Item, translated: Item) -> list[tuple[int, int]]:
    """Option positions that differ in English and read the same in the translation.

    English options that differ only in case, punctuation or characters outside
    a-z are skipped, so the result is a lower bound. When the two items have a
    different number of options, positions do not line up and nothing is skipped.
    """
    pairs = repeated_pairs(translated)
    if not pairs or len(english.options) != len(translated.options):
        return pairs
    source = [loose(option) for option in english.options]
    return [(i, j) for i, j in pairs if source[i] != source[j]]


def duplicates(item: Item, pairs: list[tuple[int, int]]) -> list[Found]:
    """Sort repeated options into those that involve the keyed option and the rest.

    How close the keyed option is to another is decided by the pairs it is in.
    When A, B and C read the same and A is the key, that is one finding. If A
    matches only after folding, B and C are also reported on their own, because a
    folded finding never fails a run.
    """
    def closeness(pair: tuple[int, int]) -> str:
        return match(item.options[pair[0]], item.options[pair[1]])

    def finding(check: str, some: list[tuple[int, int]]) -> Found:
        return Found(check, sorted({i for pair in some for i in pair}),
                     min(map(closeness, some), key=CLOSENESS.index))

    found = []
    others = [pair for pair in pairs if item.answer not in pair]
    if keyed := [pair for pair in pairs if item.answer in pair]:
        found.append(finding("keyed_option_duplicated", keyed))
        _, group, close = found[0]
        others = [pair for pair in others if not set(pair) <= set(group)
                  or (close == "folded" and closeness(pair) != "folded")]
    if others:
        found.append(finding("other_options_duplicated", others))
    return found


def left_in_english(english: Item, translated: Item) -> bool:
    """A long English question, without code or equations, that was not translated."""
    if CODE_OR_MATH.search(english.question):
        return False
    if len(re.findall(r"[A-Za-z]{3,}", english.question)) < 8:
        return False
    return normalize(english.question) == normalize(translated.question)


def check_item(english: Item, translated: Item) -> list[Found]:
    """Every check the item fails.

    "Keyed" means the key of the translated item, the one a model is scored with.
    """
    found = duplicates(translated, duplicated_pairs(english, translated))
    if not 0 <= translated.answer < len(translated.options):
        found.append(Found("answer_missing", []))
    elif translated.answer != english.answer:
        found.append(Found("answer_differs", []))

    if len(translated.options) == len(english.options):
        empty = [i for i, (a, b) in enumerate(zip(english.options, translated.options))
                 if a.strip() and not b.strip()]
    else:
        found.append(Found("option_count_differs", []))
        empty = [i for i, option in enumerate(translated.options) if not option.strip()]
    if empty or any(a.strip() and not b.strip() for a, b in
                    ((english.question, translated.question), (english.context, translated.context))):
        found.append(Found("empty_field", empty))

    def fields(item: Item) -> str:
        return "".join((item.question, item.context, *item.options))

    if "�" in fields(translated) and "�" not in fields(english):
        found.append(Found("replacement_character", []))
    if left_in_english(english, translated):
        found.append(Found("question_in_english", []))
    return found


def check_alone(item: Item) -> list[Found]:
    """The checks that need only the item itself."""
    found = duplicates(item, repeated_pairs(item))
    if not 0 <= item.answer < len(item.options):
        found.append(Found("answer_missing", []))
    empty = [i for i, option in enumerate(item.options) if not option.strip()]
    if empty or not item.question.strip():
        found.append(Found("empty_field", empty))
    if "\ufffd" in "".join((item.question, item.context, *item.options)):
        found.append(Found("replacement_character", []))
    return found


def check_source(english: Item) -> list[Found]:
    """The keyed option already appears twice in the English item itself."""
    return [Found(SOURCE_CHECK, options, close)
            for check, options, close in duplicates(english, repeated_pairs(english))
            if check == "keyed_option_duplicated"]
