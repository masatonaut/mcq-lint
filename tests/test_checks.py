from mcqlint.checks import Item, check_item, duplicated_pairs, keyed_duplicate_in_source

ENGLISH = Item("1", "Which switch turns the machine off?",
               ("On Switch", "Power Meter", "Fuse", "Off Switch"), 3)


def names(english: Item, translated: Item) -> list[str]:
    return [name for name, _ in check_item(english, translated)]


def translated(*options: str, answer: int = 3, question: str = "機械を止めるスイッチは？") -> Item:
    return Item("1", question, options, answer)


def test_two_different_options_with_one_translation():
    item = translated("オンスイッチ", "電力計", "ヒューズ", "オンスイッチ")
    assert check_item(ENGLISH, item) == [("keyed_option_duplicated", [0, 3])]


def test_full_width_and_spacing_do_not_hide_a_duplicate():
    item = translated("Ａ  型", "電力計", "ヒューズ", "A 型")
    assert names(ENGLISH, item) == ["keyed_option_duplicated"]


def test_duplicate_between_wrong_options_is_reported_separately():
    item = translated("電力計", "電力計", "ヒューズ", "オフスイッチ")
    assert check_item(ENGLISH, item) == [("other_options_duplicated", [0, 1])]


def test_case_is_kept():
    english = Item("2", "Genotype?", ("AA", "Aa", "aa", "Bb"), 0)
    assert duplicated_pairs(english, Item("2", "遺伝子型は？", ("AA", "Aa", "aa", "Bb"), 0)) == []


def test_options_already_equal_in_english_are_not_blamed_on_the_translation():
    english = Item("3", "Pick one.", ("Yes.", "yes", "No", "Never"), 0)
    item = Item("3", "一つ選ぶ。", ("はい", "はい", "いいえ", "決して"), 0)
    assert check_item(english, item) == []


def test_source_duplicate():
    assert keyed_duplicate_in_source(Item("4", "?", ("2", "2", "3", "4"), 1)) == [0, 1]
    assert keyed_duplicate_in_source(ENGLISH) == []


def test_answer_key_empty_field_and_broken_encoding():
    item = translated("オン", "", "ヒュー�ズ", "オフ", answer=0)
    assert names(ENGLISH, item) == ["answer_differs", "empty_field", "replacement_character"]


def test_option_count():
    assert names(ENGLISH, translated("オン", "電力計", "オフ", answer=2)) == ["answer_differs", "option_count_differs"]
    assert names(ENGLISH, translated("オン", "電力計", "オフ", answer=3)) == ["answer_missing", "option_count_differs"]


def test_untranslated_question_needs_a_long_english_sentence():
    english = Item("5", "Which of these is the most likely result of a sudden drop in the interest rate?",
                   ("a", "b", "c", "d"), 0)
    assert names(english, english) == ["question_in_english"]
    code = Item("6", "What does print(len(values)) show when values is an empty list in the program?",
                ("a", "b", "c", "d"), 0)
    assert names(code, code) == []
    assert names(ENGLISH, ENGLISH) == []


def test_without_a_source_identical_options_are_reported_and_case_is_kept():
    from mcqlint.checks import check_alone

    item = Item("s/1", "q", ("BB", "Bb", " BB ", "bb"), 0)
    assert check_alone(item) == [("keyed_option_duplicated", [0, 2])]
    assert check_alone(Item("s/2", "q", ("x", "y", "y", "z"), 0)) == [("other_options_duplicated", [1, 2])]
    assert check_alone(Item("s/3", "q", ("a", "b", "c", "d"), -1)) == [("answer_missing", [])]
