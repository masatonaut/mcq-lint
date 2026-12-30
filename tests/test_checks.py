from mcqlint.checks import Item, check_alone, check_item, check_source, duplicated_pairs

ENGLISH = Item("1", "Which switch turns the machine off?",
               ("On Switch", "Power Meter", "Fuse", "Off Switch"), 3)


def names(english: Item, translated: Item) -> list[str]:
    return [found.check for found in check_item(english, translated)]


def translated(*options: str, answer: int = 3, question: str = "機械を止めるスイッチは？") -> Item:
    return Item("1", question, options, answer)


def test_two_different_options_with_one_translation():
    item = translated("オンスイッチ", "電力計", "ヒューズ", "オンスイッチ")
    assert check_item(ENGLISH, item) == [("keyed_option_duplicated", [0, 3], "exact")]


def test_full_width_and_spacing_do_not_hide_a_duplicate():
    item = translated("Ａ  型", "電力計", "ヒューズ", "A 型")
    assert names(ENGLISH, item) == ["keyed_option_duplicated"]


def test_duplicate_between_wrong_options_is_reported_separately():
    item = translated("電力計", "電力計", "ヒューズ", "オフスイッチ")
    assert check_item(ENGLISH, item) == [("other_options_duplicated", [0, 1], "exact")]


def test_case_is_kept():
    english = Item("2", "Genotype?", ("AA", "Aa", "aa", "Bb"), 0)
    assert duplicated_pairs(english, Item("2", "遺伝子型は？", ("AA", "Aa", "aa", "Bb"), 0)) == []


def test_options_already_equal_in_english_are_not_blamed_on_the_translation():
    english = Item("3", "Pick one.", ("Yes.", "yes", "No", "Never"), 0)
    item = Item("3", "一つ選ぶ。", ("はい", "はい", "いいえ", "決して"), 0)
    assert check_item(english, item) == []


def test_source_duplicate():
    assert check_source(Item("4", "?", ("2", "2", "3", "4"), 1)) == [
        ("keyed_option_duplicated_in_english", [0, 1], "exact")]
    assert check_source(Item("4", "?", ("2", "2", "3", "4"), 2)) == []
    assert check_source(ENGLISH) == []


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
    item = Item("s/1", "q", ("BB", "Bb", " BB ", "bb"), 0)
    assert check_alone(item) == [("keyed_option_duplicated", [0, 2], "spacing")]
    assert check_alone(Item("s/2", "q", ("x", "y", "y", "z"), 0)) == [("other_options_duplicated", [1, 2], "exact")]
    assert check_alone(Item("s/3", "q", ("a", "b", "c", "d"), -1)) == [("answer_missing", [], "")]


THREE = Item("7", "Which one?", ("one", "two", "three"), 0)


def both_ways(*options: str, answer: int = 0) -> list:
    """The same finding is expected with and without the English item."""
    item = Item("7", "どれ？", options, answer)
    assert check_item(THREE, item) == check_alone(item)
    return check_alone(item)


def test_two_wrong_options_do_not_decide_how_close_the_keyed_option_is():
    assert both_ways("x\u00b2", "x2", "x2") == [
        ("keyed_option_duplicated", [0, 1, 2], "folded"), ("other_options_duplicated", [1, 2], "exact")]


def test_one_finding_when_the_keyed_option_and_two_others_are_the_same():
    assert both_ways("x2", "x2", "x2") == [("keyed_option_duplicated", [0, 1, 2], "exact")]
    assert both_ways("x2", " x2 ", " x2 ") == [("keyed_option_duplicated", [0, 1, 2], "spacing")]
    assert both_ways("x\u00b2", "x2", "\uff582") == [("keyed_option_duplicated", [0, 1, 2], "folded")]


def test_only_pairs_that_differ_in_english_count():
    # A and C are the same in English up to case, so only A = B and B = C are findings.
    english = Item("8", "Pick one.", ("Yes", "No", "yes"), 0)
    assert check_item(english, Item("8", "一つ選ぶ。", ("はい", "はい", "はい"), 0)) == [
        ("keyed_option_duplicated", [0, 1], "exact"), ("other_options_duplicated", [1, 2], "exact")]


def test_with_another_number_of_options_the_item_is_still_checked():
    assert check_item(THREE, Item("7", "どれ？", ("一", "二", "三", ""), 0)) == [
        ("option_count_differs", [], ""), ("empty_field", [3], "")]
    assert check_item(THREE, Item("7", "どれ？", ("一", "二", "三", "一"), 0)) == [
        ("keyed_option_duplicated", [0, 3], "exact"), ("option_count_differs", [], "")]
