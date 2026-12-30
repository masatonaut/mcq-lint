# mcq-lint

Mechanical checks for translated multiple-choice benchmarks.

Each translated item is compared with the English item it came from. A finding is a fact about the text (two options read the same, a field is empty), not a judgement of translation quality. Where a benchmark carries no English ids, the checks that need only the item itself still run.

## Results

Global-MMLU, `moral_scenarios`: in Kyrgyz, all 895 items have four identical options. In Lithuanian, all 895 items have identical options A and C, and A or C is the answer in 434 of them. English has four different options. lm-eval's `global_mmlu_full_ky_moral_scenarios` and `global_mmlu_full_lt_moral_scenarios` show these options and score the letter.

Test splits at the revisions listed below:

| Benchmark | Translated languages | Items checked | Keyed option duplicated: cases (distinct items) | Two other options duplicated |
| --- | ---: | ---: | ---: | ---: |
| Global-MMLU | 41 | 575,722 | 2,019 (1,311) | 1,196 |
| MMMLU | 14 | 196,588 | 194 (172) | 181 |
| MMLU-ProX | 28 | 329,252 | 321 (152) | 912 |
| Belebele | 121 | 108,900 | 27 (23) | 43 |

A case is one item in one language. When the keyed option is duplicated, a wrong option reads exactly like the right one.

MMMLU rows carry no item id, so row i is compared with row i of the English test split, and the subject must agree. A reorder inside one subject cannot be detected this way and tends to appear as `answer_differs`. None of the 194 MMMLU cases above is on a row whose answer letter differs from English. Without Chinese and Korean, where many rows carry an answer letter that differs from English, the counts are 173 cases, 153 questions and 12 languages.

In ten languages, Global-MMLU's test rows are identical to MMMLU's (question, options and key), so all 150 MMMLU cases in those languages are also in Global-MMLU. I reported the MMMLU cases on its [dataset page](https://huggingface.co/datasets/openai/MMMLU/discussions/19).

Also found: a few dozen empty options or questions, a few untranslated questions, and two Belebele questions with broken characters. Answer keys that differ from English in MMMLU and Global-MMLU show up too. Those were reported earlier by others, including the reordered Chinese and Korean high school world history rows ([MMMLU discussion 13](https://huggingface.co/datasets/openai/MMMLU/discussions/13), [MV2's audit of Global-MMLU key differences](https://github.com/munimtechnologies/munimtechnologies.github.io/tree/main/mcq-global-mmlu-key-drift)).

To check the Global-MMLU result without this tool:

```python
import pandas as pd

base = "https://huggingface.co/datasets/CohereLabs/Global-MMLU/resolve/0e619dbeb34206cd48705a1a0ea7fb21cae09993"
for lang in ["ky", "lt"]:
    df = pd.read_parquet(f"{base}/{lang}/test-00000-of-00001.parquet")
    ms = df[df.sample_id.str.startswith("moral_scenarios/")]
    a_is_c = ms.option_a == ms.option_c
    all_four = a_is_c & (ms.option_a == ms.option_b) & (ms.option_a == ms.option_d)
    print(lang, len(ms), all_four.sum(), a_is_c.sum(), (a_is_c & ms.answer.isin(["A", "C"])).sum())
```

It prints `ky 895 895 895 434` and `lt 895 0 895 434`: items, items with four identical options, items where A equals C, and those among them where A or C is the answer.

### JMMLU (Japanese)

27 of 7,536 questions show the same option text twice. In 13 of them the keyed option is one of the two, so a model that picks the twin is marked wrong. The counts are the same in the Hugging Face zip and in the GitHub files at commit `762cbf19`.

I matched the 27 to the English MMLU test split by hand:

| English MMLU at the same options | Questions | Keyed option duplicated |
| --- | ---: | ---: |
| Differ, so the duplicate appears in Japanese | 17 | 11 |
| Already identical | 7 | 2 |
| No English source (subjects written in Japanese) | 3 | 0 |

In one, `high_school_mathematics` row 79, all four options read `上午12时00分00秒`; the English options are four dates. Ids and option letters are in [results/jmmlu/against_english.csv](results/jmmlu/against_english.csv).

## Run it

Python 3.10 or later.

```bash
pip install .
python scripts/download.py global-mmlu
mcq-lint run global-mmlu
mcq-lint show global-mmlu ky moral_scenarios/test/854

python scripts/download.py jmmlu
mcq-lint run jmmlu
```

The downloads are about 195 MB (Global-MMLU), 176 MB (MMLU-ProX), 225 MB (Belebele) 129 MB (MMMLU with English MMLU) and 1 MB (JMMLU).

To check your own translation, give one JSON object per line (`id`, `question`, `options`, `answer` as a position starting at 0, and optionally `context`) for both the translation and the English source:

```bash
mcq-lint check translated.jsonl --reference english.jsonl
```

Without `--reference`, only the checks that need no source run: duplicated options, a missing answer, empty fields and broken characters.

Each run writes `results/<name>/findings.jsonl` (one finding per line, with the English and translated text involved) and `summary.csv` (counts per language).

## Checks

| Check | What it means |
| --- | --- |
| `keyed_option_duplicated` | The keyed option reads the same as another option, and the two differ in English by more than case or punctuation. |
| `other_options_duplicated` | Two other options read the same, under the same condition. |
| `answer_differs` | The answer key differs from English. |
| `option_count_differs` | The item has more or fewer options than in English. |
| `empty_field` | A question, option or passage is empty where English has text. |
| `replacement_character` | U+FFFD appears where English has none. |
| `question_in_english` | A question of eight or more English words, without code or equations, is unchanged. |
| `keyed_option_duplicated_in_english` | The English item already has the keyed option twice. |
| `answer_missing` | Without a source only: the answer is not one of the options. |

"Reads the same" means equal after Unicode NFKC and collapsing spaces. Case is kept, since `AA` and `aa` can be different answers.

## Limits

- The counts are a lower bound. English options that differ only in case, punctuation or characters outside a to z are skipped.
- Some pairs come from differences a language cannot easily express, such as word order or near synonyms. The item still cannot be answered as written.
- NFKC also folds full-width forms and superscripts, so `x²` and `x2` read the same. Without a source, check a flagged math pair by eye.
- The checks do not judge meaning. A wrong translation that stays distinct is not found.

## Data and licences

| Dataset | Revision | Licence |
| --- | --- | --- |
| [openai/MMMLU](https://huggingface.co/datasets/openai/MMMLU) | `325a01d` | MIT |
| [cais/mmlu](https://huggingface.co/datasets/cais/mmlu) (English reference for MMMLU) | `c30699e` | MIT |
| [CohereLabs/Global-MMLU](https://huggingface.co/datasets/CohereLabs/Global-MMLU) | `0e619db` | Apache 2.0 |
| [li-lab/MMLU-ProX](https://huggingface.co/datasets/li-lab/MMLU-ProX) | `8e6106a` | MIT |
| [facebook/belebele](https://huggingface.co/datasets/facebook/belebele) | `c8e56b6` | CC BY-SA 4.0 |
| [nlp-waseda/JMMLU](https://huggingface.co/datasets/nlp-waseda/JMMLU) | `3637b25` | CC BY-NC-ND 4.0 |

The code is MIT licensed. Findings files quote the text involved under each dataset's licence; `results/belebele` is shared under CC BY-SA 4.0. `results/jmmlu` holds ids, letters and counts only, with no question text.
