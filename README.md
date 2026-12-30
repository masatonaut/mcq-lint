# mcq-lint

Mechanical checks for translated multiple-choice benchmarks.

Each translated item is compared with the English item it came from. A finding is a fact about the text (two options read the same, a field is empty), not a judgement of translation quality. Where a benchmark carries no English ids, the checks that need only the item itself still run.

You can also run it on your own files, for example [before you publish a translation](#check-your-own-files).

## Results

Global-MMLU, `moral_scenarios`: in Kyrgyz, all 895 items have four identical options. In Lithuanian, all 895 items have identical options A and C, and A or C is the answer in 434 of them. English has four different options. lm-eval's `global_mmlu_full_ky_moral_scenarios` and `global_mmlu_full_lt_moral_scenarios` show these options and score the letter.

Test splits at the revisions listed below:

| Benchmark | Translated languages | Items checked | Keyed option duplicated: cases (distinct items) | Two other options duplicated |
| --- | ---: | ---: | ---: | ---: |
| Global-MMLU | 41 | 575,722 | 2,019 (1,311) | 1,196 |
| MMMLU | 14 | 196,588 | 194 (172) | 181 |
| MMLU-ProX | 28 | 329,252 | 321 (152) | 912 |
| Belebele | 121 | 108,900 | 27 (23) | 43 |

A case is one item in one language. When the keyed option is duplicated, a wrong option reads the same as the right one. Six of the Global-MMLU cases, six of the MMMLU cases and one Belebele case differ in spaces or in how an accent is stored; in the others the characters are the same. I have not measured the effect on model scores.

MMMLU rows carry no item id, so row i is compared with row i of the English test split, and the subject must agree. A reorder inside one subject cannot be detected this way and tends to appear as `answer_differs`. None of the 194 MMMLU cases above is on a row whose answer letter differs from English. Without Chinese and Korean, where many rows carry an answer letter that differs from English, the counts are 173 cases, 153 questions and 12 languages.

[ChoiceAudit](https://github.com/ArtificialZeng/AI-Benchmark-Audits/blob/main/studies/ChoiceAudit/README.md) counted duplicates of the keyed option in the same MMMLU revision before I did and reports 244. It counts every exact duplicate, including pairs that are already the same in English, which are left out here. The two lists share 188 cases. Its other 56 are 55 pairs that are the same in English and one that differs there only in case or punctuation. The 6 cases found only here differ in spaces or in how an accent is stored.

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
pip install ".[benchmarks]"
python scripts/download.py global-mmlu
mcq-lint run global-mmlu
mcq-lint show global-mmlu ky moral_scenarios/test/854

python scripts/download.py jmmlu
mcq-lint run jmmlu
```

The downloads are about 195 MB (Global-MMLU), 176 MB (MMLU-ProX), 225 MB (Belebele), 129 MB (MMMLU with English MMLU) and 1 MB (JMMLU). Each file is checked against the SHA-256 that the Hub records for it, or against its size where the Hub records none.

Each run writes `results/<name>/findings.jsonl` (one finding per line, with the English and translated text involved) and `summary.csv` (counts per language).

## Check your own files

You need Python 3.10 or later and Git, and a virtual environment is the simplest place to install it. The command uses no other package; pip fetches only the build tool.

```bash
pip install git+https://github.com/masatonaut/mcq-lint@v0.2.1
mcq-lint check translated.jsonl --reference english.jsonl
```

Both files hold one JSON object per line, matched by `id`. `id` is text or a whole number, `answer` is a position (the first option is 0), and the rest is text. `context` is optional. `null` counts as empty text; a number or an object where text belongs is an error.

```json
{"id": "sum", "question": "What is 6 + 7?", "options": ["11", "12", "13", "14"], "answer": 2}
```

Without `--reference`, the checks that need no source still run. With it, two kinds of item cannot be compared option by option, and they get the checks that need no source too:

- An id that only the translation has. It is listed as `not_in_english`, and it is not in the count of items compared.
- An item with more or fewer options than in English. It is listed as `option_count_differs`.

By default the command only reports. To stop a release, name the checks that should fail it. This list covers broken items and files that do not line up. It leaves out `other_options_duplicated`, because the right option is still distinct there:

```bash
mcq-lint check translated.jsonl --reference english.jsonl \
  --fail-on keyed_option_duplicated,answer_missing,empty_field,option_count_differs,repeated_id,missing,not_in_english
```

| Exit code | Meaning |
| ---: | --- |
| 0 | The checks ran, and nothing named in `--fail-on` was found. |
| 1 | A check named in `--fail-on` found something. |
| 2 | The input could not be checked: a malformed line, an empty file, no id in both files, or an unknown check name. |

The log shows ids and option letters, not the text. The text is in `results/<file name>/findings.jsonl`, next to `run.json` (tool version, SHA-256 of each input, counts). Leave `findings.jsonl` out of public CI artifacts if your data is not public.

[examples/](examples) has a small English file, a clean translation and a broken one. [This repository's workflow](.github/workflows/check.yml) runs all three on GitHub Actions. In your own workflow, the two commands above are enough.

## Checks

| Check | What it means |
| --- | --- |
| `keyed_option_duplicated` * | The keyed option reads the same as another option, and the two differ in English by more than case or punctuation. |
| `other_options_duplicated` * | Two other options read the same, under the same condition. |
| `answer_missing` * | The answer is not one of the options. |
| `answer_differs` | The answer key differs from English. |
| `option_count_differs` | The item has more or fewer options than in English. |
| `empty_field` * | A question, option or passage is empty where English has text. |
| `replacement_character` * | U+FFFD appears where English has none. |
| `question_in_english` | A question of eight or more English words, without code or equations, is unchanged. |
| `keyed_option_duplicated_in_english` | The English item already has the keyed option twice. |
| `repeated_id` * | An id is used twice. The first item is the one checked. |
| `missing`, `not_in_english` | An id is only in the English file, or only in the translation. |

\* These also run without an English source. Then any repeated text, empty question or option, or U+FFFD is a finding, since there is no English to compare with.

The keyed option is the one named by the translated item, since that is what a model is scored with. A finding also gives the English key, because the two can differ when a translation reorders its options.

"Reads the same" means equal after Unicode NFKC and collapsing spaces. Case is kept, since `AA` and `aa` can be different answers. Each finding says how close the closest pair is. For `keyed_option_duplicated`, only pairs with the keyed option count:

| `match` | Meaning |
| --- | --- |
| `exact` | The same characters. |
| `spacing` | The same letters, with other spaces or another encoding of an accent. |
| `folded` | The same only after NFKC, such as full-width `Ａ` and `A`, or `x²` and `x2`. These can differ in meaning, so they are reported but never fail a run. |

None of the keyed duplicates in the table above is `folded`.

## Limits

- The counts are a lower bound. English options that differ only in case, punctuation or characters outside a to z are skipped.
- Some pairs come from differences a language cannot easily express, such as word order or near synonyms. The option text alone still does not tell the keyed option from its duplicate.
- Options are compared with English by position, so the tool cannot confirm that a reordered item is right. If a translation reorders them, `answer_differs` usually shows it, and the English text beside a finding may belong to another option.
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
