# Language coverage of the Qwen4 Latin export

The [paired Qwen4 and DFlash2 export](experts.md#export-a-text-only-qwen4-target-and-matching-dflash2-draft)
accepts Chinese, Arabic and Hindi input through UTF-8 bytes. Expect
longer prompts and test whether the model still understands them. If
your work depends on translation or instructions in these languages,
use the original model as your baseline.

## What happens to Chinese input?

The original tokenizer has one token for `你好`. The compact tokenizer
uses six byte tokens, `E4 BD A0` for `你` and `E5 A5 BD` for `好`.
Decoding the sequence restores the text exactly. The model now sees
six positions with different embeddings. In [two runs of four Chinese checks](quality.md#chinese-on-qwen4)
it copied `北京欢迎你` correctly but missed both translations and the
arithmetic question.

| Input | Original tokens | Latin export tokens |
|---|---:|---:|
| `中` | 1 | 3 |
| `你好` | 1 | 6 |
| `苹果` | 1 | 6 |
| `北京欢迎你` | 2 | 15 |
| `请用阿拉伯数字回答：七加八等于几？` | 13 | 49 |

### How much context does that cost?

These are complete UTF-8 files with the same six topics. Counts include
punctuation and whitespace and exclude chat framing and special tokens.
Both tokenizers decoded every file exactly. The configured context window
stays the same, so the extra tokens leave less room for other input and
the answer. The ratios measure token counts. Latency depends on the runtime.

| Document | Original tokens | Latin export tokens | Context used relative to original |
|---|---:|---:|---:|
| [English](../examples/routes/en.txt) | 333 | 333 | 1.00× |
| [Spanish](../examples/routes/es.txt) | 383 | 383 | 1.00× |
| [Chinese](../examples/routes/zh.txt) | 288 | 1,493 | 5.18× |
| [Greek](../examples/routes/el.txt) | 639 | 3,210 | 5.02× |
| [Russian](../examples/routes/ru.txt) | 384 | 2,863 | 7.46× |
| [Arabic](../examples/routes/ar.txt) | 418 | 2,521 | 6.03× |
| [Hindi](../examples/routes/hi.txt) | 705 | 4,248 | 6.03× |

The [routing graph](graph.md) reports **242** Chinese positions because
its Han filter selects a subset of the original **288**. The router saw
the entire document. The [Gemma measurements](vocabulary.md#gemma-4-text-only-mlx-export)
use a different tokenizer.

## What changes in source code?

The tokenizer treats comments, string literals, identifiers and filenames
as input text. These counts are for individual strings without a trailing
newline. The filenames count when they appear in a prompt, patch or tool
argument.

| Text sent to the model | Original tokens | Latin export tokens |
|---|---:|---:|
| `message = "hello"` | 5 | 5 |
| `message = "你好"` | 5 | 10 |
| `# 读取配置文件` | 4 | 20 |
| `docs/指南.md` | 4 | 9 |
| `配置 = "默认"` | 5 | 15 |

Check exact paths in tool calls and apply generated patches to a test
checkout. A successful tokenizer round trip alone cannot tell you whether
the model will reproduce a filename or follow instructions in a comment.
For a vocabulary-only export, [`--keep-text`](../README.md#quick-start)
protects the original IDs found in supplied files. Include example paths
in the file contents to protect them too. Test on separate files. The
paired exporter starts with the Latin profile and can retain more
single characters using [the options below](#keeping-more-single-characters).

## Keeping more single characters

The paired exporter and Thor launcher accept `--keep-characters`.
The default `none` keeps the standard Latin selection. `common` adds
Arabic and Devanagari letters and marks, up to 1,024 Han characters
in ascending source ID order, and learned two-byte prefixes of Han
characters. Lower IDs are a proxy for merge order, with no frequency
guarantee on your data. `all` keeps every available single Unicode
letter or mark. Both keep the merge inputs they need. Each mode can
still split numbers, punctuation, emoji, or words into several pieces.

| Passage | Original | none | common | all |
|---|---:|---:|---:|---:|
| Chinese | 288 | 1,493 | 607 | 547 |
| Arabic | 418 | 2,521 | 1,394 | 1,394 |
| Hindi | 705 | 4,248 | 1,669 | 1,669 |
| Korean | 372 | 1,873 | 1,865 | 774 |
| Thai | 340 | 3,979 | 3,979 | 1,353 |
| Japanese | 347 | 1,878 | 1,478 | 666 |
| English | 333 | 333 | 333 | 333 |
| Spanish | 383 | 383 | 383 | 383 |

Using the same pinned model, the three exports have 142,741, 144,237
and 150,943 tokenizer entries respectively, plus the reserved mask.
The 98,304 draft candidates mapped back to the same original IDs in
all three. All 13 documents in the [preview](../CLI.md#compare-character-coverage-and-calibrate-by-token-id)
round-tripped. A shorter prompt can leave more context for the answer.
On [ten matched chat prompts](quality.md#does-keeping-single-characters-help),
`common` scored 3/10, the standard Latin export 2/10 and the full model
9/10. Check generation separately, especially for exact filenames.

## Why does expert pruning target only four language samples?

The four samples come from the calibration trace bundled with the Thor
launcher. The vocabulary filter and the router use different inputs.

**Vocabulary selection** checks each token in the entire source vocabulary.
The [Latin profile](../vocabulary.py) keeps tokens whose characters all
fall in U+0000–024F, U+0300–036F or U+2000–206F, or have `LATIN` in
their Unicode name. Added and special tokens, available fallback bytes
and required merge inputs also survive. For instance, `café` qualifies
in any language. The stricter `--profile ascii` in `shrink.py` excludes
the accented character by default. The paired exporter uses Latin as its starting point.

**Expert selection** uses observations from the original router. The
[Thor launcher's calibration](../CLI.md#what-each-switch-costs) counts
Han in the Chinese document, Greek in the Greek document, Cyrillic in
the Russian document, and kana or Han in the Japanese document. These
contribute 242, 601, 342 and 305 positions respectively. The other
positions, including those in English, Spanish, code and math, supply
the comparison group.

The exporter removed **311 of 10,240** routed experts. For each of those
experts, more than 80% of its observed selections came from the four groups.
Ties and unobserved experts stayed. At 100% all experts stay and the
vocabulary still shrinks. Experts can serve several languages and tasks.
Removing a token gives no direct evidence that a particular expert is
safe to remove.

The [Arabic and Hindi graph samples](routing.md#arabic-and-hindi) let
you inspect those scripts separately. Adding a sample to a viewer leaves
the calibration trace unchanged. To investigate a different selection,
[trace the excluded token IDs](routing.md#trace-exactly-the-tokens-a-profile-would-remove)
on representative documents with the original model. A different cutoff
can reuse the same trace. To include more scripts in the calibration,
capture a new trace and check the resulting model on held-out tasks.

## Which tokens disappeared?

The tokenizer went from **248,077 to 142,741 entries**. The export
removed **105,336**. The weight tables went from 248,320 to 142,742
rows because the original includes padding and the paired export keeps
one extra row for the draft mask.

Each row counts distinct source IDs whose individual decoding contains
a letter or mark in the named group. The last column counts those IDs
that survived the export. For example, the 8,799 Arabic-script IDs
include pieces that Persian and Urdu can also use. An ID containing both
Han and hiragana counts in both rows, so the rows cannot be summed.
Standalone byte fragments can still combine to represent these scripts.

| Script or character group | Original IDs | Retained IDs |
|---|---:|---:|
| Latin | 138,213 | 138,208 |
| Han ideographs (CJK) | 55,328 | 0 |
| Cyrillic | 18,580 | 0 |
| Arabic | 8,799 | 0 |
| Hangul | 6,807 | 0 |
| Thai | 5,737 | 0 |
| Hiragana | 3,815 | 0 |
| Katakana | 1,696 | 0 |
| Greek | 1,543 | 0 |
| Devanagari (including Hindi) | 956 | 0 |
| Bengali | 531 | 0 |
| Hebrew | 520 | 0 |
| Katakana-Hiragana prolonged sound mark | 465 | 0 |
| Tamil | 268 | 0 |
| Malayalam | 205 | 0 |
| Telugu | 188 | 0 |
| Georgian | 186 | 0 |
| Kannada | 144 | 0 |
| Myanmar | 144 | 0 |
| Gujarati | 116 | 0 |
| Armenian | 87 | 0 |
| Khmer | 78 | 0 |
| Sinhala | 77 | 0 |
| Odia (Unicode name prefix `ORIYA`) | 75 | 0 |
| Gurmukhi | 65 | 0 |
| Thaana | 42 | 0 |
| Lao | 37 | 0 |
| Fullwidth Latin letters | 32 | 32 |
| Ethiopic | 25 | 0 |
| Halfwidth katakana | 21 | 0 |
| Ideographic iteration mark | 16 | 0 |
| Tibetan | 9 | 0 |

The counts use the first word of each letter or mark's Unicode name
(Unicode 16.0). This groups fullwidth letters separately. Five IDs in
the Latin row also contain a byte-order mark, an ideographic full stop
or an incomplete UTF-8 sequence. The whole token must qualify. The table
omits miscellaneous symbols and marks such as variation selectors.

## Reproduce the counts

Run from the repository root with `q` set to the [original Qwen4
snapshot](../CLI.md#use-exuo-directly). Set `bundle` to the paired export
directory. This reads the two tokenizers and the saved ID map on CPU.

```sh
bundle="$HOME/.cache/vllmqwen/qwen4-exuo"
python - "$q" "$bundle/target" <<'PY'
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from tokenizers import Tokenizer

source, target = map(Path, sys.argv[1:])
original = Tokenizer.from_file(str(source / "tokenizer-compat/tokenizer.json"))
compact = Tokenizer.from_file(str(target / "tokenizer.json"))
mapping = json.loads((target / "decn.json").read_text())["old_to_new"]
print("Tokenizer entries", original.get_vocab_size(), compact.get_vocab_size())
total, kept = Counter(), Counter()
for i in range(original.get_vocab_size()):
    piece = original.decode([i], skip_special_tokens=True)
    groups = {unicodedata.name(c, "").split(" ")[0] for c in piece
              if unicodedata.category(c)[0] in "LM"}
    total.update(groups)
    if mapping[i] >= 0:
        kept.update(groups)
for group, count in total.most_common():
    print(group, count, kept[group])

def size(tok, text):
    ids = tok.encode(text, add_special_tokens=False).ids
    assert tok.decode(ids) == text
    return len(ids)

for lang in ("en", "es", "zh", "el", "ru", "ar", "hi"):
    text = Path(f"examples/routes/{lang}.txt").read_bytes().decode("utf-8")
    print(lang, size(original, text), size(compact, text))
for text in ("中", "你好", "苹果", "北京欢迎你", "请用阿拉伯数字回答：七加八等于几？",
             'message = "hello"', 'message = "你好"', "# 读取配置文件",
             "docs/指南.md", '配置 = "默认"'):
    print(text, size(original, text), size(compact, text))
PY
```
