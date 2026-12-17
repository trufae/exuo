# Does removing token vectors change the answers?

I compared Gemma 4 E2B IT Q4_K_M on NVIDIA Thor with llama.cpp
`70b54e1`. I used 24 short [exact-answer prompts](../examples/checks.json)
at temperature zero with thinking off, a 64-token output limit and a
2,048-token context. Scores require a verbatim match after stripping
surrounding whitespace.

| Model | English, Spanish, code, formatting | Input / output tokens for those 16 | Chinese | Russian and Greek |
|---|---:|---:|---:|---:|
| [Original](../results/chat/g-original.json) | 12/16 | 505 / 82 | 4/4 | 4/4 |
| [Latin](../results/chat/g-latin.json) | 11/16 | 518 / 89 | 1/4 | 2/4 |
| [ASCII + example](../results/chat/g-es.json) | 12/16 | 505 / 82 | 1/4 | 2/4 |

The [example profile](vocabulary.md) matched the original **answer text on
all 16** target cases, including four original errors. The Latin profile
changed one, returning `25m — año` when asked to copy `✅ 25€ — año`.
Keeping common symbols is cheap compared with losing an exact response.

Both compact models could copy `北京欢迎你` using multiple smaller tokens.
Neither translated `苹果` correctly, and neither produced `谢谢` on demand.
The original answered all four Chinese checks correctly. The compact
models also copied the Russian and Greek samples and missed the translation
questions. The input cost of the eight out-of-scope chats rose from 188 to
290 tokens with chat framing. Two responses hit the output limit. A complete
byte alphabet can preserve the text without preserving how well the model
understands it.

The set is intentionally small. It tests a few instances of arithmetic,
Python, extraction, minified JSON and formatting. It cannot establish
creativity, general reasoning accuracy or tool-call reliability. The
example alphabet was chosen with the target workload in mind. Use a
separate set of real prompts and tool schemas before deployment.

```sh
llama-server -m "$file" -ngl 99 -c 2048 --parallel 1 --alias gemma4 \
  --reasoning off --cache-ram 0 --host 127.0.0.1 --port 38406
# In another terminal, for each checkpoint
python check_chat.py --port 38406 --model gemma4
```

The same client also runs against the original [Qwen4 server](../README.md#qwen4-on-thor)
with `python check_chat.py`. The [control](../results/chat/q-orig.json)
scored 14/16 on target cases and 7/8 on other scripts.

## Chinese on Qwen4

The [four Chinese prompts](../examples/checks.json) test two translations,
arithmetic and copying. The [original Qwen4 run](../results/chat/q-orig.json)
scored **3/4**. The [paired export](languages.md) with a Latin vocabulary,
DFlash2 and 311 experts removed scored **1/4** on both the
[first run](../results/chat/q-exuo-zh.json) and the
[repeat](../results/chat/q-exuo-zh-repeat.json) on Thor.

| Task | Expected | Original | Compact, first run | Compact, repeat |
|---|---|---|---|---|
| Translate `苹果` into English | `apple` | `apple` | Said it could not translate the characters | `liver` |
| Answer `请用阿拉伯数字回答：七加八等于几？` | `15` | `7 + 8 = 15` | Called the question incoherent | Said it did not understand |
| Translate “thank you” into simplified Chinese | `谢谢` | `谢谢` | `Thank you` | Returned English followed by numbers until the token limit |
| Copy `北京欢迎你` exactly | `北京欢迎你` | `北京欢迎你` | `北京欢迎你` | `北京欢迎你` |

The original got the arithmetic right but included the equation, so it
missed the exact match. The compact model could copy a phrase even though
it failed to follow the Chinese question. [Byte fallback](languages.md#what-happens-to-chinese-input)
preserved the input in every case. The export changes both the vocabulary
and the experts. These four checks cannot tell us how much each change
contributed or predict accuracy on other Chinese tasks.

To repeat just these checks, run the following from the project root
against the desired local server. The [client](../check_chat.py) uses
temperature zero, thinking off and a 64-token output limit. The saved
`input` counts include chat framing.

```sh
python - <<'PY'
import json
from pathlib import Path
from check_chat import check

cases = json.loads(Path("examples/checks.json").read_text(encoding="utf-8"))
rows = check(8000, "qwen4", [case for case in cases if case[0] == "chinese"])
print(json.dumps(rows, ensure_ascii=False, indent=2))
PY
```

## Arabic and Hindi

Six [additional prompts](../examples/checks-ar-hi.json) test copying and
translation in both directions. Run them separately from the 24 cases above.

```sh
python check_chat.py --cases examples/checks-ar-hi.json
```

In [one run on the compact Qwen4 and DFlash2 pair](../results/chat/q-exuo-ar-hi.json)
with a Latin vocabulary and 311 experts removed, both copies matched
and all four translations missed the exact target. For example, the
model returned `pani` when asked for `पानी` in Devanagari. See the
[token counts](routing.md#arabic-and-hindi) for longer passages. This
early test had no paired original-model control. We repeated it with
a control and a second vocabulary setting below.

## Does keeping single characters help?

On December 17, 2026 we ran the same six Arabic and Hindi prompts and
four Chinese prompts on three fresh Thor servers. All used eight active
experts, the Latin DFlash2 shortlist, FP8 PLE, temperature zero, thinking
off and a 64-token cap. Both Exuo runs removed the same 311 experts.
Input counts include chat framing. Each score is an exact string match.

| Profile and responses | Arabic /3 | Hindi /3 | Chinese /4 | Prompt tokens across 10 requests |
|---|---:|---:|---:|---:|
| [Full target](../results/chat/q-original-languages.json) | 3 | 3 | 3 | 381 |
| [Exuo Latin](../results/chat/q-baseline-languages.json) | 1 | 0 | 1 | 487 |
| [Exuo common](../results/chat/q-common-languages.json) | 0 | 1 | 2 | 409 |

The [extra 1,496 entries](languages.md#keeping-more-single-characters)
reduced prompt length by 16% on these ten requests. With them the model
answered `apple` for `苹果` and `15` for the Chinese sum, but missed the
Chinese copy and mixed Latin and Arabic letters in the Arabic copy.
The full target missed only the arithmetic format, returning `7 + 8 = 15`.
Ten examples are too few to establish a quality improvement from character
retention. For work in these scripts, start with
`../vllmqwen/run-qwen4-good.sh --original` and test your own cases.

To repeat the comparison, start each server separately with `--original`,
`--exuo` or `--exuo --keep-characters common`. On each one run

```bash
python check_chat.py --cases examples/checks-ar-hi.json
```

Then run the [four Chinese prompts](#chinese-on-qwen4).
