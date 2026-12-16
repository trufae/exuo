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
