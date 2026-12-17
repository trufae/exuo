# Which experts respond to a script?

I ran six short matched passages on the original Qwen4-35B-A3B NVFP4
checkpoint on Thor. The input domains were computing, arithmetic, science,
programming, travel and customer service. Each prompt included the full
document. I filtered **positions after routing**, keeping tokens whose
individual decoded strings contained at least one Han character in Chinese
or Latin letter in English and Spanish. The resulting samples have 242 and
639 positions respectively, representing 208 and 420 distinct source IDs.

| Layer | Expert | Han positions | Distinct Han IDs | Latin positions | Distinct Latin IDs |
|---:|---:|---:|---:|---:|---:|
| 26 | 193 | 228 | 196 | 0 | 0 |
| 30 | 219 | 227 | 195 | 0 | 0 |
| 14 | 227 | 235 | 203 | 43 | 37 |
| 34 | 62 | 209 | 182 | 0 | 0 |
| 0 | 18 | 202 | 175 | 2 | 2 |

These are the largest differences in selection probability in this sample.
Each token selects eight experts per layer. Of 10,240 routed experts,
6,004 appeared for Han, 7,137 for Latin and 5,182 for both. The most
Han-associated expert also appeared on 22 positions in a longer code,
documentation and Latin prose sample. Identical IDs can take different
routes in different contexts. A shared expert is outside these counts.

**A route is evidence of current use.** It contains no training example
count, gradient magnitude, or record of how the router changed during
training. Even an expert selected on every Chinese prompt could have
learned general skills from other languages. Training-time token and
routing logs would be needed to count historical exposure. Sampling
additional domains and checking answers after removal are essential.

## Reproduce

Use the original snapshot from [the README](../README.md#qwen4-on-thor)
and the pinned vLLM image. Leave prefix caching enabled for route capture.
The collector sends local token IDs to the loopback server. Match its model
and tokenizer to the supplied directory.

```sh
./serve-qwen4.sh --original "$q" --enable-return-routed-experts
# From a second terminal
python routes.py "$q" han.json --script han examples/routes/zh.txt
python routes.py "$q" latin.json --script latin examples/routes/en.txt examples/routes/es.txt
python compare_routes.py han.json latin.json > experts.csv
```

[Han](../results/routes/han.json) and [Latin](../results/routes/latin.json)
contain counts and distinct token counts indexed by zero-based layer and
expert. The comparison lists all experts ordered by the difference in
selection rates, in percentage points. Use `--ids file.json` for a JSON
array of original vocabulary IDs. With a script filter both conditions
must match. Omit both filters to count all prompt positions. The script
heuristic excludes standalone byte fragments, and Han is also used in
other languages. Counts cover only the observed samples.
The server must return one array of shape (prompt length, layers, top-k)
for a one-token completion. No generated tokens enter these counts.

## Arabic and Hindi

The [Arabic](../examples/routes/ar.txt) and [Hindi](../examples/routes/hi.txt)
documents cover the same six topics as the English sample. Use the original
server above to compare them.

```sh
python routes.py "$q" ar.json --script arabic examples/routes/ar.txt
python routes.py "$q" hi.json --script devanagari examples/routes/hi.txt
python compare_routes.py ar.json hi.json > ar-hi.csv
```

`--script hindi` is an alias for `--script devanagari`. The Arabic and
Devanagari filters look for letters or combining marks, including
vowel signs that form a token by themselves. Standalone punctuation,
digits and incomplete UTF-8 bytes do not count. A script can be shared
by several languages. For example, Marathi written in Devanagari also
matches the Hindi filter.

These are tokenizer counts for the Qwen4 snapshot in the README, before
any expert measurements. Both tokenizers decoded each document exactly.

| Document | Original tokens | Positions matching the script on the original | Latin export tokens |
|---|---:|---:|---:|
| Arabic | 418 | 384 | 2,521 |
| Hindi | 705 | 669 | 4,248 |

The Latin export had zero individually decodable matches in either
passage. To preserve the original tokenization of these specific texts
in a vocabulary-only export, preview the selection with
`python shrink.py "$q" --keep-text examples/routes/ar.txt examples/routes/hi.txt`.
This kept 837 extra entries including merge inputs. Other texts can still
use fallback bytes. For the paired export, try [retaining single
characters](languages.md#keeping-more-single-characters). An exact
removal list matches 389 Arabic-passage positions and 692 Hindi-passage
positions with the standard Latin export. Those numbers include
fragments that a decoded-script filter can miss. See
[calibration by token ID](../CLI.md#compare-character-coverage-and-calibrate-by-token-id)
to reproduce the split, including Korean and Thai.

## Trace exactly the tokens a profile would remove

```sh
python shrink.py "$q" --profile ascii --keep-chars examples/es-code.txt \
    --removed-ids-only > removed.json
python routes.py "$q" filtered.json --ids removed.json --script han examples/routes/zh.txt
python compare_routes.py filtered.json results/routes/latin.json > filtered.csv
```

This dry run excludes padding without token IDs. On the original Qwen4
tokenizer the example profile excluded 114,489 token IDs. Of those,
55,328 individually decoded to text containing at least one Han ideograph.
The Chinese prompt used 208 different such IDs over 242 positions, all
of them excluded by this profile. Neither of the English and Spanish
documents used an excluded ID. The per-expert counts above therefore also
describe the observed Han subset of the removed vocabulary. An unseen ID
has no observations. It would be incorrect to extrapolate from 208 IDs to
all 55,328.

## Exact ID calibration on Thor

On December 17, 2026 we collected the original model's top eight
experts at all 40 layers. The [expanded manifest](../examples/routes/extended.json)
adds Arabic, Hindi, Korean and Thai to the ten existing documents. An
unfiltered graph preserved every position. Replaying the same selections
against each removal list isolates how the classification changes the
pruning plan.

| Calibration | Matched / total positions | Cutoff | Experts removed | Held-out choices displaced |
|---|---:|---:|---:|---:|
| Original four script groups | 1,490 / 7,175 | 80% | 311 | 1,988 (0.553%) |
| Latin, exact removed IDs | 3,322 / 9,010 | 80% | 923 | 8,110 (2.255%) |
| Latin, exact removed IDs | 3,322 / 9,010 | 92% | 272 | 1,753 (0.487%) |
| Common characters, exact removed IDs | 3,051 / 9,010 | 80% | 421 | 3,609 (1.003%) |
| All single letters and marks, exact removed IDs | 2,796 / 9,010 | 80% | 151 | 1,057 (0.294%) |

The held-out document was the raw [engineering questions and answers](../examples/engineering.json)
file, with 1,124 original tokens and 359,680 routed choices. Counts
refer to selections in that unpruned model. Rerouting can affect later
layers. More positions in a group can raise its share of each expert's
selections even if the expert also matters for coding.

The 92% row illustrates a cutoff with exposure slightly below the bundled
trace's 80% result on this sample. We kept the original calibration for
serving. To repeat the experiment or load the saved traces, see
[the command-line guide](../CLI.md#compare-character-coverage-and-calibrate-by-token-id).
