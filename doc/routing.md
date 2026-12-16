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
