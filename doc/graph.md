# Expert routing atlas

Open [the interactive graph](expert-graph.html) in a browser. The HTML
works offline. It includes a real trace of the original Qwen4 NVFP4
checkpoint and overlays the [224-expert plan](experts.md). There are
10,240 selectable routed experts, of which 10,023 appeared at least once
across the 3,394 sampled positions. Shared experts always run separately
and do not appear in the graph.

[![Expert routing preview](graph-preview.png)](expert-graph.html)

### How to explore

1. Start at layer 26, expert 193. Its strongest sample was Chinese
   (232/242), with no hits on 295 English or 344 Spanish positions.
   The router also selected it on 22 positions outside Chinese.
2. Select layer 34, expert 62. These experts appeared together 211 times.
   The first expert was removed in the trial, the second survived.
3. Switch **Sample** to Chinese and **Peers** to Same layer to see
   which experts work together within a fixed script. Try Shared count
   to include infrequent pairs. The per-sample bar chart always shows
   all seven samples.
4. Use **Strongest preferences** to explore English, Spanish, Russian,
   Greek, Python or math. The map below it lets you select any expert.
   Unobserved cells have no evidence of use in this sample.

### What the data show

For each sample I ranked experts by the difference between the fraction
of its positions selecting the expert and the corresponding fraction
across all other samples pooled together. This gives a tentative
description of which inputs favor an expert.

| Sample | Layer | Expert | Positions selected | Other positions selected | Kept in trial |
|---|---:|---:|---:|---:|---|
| Chinese | 26 | 193 | 232/242 | 22/3,152 | No |
| English | 5 | 133 | 255/295 | 45/3,099 | Yes |
| Spanish | 26 | 204 | 343/344 | 9/3,050 | Yes |
| Russian | 34 | 47 | 342/342 | 12/3,052 | Yes |
| Greek | 35 | 252 | 601/601 | 22/2,793 | Yes |
| Python | 3 | 7 | 925/1,246 | 6/2,148 | Yes |
| Math | 1 | 161 | 307/324 | 10/3,070 | Yes |

One document per category gives weak evidence about generalization.
The five language documents cover the same six topics. They use a
script filter on individual decoded tokens. Python and math include
all positions, including whitespace, punctuation and digits. These
differences can explain apparent specialization. Probe other documents,
measure held-out selection rates and then ablate candidates to assess
how much each contributes to a task.

The graph uses **co-selection**. It draws up to eight neighbors with the
highest positive phi coefficients (at least three shared positions), or
the highest shared counts. For two experts selected on A and B of N
positions with C in common, phi is
`(N*C - A*B) / sqrt(A*B*(N-A)*(N-B))`. The graph excludes undefined
correlations from correlation ranking. The same-layer comparison has
competition for eight slots. Cross-layer pairs may simply respond to the
same input. Neither measure establishes a direct wire, redundancy, a
causal role or a training language fraction.

Counts vary across inference runs. In the [earlier sample](routing.md)
layer 26 expert 193 was used on 228/242 Han positions. I also saw 227 and
230 on repeats. The graph preserves the exact positions of a separate
run. [Repeating the original answer checks](../results/chat/q-repeat.json)
produced the same 14/16 and 7/8 exact scores, with one different wrong
answer. A single run should not drive permanent removal decisions.

### Capture a new trace

Start the [original vLLM server with route capture](routing.md#reproduce).
Then run the following command at the project root.

```sh
python expert_graph.py "$q" my-graph.html --pruning-map results/routes/qwen4-224.json
```

The overlay is optional. The model must have at most 256 experts per
layer, with a consistent top-k and a route for every layer and position.
Supply `--samples` to replace the [manifest](../examples/routes/samples.json).
Each row provides a display name, path relative to the manifest and a
script filter or null. Use small documents that fit the server context.
The generated HTML embeds token IDs, decoded pieces and routes. Treat
it like the original prompt text when deciding where to share it.
