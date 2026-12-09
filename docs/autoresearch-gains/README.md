# Autoresearch gains by commit

![Autoresearch gains by commit](gains.png)

Open [index.html](index.html) in a browser for hover tooltips, keyboard navigation, dark mode, and a table view under each chart.

The charts cover the abliterated `DeepSeek-V4.1-Flash-1017` **Mix-128G** GGUF on Gargantua (4× RTX 3090), from the port at `669b896` (Dec 2, 2026) to `66ac478` (Dec 8, 2026). Earlier commits in this repository belong to the DGX Station campaign and are not shown.

| Chart | Source | Fixture |
| --- | --- | --- |
| C=1 decode | `results/latest.md` at each commit | 96-token Fibonacci prompt (Cycles 9B–20), then the matched short-code prompt (Cycle 21 on) |
| Cold prefill | `results/latest.md` at each commit | Cold 16K and 131K retrieval prompts, plain server |
| Real agent prompts | `evals/agent_coding/results.md` (controlled 22K sweep), `evals/agent_coding/runs/2026-12-08-h2h-c1-c8-maya-p8-vs-ds-66ac478.json` | Warm 22K Pi session cuts, 384 output tokens, C=1/4/6/8 |
| Agent coding suite | `evals/agent_coding/results.md` | 9 Pi tasks, 215 hidden tests, wall-clock minutes |

The data and callouts live in the `DATA` object in `index.html`. To refresh `gains.png`, run:

```bash
google-chrome --headless=new --hide-scrollbars --window-size=760,2390 \
  --screenshot=docs/autoresearch-gains/gains.png "file://$PWD/docs/autoresearch-gains/index.html"
```
