# Agent coding eval results

Newest first. Score is hidden tests passed. Wall time is from the start of an agent session to its final reply.

## 2026-12-05: one agent at a time (C=1), nine tasks

Same servers, GGUF, harness and sampling as the four-agent run below, plus the three harder tasks (`cron_next`, `json_patch`, `expr_eval`). Each engine ran the nine tasks one after another, so only one agent used the server at a time. Minutes are exact T3 run times, from the run's start to its completion.

- Native engine: the `8bb3242` release binary. It sorted tool-definition keys alphabetically, unlike DeepSeek's reference encoder; `0505ad5` fixed that after this run (about 0.1% of the prompt; see below).
- Project Maya 1.1.85: `maya-ds4-abl-512-p4`.

| Task | Native score | Native min | Native output tokens | Native tok/s | Maya score | Maya min | Maya output tokens | Maya tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ttl_lru` | 12/12 | 9.8 | 25,518 | 43.6 | 12/12 | 11.6 | 36,006 | 51.6 |
| `csv_fix` | 12/12 | 11.1 | 30,710 | 46.2 | 12/12 | 7.3 | 23,675 | 54.3 |
| `intervals` | 12/12 | 2.1 | 5,870 | 46.1 | 12/12 | 1.9 | 5,580 | 49.2 |
| `shop_pricing` | 10/10 | 9.6 | 26,861 | 46.8 | 10/10 | 4.9 | 15,544 | 52.8 |
| `wordfreq` | 8/8 | 7.1 | 19,561 | 45.9 | 8/8 | 4.5 | 14,526 | 53.3 |
| `semver` | 23/23 | 13.8 | 38,836 | 46.9 | 23/23 | 17.4 | 59,214 | 56.8 |
| `cron_next` | 47/47 | 12.6 | 37,658 | 49.7 | 47/47 | 47.3 | 159,717 | 56.3 |
| `json_patch` | 38/38 | 20.6 | 61,002 | 49.5 | 38/38 | 34.1 | 116,661 | 57.0 |
| `expr_eval` | 53/53 | 22.2 | 62,694 | 47.0 | 53/53 | 35.8 | 115,555 | 53.8 |
| **Total** | **215/215** | **108.8** | **308,710** | **47.3** | **215/215** | **164.8** | **546,478** | **55.3** |

"tok/s" is a task's output tokens divided by its minutes, so it includes prompt processing and tool time.

| Serving counters | Native | Maya |
| --- | ---: | ---: |
| Requests | 141 | 127 |
| Input tokens (cached) | 5.89M (94.4%) | 6.62M (97.8%) |
| Output tokens | 308,710 | 546,478 |
| Largest single output | 21,705 | 35,092 |
| Output tok/s per request, outputs over 3,000 tokens | 49.2 | 56.0 |

Both engines passed every hidden test again. At one agent, Maya generated about 14% faster per request (56.0 against 49.2 tok/s), with DSpark on for both. Our engine still finished the suite in 108.8 minutes against 164.8, because Maya's agents wrote 1.8× as many tokens, mostly on `cron_next`, `json_patch` and `expr_eval`. In the four-agent run the opposite happened: our engine's agents wrote 39% more. With one sampled run per task, a single long detour can change a task's tokens by two to four times, so the token difference is not attributed to either engine yet.

Notes:

- Maya's first `cron_next` session ended after 107 tokens: the model wrote tool-call tags as plain text and Pi ended the session. The table uses the retry.
- Maya's `expr_eval` agent ran a fuzz script that evaluated chained powers such as `4 ** 4 ** 4 ** 4` with Python's `eval`. It never finished, and Pi gives commands no time limit. The script was stopped after 215.8 minutes, and that time is removed from the task's minutes.
- Prompt check: a captured Pi request rendered by both engines differed by 22 of 21,150 tokens. Our engine sorted tool-definition keys (fixed in `0505ad5`), and it turns control-token text inside messages, such as a literal `<think>`, into control tokens, where Maya keeps it as text.
- Pi under T3 loads this repository's `AGENTS.md` into every agent's prompt (about 9,000 tokens), on both engines.

Raw per-request data: `runs/2026-12-05-c1-native-8bb3242.json` and `runs/2026-12-05-c1-maya-1.1.85.json`.

## 2026-12-05: native 4×3090 engine against Project Maya

Both servers ran Mix-128G (DeepSeek-V4.1-Flash-1017) on gargantua's four RTX 3090s, one at a time with nothing else on the GPUs. Harness: one T3 Code `pi` child per task at thinking `high`, default sampling (temperature 1.0). Schedule: four tasks started together (`ttl_lru`, `csv_fix`, `intervals`, `shop_pricing`), and `wordfreq` then `semver` started as earlier tasks finished, so at most four ran at once.

- Native engine: `ds serve --engine rig` at `8bb3242`, four 1M-token KV slots, DSpark on. Pi model `server60-ds/deepseek-ai/DeepSeek-V4.1-Flash-1017`.
- Project Maya 1.1.85: config `maya-ds4-abl-512-p4` (512K × 4, DSpark on), through the profile gateway. Pi model `maya/maya/DeepSeek-v4.1-flash-512k`.

| Task | Native score | Native min | Maya score | Maya min |
| --- | ---: | ---: | ---: | ---: |
| `ttl_lru` | 12/12 | 50.6 | 12/12 | 18.5 |
| `csv_fix` | 12/12 | 49.2 | 12/12 | 32.8 |
| `intervals` | 12/12 | 14.7 | 12/12 | 12.4 |
| `shop_pricing` | 10/10 | 32.6 | 10/10 | 35.0 |
| `wordfreq` | 8/8 | 13.2 | 8/8 | 15.0 |
| `semver` | 23/23 | 34.4 | 23/23 | 21.2 |
| **Total** | **77/77** | **62.5 wall** | **77/77** | **39.7 wall** |

| Serving counters | Native | Maya |
| --- | ---: | ---: |
| Requests | 96 | 72 |
| Input tokens (cached) | 3.78M (93.4%) | 2.40M (95.7%) |
| Output tokens | 222,817 | 160,578 |
| Largest single output | 19,906 | 17,448 |
| Output tok/s per request, outputs over 3,000 tokens | 21.6 | 21.3 |

Both engines passed every hidden test, so this suite did not separate them on quality: every task was solved by both. Per-request generation speed under four-agent load was the same. Maya finished 37% sooner because its agents made 25% fewer requests and generated 28% fewer tokens; most of the gap is `ttl_lru` (50.6 against 18.5 minutes). With one sampled run per task, that difference in agent behaviour is not attributable to either engine. The native counters include about one minute of work from two sessions that were cancelled and restarted to keep concurrency at four.

