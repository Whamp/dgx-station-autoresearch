# Agent coding eval results

Newest first. Score is hidden tests passed. Wall time is from the start of an agent session to its final reply.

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

