# Agent coding eval

Nine small coding tasks that a coding agent (pi, OpenCode, or another harness) solves on its own, then hidden tests score. Use it to compare model servers, checkpoints or model changes on real agent work: multi-turn tool use, file edits and test runs, not single prompts.

| Task | Kind | Hidden tests |
| --- | --- | ---: |
| `ttl_lru` | Feature: LRU cache with expiry and an injected clock | 12 |
| `csv_fix` | Bug fix: CSV parser (quotes, CRLF, empty lines) | 12 |
| `intervals` | Feature: half-open interval merge, insert, subtract | 12 |
| `shop_pricing` | Multi-file feature: discount rules with `Decimal` rounding | 10 |
| `wordfreq` | CLI tool: word counts with flags, stdin and errors | 8 |
| `semver` | Spec work: SemVer 2.0.0 validation and precedence | 23 |
| `cron_next` | Harder spec work: next cron run time, day-field rules, shortcuts | 47 |
| `json_patch` | Harder spec work: RFC 6902 JSON Patch with JSON Pointer escapes | 38 |
| `expr_eval` | Harder parser: precedence, unary and `**` rules, exact error positions | 53 |

Each task folder in `tasks/` has `TASK.md`, starting code and a few visible tests. `hidden/` holds the scoring tests and `reference/` holds solutions that pass all of them. The last three tasks were added after the first comparison, where both servers solved all of the first six; they have many more edge cases. Keep agents away from `hidden/` and `reference/`: always run them in a folder outside this repository.

## Run

1. Make a fresh run folder. This copies the tasks, makes a Python with pytest, and prints each filled-in prompt from [prompt.md](prompt.md) as JSON:

   ```bash
   python3 evals/agent_coding/prepare.py ~/tmp/agent-coding/<label>
   ```

2. Start one agent session per task with its prompt. Keep the number of sessions running at once within the server's concurrency (four on the 4×3090 rig): start the remaining tasks as earlier ones finish. Use the same harness, thinking level and schedule for every server you compare. In T3 Code, use one `pi` child per task, for example model `server60-ds/deepseek-ai/DeepSeek-V4.1-Flash-1017` or `maya/maya/DeepSeek-v4.1-flash-512k` at thinking `high`. Outside T3:

   ```bash
   pi -p --no-session --model <provider/model> --thinking high "<prompt>"
   ```

3. Score the run. The agent folders are not changed:

   ```bash
   python3 evals/agent_coding/score.py ~/tmp/agent-coding/<label> --json results.json
   ```

Record the server, commit, checkpoint, harness, thinking level, concurrency schedule and per-task wall time with the score. One run per task is a small sample: sampling at temperature 1.0 varies, so repeat runs before you draw conclusions from a difference of one or two tasks.

After changing a task or its hidden tests, run `python3 evals/agent_coding/check_reference.py`. It must print full marks for every task.

## Results

See [results.md](results.md). Raw score files are in `runs/`.
