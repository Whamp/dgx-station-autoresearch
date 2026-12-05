# Agent prompt

Each task runs as one coding-agent session with this prompt. `{task_dir}` is the task's own copy made by `prepare.py`, and `{python}` is the Python that `prepare.py` set up with pytest.

```text
You are doing a small coding task. Work only inside the directory {task_dir}. Do not read, search or change anything outside it.

1. Read {task_dir}/TASK.md and the existing code and tests in that directory.
2. Implement the task. Follow the full specification in TASK.md, not just the visible tests. Additional hidden tests will check every rule in TASK.md.
3. Run the tests with: cd {task_dir} && {python} -m pytest -q
4. Add tests of your own for the edge cases in TASK.md if that helps you, then make sure all tests pass.

When you are done, reply with a two-sentence summary of what you changed.
```
