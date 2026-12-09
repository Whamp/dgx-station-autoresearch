#!/usr/bin/env python3
"""Export recorded Pi agent sessions for the prompt-lookup simulator.

Each output line holds one session as a single Responses request with the whole
conversation (every assistant turn included, as Pi sent it back), plus the input-item
range of each assistant turn. The simulator in
`crates/ds-bench/src/bin/lookup_sim.rs` renders and tokenizes each prefix with the
engine's own template and tokenizer.

usage: lookup_sim_export.py BASE_REQUEST.json OUT.jsonl RUN_DIR [RUN_DIR ...]

BASE_REQUEST.json supplies the tools and reasoning settings (a replay cut such as
~/tmp/agent-coding/replay/cuts/cron_next.json). Each RUN_DIR holds a
`_sessions/<task>.jsonl` file per task.
"""

import json
import sys
from pathlib import Path


def text_of(content):
    if isinstance(content, str):
        return content
    return "".join(c.get("text", "") for c in content)


def reasoning_item(part):
    signature = part.get("thinkingSignature")
    if signature:
        item = json.loads(signature)
        if item.get("type") == "reasoning" and item.get("content"):
            return item
    return {
        "type": "reasoning",
        "content": [{"type": "reasoning_text", "text": part["thinking"]}],
    }


def assistant_items(message):
    items = []
    for part in message["content"]:
        if part["type"] == "thinking":
            items.append(reasoning_item(part))
        elif part["type"] == "text":
            items.append(
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": part["text"]}],
                }
            )
        elif part["type"] == "toolCall":
            call_id = part["id"].partition("|")[0]
            items.append(
                {
                    "type": "function_call",
                    "call_id": call_id,
                    "name": part["name"],
                    "arguments": json.dumps(part["arguments"]),
                }
            )
    return items


def export_session(path, base):
    rows = [json.loads(line) for line in path.open()]
    messages = [r["message"] for r in rows if r.get("type") == "message"]
    items, turn_starts, turn_ends = [], [], []
    for message in messages:
        role = message["role"]
        if role == "system":
            items.append({"role": "developer", "content": text_of(message["content"])})
        elif role == "user":
            items.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": text_of(message["content"])}
                    ],
                }
            )
        elif role == "assistant":
            turn_starts.append(len(items))
            items.extend(assistant_items(message))
            turn_ends.append(len(items))
        elif role == "toolResult":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": message["toolCallId"].partition("|")[0],
                    "output": text_of(message["content"]),
                }
            )
    request = {k: v for k, v in base.items() if k not in ("input", "prompt_cache_key")}
    request["input"] = items
    return {
        "run": path.parent.parent.name,
        "task": path.stem,
        "request": request,
        "turn_starts": turn_starts,
        "turn_ends": turn_ends,
    }


def main():
    base_path, out_path, *run_dirs = sys.argv[1:]
    base = json.loads(Path(base_path).read_text())
    count = 0
    with open(out_path, "w") as out:
        for run_dir in run_dirs:
            for path in sorted(Path(run_dir, "_sessions").glob("*.jsonl")):
                out.write(json.dumps(export_session(path, base)) + "\n")
                count += 1
    print(json.dumps({"sessions": count, "out": out_path}))


if __name__ == "__main__":
    main()
