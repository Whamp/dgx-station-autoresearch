#!/usr/bin/env python3
"""Build an external EAR@10 reference from real Pi sessions cut at fixed depths.

Each sample is one Pi session rendered as plain text, cut at a target depth,
and followed by a fixed instruction. DeepSeek's original weights (through
OpenRouter, pinned to the DeepSeek host) write 160 tokens after it, and each
position keeps its top-20 log probabilities. `ds-bench --ear10-external` then
teacher-forces those tokens through the engine and scores EAR@10.

Run it under the credential proxy, with only the standard library:

    agent-vault-run python3 -I evals/quant_quality/build_depth_reference.py \
        --out /mnt/models-2tb/quant-quality-data/layer1

The output holds private transcript text. Keep it out of Git.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys
import time
import urllib.request

ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "deepseek/deepseek-v4.1-flash-1017"
SETTINGS = {
    "temperature": 1,
    "top_p": 1,
    "max_tokens": 160,
    "logprobs": True,
    "top_logprobs": 20,
    "reasoning": {"enabled": False},
    "provider": {
        "order": ["deepseek"],
        "allow_fallbacks": False,
        "require_parameters": True,
    },
}
# Depth targets sit just under each bucket ceiling, leaving room for the scored tokens.
DEPTHS = {"8k": 7_000, "32k": 30_000, "128k": 120_000, "512k": 480_000}
ACCEPT = (0.90, 1.02)
SESSIONS_PER_PROJECT = 3
INSTRUCTION = (
    "\n\n---\nThe text above is a transcript of a coding-agent session, cut off at an "
    "arbitrary point. Write a detailed status report of at least 300 words: what the "
    "user asked for, what the agent has already found and changed, which decisions "
    "were made and why, and what the agent should do next."
)
SECRET_PATTERNS = [
    re.compile(p)
    for p in (
        r"sk-[A-Za-z0-9_-]{16,}",
        r"gh[pousr]_[A-Za-z0-9]{20,}",
        r"github_pat_[A-Za-z0-9_]{20,}",
        r"hf_[A-Za-z0-9]{20,}",
        r"xox[abpr]-[A-Za-z0-9-]{10,}",
        r"AKIA[0-9A-Z]{16}",
        r"AIza[0-9A-Za-z_-]{30,}",
        r"av_agt_[0-9a-f]{20,}",
        r"tskey-[A-Za-z0-9-]{10,}",
        r"(?i)bearer\s+[A-Za-z0-9._-]{20,}",
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----",
    )
]


def neutralize(text: str) -> str:
    """Remove secrets and spellings that the tokenizer would read as control tokens."""
    for pattern in SECRET_PATTERNS:
        text = pattern.sub("[REDACTED]", text)
    text = (
        text.replace("\uff5c", "|")
        .replace("<think>", "[think]")
        .replace("</think>", "[/think]")
    )
    return text


def render(path: pathlib.Path) -> str:
    """Render a Pi session as plain text in conversation order."""
    parts = []
    for line in path.open(encoding="utf-8"):
        row = json.loads(line)
        if row.get("type") != "message":
            continue
        message = row["message"]
        role = message.get("role")
        content = message.get("content")
        if role == "system":
            sections = message.get("sections") or {}
            body = "\n\n".join(str(v) for v in sections.values()) or str(content or "")
            parts.append(f"[system]\n{body}")
            continue
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        for item in content or []:
            kind = item.get("type")
            if kind == "text":
                label = {
                    "toolResult": f"tool result ({message.get('toolName', '')})"
                }.get(role, role)
                parts.append(f"[{label}]\n{item.get('text', '')}")
            elif kind == "thinking":
                parts.append(f"[assistant reasoning]\n{item.get('thinking', '')}")
            elif kind == "toolCall":
                args = json.dumps(item.get("arguments", {}), ensure_ascii=False)
                parts.append(f"[assistant tool call: {item.get('name', '')}]\n{args}")
            elif kind == "image":
                parts.append("[image omitted]")
    return neutralize("\n\n".join(parts))


def select_sessions(
    root: pathlib.Path, count: int, min_chars: int
) -> list[pathlib.Path]:
    """Pick sessions by a fixed hash order, at most a few per project, skipping forks."""
    candidates = [p for p in root.glob("*/*.jsonl") if p.stat().st_size >= min_chars]
    candidates.sort(key=lambda p: hashlib.sha256(p.name.encode()).hexdigest())
    chosen, per_project = [], {}
    for path in candidates:
        project = path.parent.name
        if per_project.get(project, 0) >= SESSIONS_PER_PROJECT:
            continue
        if len(render(path)) < min_chars:
            continue
        chosen.append(path)
        per_project[project] = per_project.get(project, 0) + 1
        if len(chosen) == count:
            break
    return chosen


def cut(text: str, chars: int) -> str:
    """Cut at the last line break before the character budget."""
    head = text[:chars]
    newline = head.rfind("\n")
    return head[: newline if newline > chars // 2 else chars]


def request(user: str) -> dict:
    body = json.dumps(
        {"model": MODEL, "messages": [{"role": "user", "content": user}], **SETTINGS}
    )
    req = urllib.request.Request(
        ENDPOINT,
        data=body.encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer placeholder",
        },
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=600) as response:
                data = json.load(response)
            if "choices" in data:
                return data
            print(f"provider error: {json.dumps(data)[:300]}", file=sys.stderr)
        except Exception as error:  # noqa: BLE001 - retried and reported
            print(f"request failed ({attempt + 1}/4): {error}", file=sys.stderr)
        time.sleep(5 * (attempt + 1))
    raise RuntimeError("OpenRouter request failed four times")


def position(entry: dict) -> dict:
    alternatives = entry.get("top_logprobs") or []
    return {
        "token": entry["token"],
        "bytes": entry.get("bytes") or list(entry["token"].encode()),
        "logprob": entry["logprob"],
        "top": [
            {
                "token": a["token"],
                "bytes": a.get("bytes") or list(a["token"].encode()),
                "logprob": a["logprob"],
            }
            for a in alternatives
        ],
    }


def sample(
    path: pathlib.Path, text: str, depth: str, target: int, ratio: float
) -> tuple[dict, float]:
    """Cut, request, and recut until the provider's prompt count lands near the target."""
    for _ in range(4):
        chars = min(len(text), int(target * ratio))
        user = cut(text, chars) + INSTRUCTION
        data = request(user)
        prompt_tokens = data["usage"]["prompt_tokens"]
        ratio = len(user) / prompt_tokens
        entries = (data["choices"][0].get("logprobs") or {}).get("content") or []
        low, high = ACCEPT
        if low * target <= prompt_tokens <= high * target and len(entries) >= 128:
            return {
                "domain": f"{depth}-{path.stem[-8:]}",
                "user": user,
                "prompt_tokens": prompt_tokens,
                "response_id": data.get("id"),
                "finish_reason": data["choices"][0].get("finish_reason"),
                "session": f"{path.parent.name}/{path.name}",
                "depth_bucket": depth,
                "cut_chars": len(user) - len(INSTRUCTION),
                "cost_usd": data["usage"].get("cost"),
                "positions": [position(e) for e in entries],
            }, ratio
        print(
            f"{path.name} {depth}: {prompt_tokens} prompt tokens, {len(entries)} positions; retrying",
            file=sys.stderr,
        )
    raise RuntimeError(f"{path.name} {depth}: no acceptable cut after four tries")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--sessions",
        type=pathlib.Path,
        default=pathlib.Path.home() / ".pi/agent/sessions",
    )
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--count", type=int, default=13)
    parser.add_argument("--depths", default="8k,32k,128k")
    parser.add_argument(
        "--select-for",
        default="128k",
        help="choose sessions long enough for this depth, so every depth uses the same sessions",
    )
    parser.add_argument(
        "--list-only", action="store_true", help="print the selected sessions and stop"
    )
    args = parser.parse_args()
    depths = args.depths.split(",")
    deepest = max([DEPTHS[args.select_for]] + [DEPTHS[d] for d in depths])
    sessions = select_sessions(args.sessions, args.count, min_chars=int(deepest * 4.5))
    if len(sessions) < args.count:
        print(f"only {len(sessions)} sessions are long enough", file=sys.stderr)
    for path in sessions:
        print(f"{path.parent.name}/{path.name}")
    if args.list_only:
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    for depth in depths:
        samples, ratio, cost = [], 3.2, 0.0
        for path in sessions:
            item, ratio = sample(path, render(path), depth, DEPTHS[depth], ratio)
            cost += item["cost_usd"] or 0.0
            samples.append(item)
            print(
                f"{item['domain']}: {item['prompt_tokens']} prompt tokens, {len(item['positions'])} positions",
                file=sys.stderr,
            )
        reference = {
            "provider": "DeepSeek (via OpenRouter, provider pinned, no fallbacks)",
            "model": MODEL,
            "collected": time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()),
            "settings": {
                **SETTINGS,
                "instruction": INSTRUCTION,
                "depth_target_tokens": DEPTHS[depth],
            },
            "samples": samples,
        }
        out = args.out / f"depth-reference-{depth}-{stamp}.json"
        out.write_text(json.dumps(reference, ensure_ascii=False))
        print(f"wrote {out} ({len(samples)} samples, ${cost:.3f})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
