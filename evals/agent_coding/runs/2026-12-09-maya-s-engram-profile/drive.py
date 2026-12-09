#!/usr/bin/env python3
"""Engram profiling driver: one phase per call so each fits a 300 s cycle.

Phases:
  cold22k   real-Pi cron_next cut (~22K tokens), salted system text so no KV prefix hits
  cold131k  131K ledger retrieval prompt, salted
  decode1   C=1 short code prompt, 128 output tokens, twice
  decode8   C=8 counting prompts, 96 output tokens each
Each phase prints one JSON line per request and records the server-log line range so
DS_PROFILE_* lines can be attributed to it.
"""
import argparse, concurrent.futures, json, sys, time, urllib.request
from pathlib import Path

CUTS = Path("/home/will/tmp/agent-coding/replay/cuts")
P131 = Path("/home/will/tmp/neon-regimen/results/cycle20-evidence/final-131k-rolling-api/retrieval-131072-input.txt")
LEDGER_Q = "\nFirst state the number, then explain in one paragraph how to verify entries in this inventory ledger."


def send(url, body, timeout=285):
    body = dict(body)
    body.update(stream=True, temperature=0.0)
    req = urllib.request.Request(f"{url}/v1/responses", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
    t0 = time.monotonic(); first = last = None; usage = {}; status = None; text = []; n = 0
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            p = line[5:].strip()
            if p == "[DONE]":
                break
            try:
                ev = json.loads(p)
            except json.JSONDecodeError:
                continue
            t = ev.get("type", "")
            if t.endswith(".delta") and ev.get("delta"):
                now = time.monotonic(); first = first or now; last = now; n += 1
                if t == "response.output_text.delta":
                    text.append(str(ev["delta"]))
            if t in ("response.completed", "response.incomplete"):
                resp = ev.get("response") or {}
                usage = resp.get("usage") or {}
                status = resp.get("status")
    end = time.monotonic()
    out = int(usage.get("output_tokens") or n)
    span = (last - first) if first and last and last > first else 0.0
    return {"status": status, "input": int(usage.get("input_tokens") or 0),
            "cached": int(((usage.get("input_tokens_details") or {}).get("cached_tokens")) or 0),
            "out": out, "ttft_ms": round(((first or end) - t0) * 1000, 1),
            "decode_tps": round((out - 1) / span, 2) if span > 0 and out > 1 else None,
            "e2e_s": round(end - t0, 3), "text_head": "".join(text)[:120]}


def short(prompt, n, effort="none"):
    return {"model": "current", "input": prompt, "max_output_tokens": n, "reasoning": {"effort": effort}}


def cut(name, n, salt):
    b = json.loads((CUTS / f"{name}.json").read_text())
    b["max_output_tokens"] = n
    b["instructions"] = f"Session {salt}."
    return b


def lines(log):
    try:
        with open(log, "rb") as f:
            return sum(1 for _ in f)
    except OSError:
        return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18106")
    ap.add_argument("--phase", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    salt = f"{a.label}-{int(time.time())}"
    l0 = lines(a.log)
    t0 = time.time()
    if a.phase == "cold22k":
        bodies = [cut("cron_next", 16, salt)]
    elif a.phase == "cold131k":
        bodies = [short(f"[{salt}]\n" + P131.read_text() + LEDGER_Q, 16)]
    elif a.phase == "decode1":
        bodies = None
        res = [send(a.url, short(f"Task {salt}-{i}: Write a clean Python function fib(n) that computes the nth Fibonacci number iteratively, then print fib(10).", 128)) for i in range(2)]
    elif a.phase == "decode8":
        bodies = [short(f"Stream {salt}-{k}: Starting from {31 + k * 100}, count upward by 1 for 100 integers as a comma-separated list.", 96) for k in range(8)]
    else:
        raise SystemExit(f"unknown phase {a.phase}")
    if bodies is not None:
        with concurrent.futures.ThreadPoolExecutor(len(bodies)) as ex:
            res = list(ex.map(lambda b: send(a.url, b), bodies))
    time.sleep(1.0)
    rec = {"label": a.label, "phase": a.phase, "at": t0, "wall_s": round(time.time() - t0, 2),
           "log_lines": [l0, lines(a.log)], "requests": res}
    print(json.dumps(rec), flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
