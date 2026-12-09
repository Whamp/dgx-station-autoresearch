#!/usr/bin/env python3
"""C=1..8 x context x drafter sweep for Maya-S, following the Cycle 21 matched regimen.

One phase per call so each call fits a 300 s cycle. Temperature 1.0, top_p 0.95,
unseeded. Results append to <out>/<config>.jsonl.

Depths (prompt tokens before decoding):
  short   ~40-token code prompts (Cycle 21 matched prompts), 96 out; reasoning 256 out
  count   ~35-token counting prompts, C=2/4/6/8, 96 out each (Cycle 21 C=2/C=4 workload)
  agent   ~22K-token real Pi sessions, 13 tools, reasoning high, warm prefix cache, 384 out
  long    cold 16K and 131K ledger prompts, 128 out, answer must be 47
"""
import argparse, concurrent.futures, json, re, statistics, sys, time, urllib.request
from pathlib import Path

CUTS = Path("/home/will/tmp/agent-coding/replay/cuts")
CUT_NAMES = ["cron_next", "json_patch", "expr_eval", "semver"]
FIX = Path("/home/will/tmp/neon-regimen/results")
P16 = FIX / "cycle8-evidence/final-k4/prefill16384-input.txt"
P131 = FIX / "cycle20-evidence/final-131k-rolling-api/retrieval-131072-input.txt"
LEDGER_Q = "\nFirst state the number, then explain in one paragraph how to verify entries in this inventory ledger."
TEMP, TOP_P = 1.0, 0.95


def metrics(url):
    with urllib.request.urlopen(f"{url}/metrics", timeout=10) as r:
        txt = r.read().decode()
    m = {}
    for name in ("routes", "vram_hits"):
        m[name] = sum(int(v) for v in re.findall(rf'^ds_gguf_expert_{name}_total{{gpu="\d"}} (\d+)', txt, re.M))
    for name in ("num_drafts", "num_draft_tokens", "num_accepted_tokens"):
        v = re.findall(rf'^vllm:spec_decode_{name}_total{{[^}}]*}} ([0-9.e+]+)', txt, re.M)
        m[name] = float(v[0]) if v else 0.0
    v = re.findall(r'^ds_host_ram_available_bytes{[^}]*} ([0-9.e+]+)', txt, re.M)
    m["host_ram_gib"] = round(float(v[0]) / 2**30, 1) if v else None
    return m


def send(url, body, timeout=290):
    body = dict(body)
    body.update(stream=True, temperature=TEMP, top_p=TOP_P)
    req = urllib.request.Request(f"{url}/v1/responses", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
    t0 = time.monotonic(); first = last = None; usage = {}; status = None; text = []; ndelta = 0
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
                now = time.monotonic()
                first = first or now
                last = now
                ndelta += 1
                if t == "response.output_text.delta":
                    text.append(str(ev["delta"]))
            if t in ("response.completed", "response.incomplete"):
                resp = ev.get("response") or {}
                usage = resp.get("usage") or {}
                status = resp.get("status")
    end = time.monotonic()
    out = int(usage.get("output_tokens") or ndelta)
    span = (last - first) if (first and last and last > first) else 0.0
    return {"t0": t0, "first": first, "last": last, "end": end, "status": status,
            "input": int(usage.get("input_tokens") or 0),
            "cached": int(((usage.get("input_tokens_details") or {}).get("cached_tokens")) or 0),
            "out": out,
            "reasoning_out": int(((usage.get("output_tokens_details") or {}).get("reasoning_tokens")) or 0),
            "ttft_ms": round(((first or end) - t0) * 1000, 1),
            "decode_tps": round((out - 1) / span, 2) if span > 0 and out > 1 else None,
            "e2e_s": round(end - t0, 3),
            "text_head": "".join(text)[:160]}


def wave(url, label, bodies, depth):
    m0 = metrics(url); t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(len(bodies)) as ex:
        res = list(ex.map(lambda b: send(url, b), bodies))
    wall = time.monotonic() - t0; m1 = metrics(url)
    d = {k: (m1[k] - m0[k]) for k in m0 if k != "host_ram_gib"}
    firsts = [r["first"] for r in res if r["first"]]; lasts = [r["last"] for r in res if r["last"]]
    span = (max(lasts) - min(firsts)) if firsts and lasts else 0
    out = sum(r["out"] for r in res)
    after_first = sum(max(r["out"] - 1, 0) for r in res)
    drafts, dtok, acc = d["num_drafts"], d["num_draft_tokens"], d["num_accepted_tokens"]
    per = [r["decode_tps"] for r in res if r["decode_tps"]]
    w = {"label": label, "c": len(bodies), "depth": depth, "wall_s": round(wall, 2), "out": out,
         "agg_decode_tps": round(after_first / span, 2) if span > 0 else None,
         "agg_e2e_tps": round(out / wall, 2),
         "per_stream_decode_median": round(statistics.median(per), 2) if per else None,
         "per_stream_decode_min": round(min(per), 2) if per else None,
         "ttft_ms": [r["ttft_ms"] for r in res],
         "cached_pct": round(100 * sum(r["cached"] for r in res) / max(sum(r["input"] for r in res), 1), 2),
         "input_tokens": [r["input"] for r in res],
         "out_tokens": [r["out"] for r in res],
         "status": [r["status"] for r in res],
         "dspark_verify_steps": drafts,
         "dspark_draft_tokens": dtok,
         "dspark_accepted": acc,
         "dspark_accept_rate": round(acc / dtok, 3) if dtok else None,
         "tokens_per_verify_step": round(1 + acc / drafts, 2) if drafts else None,
         "drafted_share_of_output": round((drafts + acc) / out, 3) if out and drafts else 0.0,
         "vram_hit_pct": round(100 * d["vram_hits"] / d["routes"], 2) if d["routes"] else None,
         "host_ram_gib_after": m1["host_ram_gib"],
         "streams": [{k: v for k, v in r.items() if k not in ("t0", "first", "last", "end")} for r in res]}
    print(json.dumps({k: w[k] for k in ("label", "c", "agg_decode_tps", "agg_e2e_tps", "per_stream_decode_median",
                                       "ttft_ms", "cached_pct", "out_tokens", "tokens_per_verify_step",
                                       "drafted_share_of_output", "vram_hit_pct")}), flush=True)
    return w


def short_body(prompt, n, effort="none"):
    return {"model": "current", "input": prompt, "max_output_tokens": n, "reasoning": {"effort": effort}}


def cut_body(name, n):
    b = json.loads((CUTS / f"{name}.json").read_text())
    b["max_output_tokens"] = n
    return b


def phase(url, name, salt):
    W = []
    if name == "short":
        send(url, short_body("Say OK.", 8))
        for i in range(3):
            W.append(wave(url, f"C1_fib96_{i}", [short_body(
                f"Task {salt}-{i}: Write a clean Python function fib(n) that computes the nth Fibonacci number iteratively, then print fib(10).", 96)], "short"))
        W.append(wave(url, "C1_reason256", [short_body(
            f"Run {salt}: Implement a thread-safe LRU cache with TTL expiration in Python with type hints and brief usage.", 256, "high")], "short"))
        for c in (2, 4, 6, 8):
            if c > MAX_SEQS:
                continue
            W.append(wave(url, f"C{c}_count96", [short_body(
                f"Stream {salt}-c{c}-{k}: Starting from {31 + k * 100}, count upward by 1 for 100 integers as a comma-separated list.", 96)
                for k in range(c)], "short"))
    elif name == "prime":
        for n in CUT_NAMES:
            W.append(wave(url, f"C1_cold22k_{n}", [cut_body(n, 64)], "agent_cold"))
    elif name == "agent1":
        for i, n in enumerate(CUT_NAMES[:3]):
            W.append(wave(url, f"C1_agent384_{n}", [cut_body(n, 384)], "agent"))
    elif name.startswith("agentc"):
        rep = name[len("agentc"):]
        for c in (2, 4, 6, 8):
            if c > MAX_SEQS:
                continue
            W.append(wave(url, f"C{c}_agent384_r{rep}", [cut_body(CUT_NAMES[k % 4], 384) for k in range(c)], "agent"))
    elif name == "long16k":
        W.append(wave(url, "C1_cold16k_gen128", [short_body(f"[{salt}-16k]\n" + P16.read_text() + LEDGER_Q, 128)], "long16k"))
    elif name == "long131k":
        W.append(wave(url, "C1_cold131k_gen128", [short_body(f"[{salt}-131k]\n" + P131.read_text() + LEDGER_Q, 128)], "long131k"))
    else:
        raise SystemExit(f"unknown phase {name}")
    return W


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8002")
    ap.add_argument("--config", required=True)
    ap.add_argument("--phase", required=True)
    ap.add_argument("--max-seqs", type=int, default=8)
    ap.add_argument("--out", default="/home/will/tmp/c-sweep/results")
    a = ap.parse_args()
    MAX_SEQS = a.max_seqs
    salt = f"{a.config}-{int(time.time())}"
    waves = phase(a.url, a.phase, salt)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    with open(Path(a.out) / f"{a.config}.jsonl", "a") as f:
        for w in waves:
            w.update(config=a.config, phase=a.phase, at=time.strftime("%Y-%m-%dT%H:%M:%S"))
            f.write(json.dumps(w) + "\n")
