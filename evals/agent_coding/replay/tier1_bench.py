#!/usr/bin/env python3
"""Tier-1 fixed-budget real-Pi session cut replay benchmark (<300s).

Replays the 4 captured 22K-token Pi Responses requests (cron_next, expr_eval,
json_patch, semver) with streaming SSE and a fixed max_output_tokens cap across
C=1 (cold + warm), C=2 (warm), and C=4 (warm). Measures low-variance real-Pi
TTFT, decode TPS, aggregate TPS, and prefix-cache hit rate without live-agent
trajectory-length variance.

Usage:
  tier1_bench.py --url http://127.0.0.1:8002 [--max-output-tokens 1024] [--json out.json]
  tier1_bench.py --spawn ./target/release/ds [--port 18020] [--max-output-tokens 1024]
"""
import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

CUTS = ["cron_next", "expr_eval", "json_patch", "semver"]
DEFAULT_CUTS_DIR = Path("/home/will/tmp/agent-coding/replay/cuts")
GARGANTUA_GPUS = (
    "GPU-b7d91730-fe96-db79-403e-14436f8d5a4e,"
    "GPU-6cf42ade-786c-ff00-0b29-9a57c8bea017,"
    "GPU-ba35e12d-1d29-2ad5-6c00-c08697b8639d,"
    "GPU-4ac7d064-93e5-eca1-73b7-1062935863e8"
)


def load_cut(cuts_dir: Path, name: str, max_output_tokens: int, temperature: float, top_p: float) -> dict:
    body = json.loads((cuts_dir / f"{name}.json").read_text())
    body["stream"] = True
    body["max_output_tokens"] = max_output_tokens
    body["temperature"] = temperature
    body["top_p"] = top_p
    return body


def send_sse(url: str, body: dict, timeout: int = 180) -> dict:
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/responses",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    first_token_t = None
    usage = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            try:
                ev = json.loads(payload)
            except json.JSONDecodeError:
                continue
            ev_type = ev.get("type", "")
            if first_token_t is None and ev_type.endswith(".delta"):
                first_token_t = time.monotonic()
            if ev_type in ("response.completed", "response.incomplete"):
                usage = (ev.get("response") or {}).get("usage") or {}
    t_end = time.monotonic()
    total_s = t_end - t0
    ttft_s = (first_token_t - t0) if first_token_t is not None else total_s
    decode_s = max(t_end - (first_token_t or t0), 1e-6)
    in_tok = int(usage.get("input_tokens") or 0)
    cached_tok = int(((usage.get("input_tokens_details") or {}).get("cached_tokens")) or 0)
    out_tok = int(usage.get("output_tokens") or 0)
    return {
        "input_tokens": in_tok,
        "cached_tokens": cached_tok,
        "cache_pct": (100.0 * cached_tok / in_tok) if in_tok else 0.0,
        "output_tokens": out_tok,
        "ttft_ms": ttft_s * 1000.0,
        "total_s": total_s,
        "decode_s": decode_s,
        "decode_tps": (out_tok - 1) / decode_s if out_tok > 1 else out_tok / decode_s,
        "e2e_tps": out_tok / total_s if total_s > 0 else 0.0,
    }


def run_wave(url: str, cuts_dir: Path, label: str, names: list[str], max_tok: int, temp: float, top_p: float) -> dict:
    bodies = [load_cut(cuts_dir, n, max_tok, temp, top_p) for n in names]
    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(bodies)) as ex:
        futs = [ex.submit(send_sse, url, b) for b in bodies]
        res = [f.result() for f in futs]
    wall = time.monotonic() - t0
    tot_out = sum(r["output_tokens"] for r in res)
    tot_in = sum(r["input_tokens"] for r in res)
    tot_cached = sum(r["cached_tokens"] for r in res)
    mean_ttft = sum(r["ttft_ms"] for r in res) / len(res)
    mean_dec = sum(r["decode_tps"] for r in res) / len(res)
    mean_e2e = sum(r["e2e_tps"] for r in res) / len(res)
    agg_e2e = tot_out / wall if wall > 0 else 0.0
    cache_pct = (100.0 * tot_cached / tot_in) if tot_in else 0.0
    return {
        "label": label,
        "concurrency": len(names),
        "cuts": names,
        "wall_s": round(wall, 2),
        "output_tokens": tot_out,
        "input_tokens": tot_in,
        "cached_tokens": tot_cached,
        "cache_pct": round(cache_pct, 1),
        "mean_ttft_ms": round(mean_ttft, 1),
        "mean_decode_tps": round(mean_dec, 2),
        "mean_e2e_tps": round(mean_e2e, 2),
        "agg_e2e_tps": round(agg_e2e, 2),
        "per_cut": {n: r for n, r in zip(names, res)},
    }


def wait_health(url: str, proc: subprocess.Popen | None, timeout_s: int = 180) -> float:
    t0 = time.monotonic()
    for _ in range(timeout_s * 2):
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"ds serve exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"{url.rstrip('/')}/health", timeout=2) as r:
                if r.status == 200:
                    return time.monotonic() - t0
        except Exception:
            time.sleep(0.5)
    raise TimeoutError(f"server at {url} did not become healthy within {timeout_s}s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=None, help="Existing server URL (e.g. http://127.0.0.1:8002)")
    parser.add_argument("--spawn", default=None, help="Path to ds binary to launch and shut down cleanly")
    parser.add_argument("--port", type=int, default=18020, help="Port when using --spawn")
    parser.add_argument("--cuts-dir", type=Path, default=DEFAULT_CUTS_DIR)
    parser.add_argument("--max-output-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    if bool(args.url) == bool(args.spawn):
        sys.exit("specify exactly one of --url or --spawn")
    for c in CUTS:
        if not (args.cuts_dir / f"{c}.json").exists():
            sys.exit(f"missing Pi cut file: {args.cuts_dir / f'{c}.json'}")

    proc = None
    log_fp = None
    url = args.url or f"http://127.0.0.1:{args.port}"
    boot_s = 0.0
    if args.spawn:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = GARGANTUA_GPUS
        log_fp = open("/tmp/ds_tier1_bench.log", "w")
        proc = subprocess.Popen(
            [args.spawn, "serve", "--host", "127.0.0.1", "--port", str(args.port)],
            env=env, stdout=log_fp, stderr=subprocess.STDOUT,
        )

    t_all = time.monotonic()
    waves = []
    try:
        boot_s = wait_health(url, proc)
        if proc is not None:
            print(f"Boot ready in {boot_s:.1f}s", flush=True)

        # 1. Cold C=1 on semver (22K prompt cold prefill + decode)
        waves.append(run_wave(url, args.cuts_dir, "C1_cold_semver", ["semver"], args.max_output_tokens, args.temperature, args.top_p))
        # Prime the other 3 cuts with 16 tokens so warm C=1/C=2/C=4 measure true cached multi-turn speed
        for name in ["cron_next", "json_patch", "expr_eval"]:
            send_sse(url, load_cut(args.cuts_dir, name, 16, args.temperature, args.top_p))

        # 2. Warm C=1 across 2 diverse hard cuts
        waves.append(run_wave(url, args.cuts_dir, "C1_warm_cron", ["cron_next"], args.max_output_tokens, args.temperature, args.top_p))
        waves.append(run_wave(url, args.cuts_dir, "C1_warm_patch", ["json_patch"], args.max_output_tokens, args.temperature, args.top_p))

        # 3. Warm C=2 across all 4 cuts (2 pairs)
        waves.append(run_wave(url, args.cuts_dir, "C2_warm_pair1", ["cron_next", "json_patch"], args.max_output_tokens, args.temperature, args.top_p))
        waves.append(run_wave(url, args.cuts_dir, "C2_warm_pair2", ["expr_eval", "semver"], args.max_output_tokens, args.temperature, args.top_p))

        # 4. Warm C=4 across all 4 cuts concurrently
        waves.append(run_wave(url, args.cuts_dir, "C4_warm_all4", CUTS, args.max_output_tokens, args.temperature, args.top_p))
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=20)
        if log_fp is not None:
            log_fp.close()

    elapsed_s = time.monotonic() - t_all
    print("\n| Wave | C | Cuts | Cache % | Mean TTFT (ms) | Mean Decode TPS | Mean E2E TPS | Agg E2E TPS | Wall (s) |")
    print("| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for w in waves:
        print(
            f"| `{w['label']}` | {w['concurrency']} | {', '.join(w['cuts'])} | "
            f"{w['cache_pct']:5.1f}% | {w['mean_ttft_ms']:8.1f} | {w['mean_decode_tps']:6.2f} | "
            f"{w['mean_e2e_tps']:6.2f} | {w['agg_e2e_tps']:6.2f} | {w['wall_s']:5.2f} |"
        )
    c1_warm = [w["mean_decode_tps"] for w in waves if w["label"].startswith("C1_warm")]
    c2_warm = [w["mean_decode_tps"] for w in waves if w["label"].startswith("C2_warm")]
    c2_agg = [w["agg_e2e_tps"] for w in waves if w["label"].startswith("C2_warm")]
    c4_w = next(w for w in waves if w["label"] == "C4_warm_all4")
    summary = {
        "boot_s": round(boot_s, 2),
        "elapsed_s": round(elapsed_s, 2),
        "max_output_tokens": args.max_output_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "c1_warm_decode_tps": round(sum(c1_warm) / len(c1_warm), 2),
        "c2_warm_stream_decode_tps": round(sum(c2_warm) / len(c2_warm), 2),
        "c2_warm_agg_e2e_tps": round(sum(c2_agg) / len(c2_agg), 2),
        "c4_warm_stream_decode_tps": c4_w["mean_decode_tps"],
        "c4_warm_agg_e2e_tps": c4_w["agg_e2e_tps"],
        "waves": waves,
    }
    print(
        f"\nSummary (elapsed {elapsed_s:.1f}s): "
        f"C1 warm={summary['c1_warm_decode_tps']:.2f} tok/s | "
        f"C2 warm={summary['c2_warm_stream_decode_tps']:.2f} tok/s/stream ({summary['c2_warm_agg_e2e_tps']:.2f} agg) | "
        f"C4 warm={summary['c4_warm_stream_decode_tps']:.2f} tok/s/stream ({summary['c4_warm_agg_e2e_tps']:.2f} agg)"
    )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
