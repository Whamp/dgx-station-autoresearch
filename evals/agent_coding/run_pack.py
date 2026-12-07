#!/usr/bin/env python3
"""Run a stratified agent-coding pack (or full 9-task suite) via Pi at concurrency C.

Includes a non-invasive child watchdog that terminates runaway Python test/fuzz
grandchildren (>4 GiB RSS or >120s CPU/wall) so unconstrained fuzz scripts
(e.g. expr_eval chained exponentiation) cannot OOM-kill the inference server.

Usage:
  run_pack.py --pack c --label c2-packc-5d4f5ad --spawn ./target/release/ds [--concurrency 2]
  run_pack.py --pack c --label c2-packc-5d4f5ad --url http://127.0.0.1:8002
"""
import argparse
import concurrent.futures
import datetime
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
GARGANTUA_GPUS = (
    "GPU-b7d91730-fe96-db79-403e-14436f8d5a4e,"
    "GPU-6cf42ade-786c-ff00-0b29-9a57c8bea017,"
    "GPU-ba35e12d-1d29-2ad5-6c00-c08697b8639d,"
    "GPU-4ac7d064-93e5-eca1-73b7-1062935863e8"
)
DEFAULT_MODEL = "server60-ds/deepseek-ai/DeepSeek-V4.1-Flash-1017"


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
    raise TimeoutError(f"server at {url} not healthy after {timeout_s}s")


def descendant_pids(root_pid: int) -> list[int]:
    children: dict[int, list[int]] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
            rparen = stat.rfind(")")
            ppid = int(stat[rparen + 2:].split()[1])
            children.setdefault(ppid, []).append(int(entry.name))
        except Exception:
            continue
    out, stack = [], list(children.get(root_pid, []))
    while stack:
        pid = stack.pop()
        out.append(pid)
        stack.extend(children.get(pid, []))
    return out


def proc_info(pid: int) -> tuple[str, int]:
    try:
        comm = (Path("/proc") / str(pid) / "comm").read_text().strip()
        rss_kb = 0
        for line in (Path("/proc") / str(pid) / "status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                rss_kb = int(line.split()[1])
                break
        return comm, rss_kb
    except Exception:
        return "", 0


def watchdog_loop(
    active_pids: dict[int, str],
    lock: threading.Lock,
    stop_event: threading.Event,
    kills: list[dict],
    max_rss_mib: int = 4096,
    max_child_s: int = 120,
):
    first_seen: dict[int, float] = {}
    while not stop_event.wait(2.0):
        now = time.monotonic()
        with lock:
            roots = list(active_pids.items())
        live_children: set[int] = set()
        for root_pid, task in roots:
            for cpid in descendant_pids(root_pid):
                comm, rss_kb = proc_info(cpid)
                if not comm.startswith("python"):
                    continue
                live_children.add(cpid)
                t_start = first_seen.setdefault(cpid, now)
                rss_mib = rss_kb // 1024
                age_s = now - t_start
                if rss_mib > max_rss_mib or age_s > max_child_s:
                    reason = f"rss={rss_mib}MiB>{max_rss_mib}MiB" if rss_mib > max_rss_mib else f"age={age_s:.0f}s>{max_child_s}s"
                    try:
                        os.kill(cpid, signal.SIGKILL)
                        kills.append({"task": task, "pid": cpid, "comm": comm, "reason": reason})
                        print(f"[watchdog] killed runaway {comm} pid={cpid} in {task} ({reason})", flush=True)
                    except ProcessLookupError:
                        pass
        for stale in list(first_seen):
            if stale not in live_children:
                del first_seen[stale]


def parse_session_metrics(session_path: Path) -> dict:
    reqs = []
    tot_in = tot_cached = tot_out = largest = 0
    prev_ts = None
    if session_path.exists():
        for line in session_path.read_text().splitlines():
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            ts = obj.get("timestamp")
            ts_ms = None
            if isinstance(ts, str):
                try:
                    ts_ms = int(datetime.datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp() * 1000)
                except ValueError:
                    pass
            elif isinstance(ts, (int, float)):
                ts_ms = int(ts)
            if obj.get("type") == "message":
                msg = obj.get("message") or {}
                if msg.get("role") == "assistant":
                    u = msg.get("usage") or {}
                    in_tok = int(u.get("input") or 0) + int(u.get("cacheRead") or 0) + int(u.get("cacheWrite") or 0)
                    cached_tok = int(u.get("cacheRead") or 0)
                    out_tok = int(u.get("output") or 0)
                    if out_tok > 0 or in_tok > 0:
                        lat_ms = (ts_ms - prev_ts) if (ts_ms is not None and prev_ts is not None and ts_ms > prev_ts) else None
                        reqs.append({"end": ts_ms, "in": in_tok, "cached": cached_tok, "out": out_tok, "lat": lat_ms})
                        tot_in += in_tok
                        tot_cached += cached_tok
                        tot_out += out_tok
                        largest = max(largest, out_tok)
            if ts_ms is not None:
                prev_ts = ts_ms
    return {
        "requests": len(reqs),
        "inputTokens": tot_in,
        "cachedTokens": tot_cached,
        "outputTokens": tot_out,
        "largest": largest,
        "requestsDetail": reqs,
    }


def run_task(
    job: dict,
    sessions_dir: Path,
    model: str,
    thinking: str,
    active_pids: dict[int, str],
    lock: threading.Lock,
    timeout_s: int,
) -> dict:
    task = job["task"]
    session_file = sessions_dir / f"{task}.jsonl"
    log_file = sessions_dir / f"{task}.log"
    started_iso = datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")
    t0 = time.monotonic()
    print(f"[start] {task}", flush=True)
    cmd = [
        "pi", "-p",
        "--session", str(session_file),
        "--model", model,
        "--thinking", thinking,
        job["prompt"],
    ]
    with open(log_file, "w") as lf:
        proc = subprocess.Popen(cmd, cwd=job["dir"], stdout=lf, stderr=subprocess.STDOUT)
        with lock:
            active_pids[proc.pid] = task
        try:
            rc = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=15)
            rc = -9
        finally:
            with lock:
                active_pids.pop(proc.pid, None)
    elapsed_s = time.monotonic() - t0
    completed_iso = datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")
    metrics = parse_session_metrics(session_file)
    tps = metrics["outputTokens"] / elapsed_s if elapsed_s > 0 else 0.0
    cache_pct = (100.0 * metrics["cachedTokens"] / metrics["inputTokens"]) if metrics["inputTokens"] else 0.0
    print(
        f"[done]  {task:12s} rc={rc} min={elapsed_s/60:.2f} reqs={metrics['requests']} "
        f"out={metrics['outputTokens']} cache={cache_pct:.1f}% tps={tps:.1f}",
        flush=True,
    )
    return {
        "task": task,
        "rc": rc,
        "startedAt": started_iso,
        "completedAt": completed_iso,
        "minutes": round(elapsed_s / 60.0, 2),
        **metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", choices=["a", "b", "c", "fast4", "bundle9", "all"], default="c")
    parser.add_argument("--label", required=True, help="Run label (folder under ~/tmp/agent-coding/<label>)")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--thinking", default="high")
    parser.add_argument("--url", default=None, help="Existing server URL (e.g. http://127.0.0.1:8002)")
    parser.add_argument("--spawn", default=None, help="Path to ds binary to launch on port 8002")
    parser.add_argument("--port", type=int, default=8002)
    parser.add_argument("--task-timeout-min", type=int, default=45)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    if bool(args.url) == bool(args.spawn):
        sys.exit("specify exactly one of --url or --spawn")

    run_dir = Path.home() / "tmp" / "agent-coding" / args.label
    prep = subprocess.run(
        [sys.executable, str(HERE / "prepare.py"), str(run_dir), "--pack", args.pack],
        capture_output=True, text=True, check=True,
    )
    jobs = [json.loads(line) for line in prep.stdout.splitlines() if line.strip()]
    sessions_dir = run_dir / "_sessions"
    sessions_dir.mkdir(exist_ok=True)

    proc = None
    log_fp = None
    url = args.url or f"http://127.0.0.1:{args.port}"
    if args.spawn:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = GARGANTUA_GPUS
        log_fp = open(run_dir / "_ds_serve.log", "w")
        serve_cmd = [args.spawn, "serve", "--host", "127.0.0.1", "--port", str(args.port)]
        if args.concurrency > 4:
            serve_cmd.extend(["--max-num-seqs", str(min(8, args.concurrency))])
        proc = subprocess.Popen(
            serve_cmd,
            env=env, stdout=log_fp, stderr=subprocess.STDOUT,
        )

    active_pids: dict[int, str] = {}
    lock = threading.Lock()
    stop_event = threading.Event()
    kills: list[dict] = []
    wd = threading.Thread(target=watchdog_loop, args=(active_pids, lock, stop_event, kills), daemon=True)
    wd.start()

    task_results: dict[str, dict] = {}
    t_wall = time.monotonic()
    try:
        boot_s = wait_health(url, proc)
        if proc is not None:
            print(f"Boot ready on {url} in {boot_s:.1f}s", flush=True)
        t_wall = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futs = [
                ex.submit(
                    run_task, job, sessions_dir, args.model, args.thinking,
                    active_pids, lock, args.task_timeout_min * 60,
                )
                for job in jobs
            ]
            for f in concurrent.futures.as_completed(futs):
                r = f.result()
                task_results[r["task"]] = r
    finally:
        stop_event.set()
        wd.join(timeout=5)
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=20)
        if log_fp is not None:
            log_fp.close()

    wall_min = (time.monotonic() - t_wall) / 60.0
    score_json = run_dir / "scores.json"
    subprocess.run(
        [sys.executable, str(HERE / "score.py"), str(run_dir), "--json", str(score_json)],
        check=True,
    )
    scores = json.loads(score_json.read_text())

    ordered_tasks = {}
    tot_pass = tot_tests = tot_out = tot_in = tot_cached = tot_reqs = 0
    tot_task_min = 0.0
    print("\n| Task | Score | Min | Reqs | Out tok | Cache % | Tok/s |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for job in jobs:
        t = job["task"]
        r = task_results[t]
        sc = scores.get(t, {"passed": 0, "total": 0, "failed": ["missing"]})
        r["passed"] = sc["passed"]
        r["total"] = sc["total"]
        r["failed"] = sc["failed"]
        ordered_tasks[t] = r
        tot_pass += sc["passed"]
        tot_tests += sc["total"]
        tot_out += r["outputTokens"]
        tot_in += r["inputTokens"]
        tot_cached += r["cachedTokens"]
        tot_reqs += r["requests"]
        tot_task_min += r["minutes"]
        cache_pct = (100.0 * r["cachedTokens"] / r["inputTokens"]) if r["inputTokens"] else 0.0
        tps = r["outputTokens"] / (r["minutes"] * 60.0) if r["minutes"] > 0 else 0.0
        print(f"| `{t}` | {sc['passed']}/{sc['total']} | {r['minutes']:.1f} | {r['requests']} | {r['outputTokens']:,} | {cache_pct:.1f}% | {tps:.1f} |")

    tot_cache_pct = (100.0 * tot_cached / tot_in) if tot_in else 0.0
    mean_tps = tot_out / (tot_task_min * 60.0) if tot_task_min > 0 else 0.0
    agg_tps = tot_out / (wall_min * 60.0) if wall_min > 0 else 0.0
    print(f"| **Total** | **{tot_pass}/{tot_tests}** | **{wall_min:.1f} wall ({tot_task_min:.1f} task-min)** | **{tot_reqs}** | **{tot_out:,}** | **{tot_cache_pct:.1f}%** | **{mean_tps:.1f} ({agg_tps:.1f} agg)** |")

    out_payload = {
        "label": args.label,
        "pack": args.pack,
        "concurrency": args.concurrency,
        "model": args.model,
        "thinking": args.thinking,
        "wallMinutes": round(wall_min, 2),
        "taskMinutes": round(tot_task_min, 2),
        "passed": tot_pass,
        "total": tot_tests,
        "requests": tot_reqs,
        "inputTokens": tot_in,
        "cachedTokens": tot_cached,
        "outputTokens": tot_out,
        "watchdogKills": kills,
        "tasks": ordered_tasks,
    }
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out_payload, indent=2) + "\n")
        print(f"\nWrote {args.out_json}")


if __name__ == "__main__":
    main()
