#!/usr/bin/env python3
"""Summarize DS_PROFILE_ENGRAM / DS_PROFILE_PART / DS_PROFILE_STEP lines per driver phase."""
import json, re, statistics, sys
from collections import defaultdict
from pathlib import Path

d = Path(sys.argv[1])
log = (d / "server.log").read_text(errors="replace").splitlines()
recs = [json.loads(l) for l in (d / "drive.jsonl").read_text().splitlines() if l.strip()]
nv = []
for l in (d / "nvme.log").read_text().splitlines():
    f = l.split()
    if len(f) >= 19:
        nv.append((float(f[0]), int(f[1]), int(f[3]), int(f[18])))  # t, reads, sectors, Cached kB

def kv(line):
    out = {}
    for k, v in re.findall(r"(\w+)=([^\s]+)", line):
        if k in out:
            k = k + "_ms"
        out[k] = v
    return out

def nvme(t0, t1):
    a = [x for x in nv if t0 <= x[0] <= t1]
    if len(a) < 2:
        return None
    return {"reads": a[-1][1] - a[0][1], "MiB": round((a[-1][2] - a[0][2]) * 512 / 2**20, 1),
            "page_cache_GiB_start": round(a[0][3] / 2**20, 1), "page_cache_GiB_end": round(a[-1][3] / 2**20, 1)}

def q(xs):
    xs = sorted(xs)
    if not xs:
        return None
    return {"n": len(xs), "sum": round(sum(xs), 1), "mean": round(statistics.mean(xs), 2),
            "p50": round(xs[len(xs) // 2], 2), "max": round(xs[-1], 2), "min": round(xs[0], 2)}

out = []
for r in recs:
    a, b = r["log_lines"]
    seg = log[a:b]
    s = {"label": r["label"], "phase": r["phase"],
         "requests": [{k: x[k] for k in ("input", "cached", "out", "ttft_ms", "decode_tps", "e2e_s")} for x in r["requests"]],
         "nvme": nvme(r["at"], r["at"] + r["wall_s"])}
    eng = [kv(l) for l in seg if l.startswith("DS_PROFILE_ENGRAM ")]
    big = [e for e in eng if int(e["rows"]) >= 64]
    small = [e for e in eng if int(e["rows"]) < 64]
    for name, grp in (("prefill_jobs", big), ("small_jobs", small)):
        if not grp:
            continue
        g = {"segments_x_tables": len(grp),
             "rows_total": sum(int(e["rows"]) for e in grp),
             "gather_ms": q([float(e["gather_ms"]) for e in grp]),
             "hash_ms_single_thread": q([float(e["hash_ms"]) for e in grp]),
             "majflt": sum(int(e["majflt"]) for e in grp),
             "minflt": sum(int(e["minflt"]) for e in grp)}
        if name == "prefill_jobs":
            g["per_segment"] = [(int(e["epoch"]), int(e["seg"]), int(e["layer"]), float(e["start_ms"]), float(e["gather_ms"]), int(e["majflt"]), int(e["minflt"])) for e in grp]
        s[name] = g
    fin = [float(kv(l)["wait_ms"]) for l in seg if l.startswith("DS_PROFILE_ENGRAM_FINISH")]
    if fin:
        s["finish_wait_ms"] = q(fin)
    parts = [kv(l) for l in seg if l.startswith("DS_PROFILE_PART ")]
    if parts:
        st = defaultdict(list); lay = defaultdict(list); first = {}
        epoch_seg0 = set()
        for p in parts:
            gpu, sg, layer = int(p["gpu"]), int(p["seg"]), p["layer"]
            if layer == "stage":
                st[gpu].append((sg, float(p["total"]), float(p["engram_wait"])))
            else:
                L = int(layer)
                row = {k: float(v) for k, v in p.items() if k not in ("gpu", "seg", "layer")}
                row["layer"] = row.pop("layer_ms")
                lay[(gpu, L)].append((sg, row))
        s["stage_ms_per_segment"] = {g: {"first": v[0][1], "steady": q([t for _, t, _ in v[1:]]), "engram_wait": q([w for _, _, w in v])} for g, v in st.items()}
        per_layer = {}
        for (g, L), v in sorted(lay.items()):
            first_seg = [row for sg, row in v if sg == 0]
            steady = [row for sg, row in v if sg != 0]
            def avg(rows, key):
                return round(statistics.mean(r[key] for r in rows), 2) if rows else None
            keys = ["layer", "engram_wait", "engram_projection_in_dense", "dense_attn_norms_hc", "sparse_mla", "shared_ffn", "routed_moe", "indexer_score_topk_in_dense"]
            per_layer[f"gpu{g}/L{L}"] = {"first": {k: avg(first_seg, k) for k in keys}, "steady": {k: avg(steady, k) for k in keys}, "n": len(v)}
        s["per_layer"] = per_layer
    steps = [l for l in seg if l.startswith("DS_PROFILE_STEP")]
    if steps:
        s["profile_step"] = steps[:12]
    out.append(s)
json.dump(out, open(d / "summary.json", "w"), indent=1)
for s in out:
    s2 = dict(s); s2.pop("per_layer", None)
    for k in ("prefill_jobs",):
        if k in s2:
            s2[k] = {kk: vv for kk, vv in s2[k].items() if kk != "per_segment"}
    print(json.dumps(s2))
