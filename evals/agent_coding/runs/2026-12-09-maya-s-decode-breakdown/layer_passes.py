#!/usr/bin/env python3
"""Per routed-MoE layer pass timing from an Nsight Systems SQLite export.

For every Maya-S decode MoE call on a GPU (VRAM pass gate/up kernel with cold mode 1), the
script pairs the main-stream kernels with the stage-stream copy and reports:
  vram_us   : VRAM-resident pass (w13<1> start to w2<1> end)
  copy_us   : stage_iq3_decode_copy duration (0 when the step copied nothing)
  exposed_us: gap between the end of w2<1> and the start of w13<2> (waiting on the copy)
  cold_us   : cold pass (w13<2> start to w2<2> end)
  layer_us  : from the previous layer's w2<2> end to this w2<2> end (whole layer pass)
Usage: layer_passes.py REPORT.sqlite
"""
import collections, json, re, sqlite3, statistics, sys

con = sqlite3.connect(sys.argv[1])
S = dict(con.execute("SELECT id, value FROM StringIds"))
rows = con.execute("SELECT deviceId, streamId, start, end, demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start").fetchall()
def kind(n):
    if "gguf_moe_w13_iq1_2row_kernel" in n: return "w13_" + re.search(r"\(int\)(\d)>", n).group(1)
    if "gguf_moe_w2_decode_iq_2row_kernel" in n: return "w2_" + re.search(r"\(int\)(\d)>", n).group(1)
    if "stage_iq3_decode_copy" in n: return "copy"
    if "stage_iq3_decode_plan" in n: return "plan"
    return None
by = collections.defaultdict(list)
for d, s, a, b, nid in rows:
    k = kind(S.get(nid, ""))
    if k: by[d].append((a, b, k))
out = {}
for d, ev in sorted(by.items()):
    passes = []; cur = None; copies = [e for e in ev if e[2] == "copy"]; ci = 0; prev_end = None
    for a, b, k in ev:
        if k == "w13_1": cur = {"w13_1": (a, b)}
        elif cur is not None and k in ("w2_1", "w13_2", "w2_2"):
            cur[k] = (a, b)
            if k == "w2_2":
                while ci < len(copies) and copies[ci][1] < cur["w13_1"][0] - 2e6: ci += 1
                cp = next((c for c in copies[ci:ci + 3] if c[0] <= cur["w13_2"][0] + 1e3), None)
                p = {"vram_us": (cur["w2_1"][1] - cur["w13_1"][0]) / 1e3,
                     "w13_us": (cur["w13_1"][1] - cur["w13_1"][0]) / 1e3,
                     "w2_us": (cur["w2_1"][1] - cur["w2_1"][0]) / 1e3,
                     "exposed_us": max(0.0, (cur["w13_2"][0] - cur["w2_1"][1]) / 1e3),
                     "cold_us": (cur["w2_2"][1] - cur["w13_2"][0]) / 1e3,
                     "copy_us": (cp[1] - cp[0]) / 1e3 if cp else 0.0}
                if prev_end is not None and cur["w2_2"][1] - prev_end < 5e6:
                    p["layer_us"] = (cur["w2_2"][1] - prev_end) / 1e3
                prev_end = cur["w2_2"][1]
                passes.append(p); cur = None
    if not passes: continue
    def st(key, sel=lambda p: True):
        v = [p[key] for p in passes if key in p and sel(p)]
        return {"n": len(v), "mean": round(statistics.mean(v), 1), "median": round(statistics.median(v), 1)} if v else None
    copied = lambda p: p["copy_us"] > 60
    out[str(d)] = {"passes": len(passes), "share_with_copy": round(sum(map(copied, passes)) / len(passes), 3),
                   "vram_us": st("vram_us"), "w13_us": st("w13_us"), "w2_us": st("w2_us"),
                   "copy_us_when_copied": st("copy_us", copied), "exposed_us": st("exposed_us"),
                   "exposed_us_when_copied": st("exposed_us", copied), "cold_us": st("cold_us"),
                   "cold_us_when_copied": st("cold_us", copied), "layer_us": st("layer_us"),
                   "layer_us_no_copy": st("layer_us", lambda p: not copied(p)),
                   "layer_us_with_copy": st("layer_us", copied)}
print(json.dumps(out, indent=1))
