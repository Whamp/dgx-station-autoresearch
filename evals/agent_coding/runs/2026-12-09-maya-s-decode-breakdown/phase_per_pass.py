#!/usr/bin/env python3
"""Kernel time per backbone layer pass and phase, per GPU, over all streams.

One layer pass = one launch of the routed-MoE VRAM gate/up kernel (cold mode 1) or of the
grouped VRAM gate kernel. Side-stream work (PCIe staging, shared FFN on the aux stream) is
included, so phases can overlap in time; compare against the measured layer time.
Usage: phase_per_pass.py REPORT.sqlite
"""
import collections, json, re, sqlite3, sys

PH = [
    ("moe_vram", r"gguf_moe_w13_iq1_2row_kernel<.*\(int\)1>|gguf_moe_w2_decode_iq_2row_kernel<.*\(int\)1>|gguf_grouped_iq_fast_kernel<.*, \(bool\)0>"),
    ("moe_cold", r"gguf_moe_w13_iq1_2row_kernel<.*\(int\)2>|gguf_moe_w2_decode_iq_2row_kernel<.*\(int\)2>|gguf_grouped_iq_fast_kernel<.*, \(bool\)1>|reduce_expert_routes|bucket_expert"),
    ("pcie_stage", r"stage_iq3|stage_cold"),
    ("router", r"gate_topk|moe_gate|bf16_gate_coop"),
    ("dense_q8", r"gguf_q8_0|gemvx|q8_0_tc"),
    ("attention", r"sparse_mla|mla_|attn|kv_norm|rope|gather_decode|compress|window"),
    ("indexer", r"indexer"),
    ("hc_norm", r"hc_|rmsnorm|swiglu|norm"),
    ("dspark", r"dspark|mxfp4|markov|draft"),
    ("head_sample", r"sample|argmax|logit|vocab"),
    ("engram", r"engram|wait_uva"),
]
C = [(p, re.compile(r)) for p, r in PH]
def phase(n):
    base = n
    for p, r in C:
        if r.search(base): return p
    return "other"

con = sqlite3.connect(sys.argv[1])
S = dict(con.execute("SELECT id, value FROM StringIds"))
ks = con.execute("SELECT deviceId, start, end, demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchall()
PASS = re.compile(r"gguf_moe_w13_iq1_2row_kernel<.*\(int\)1>|gguf_grouped_iq_fast_kernel<.*\(bool\)0, \(bool\)0>")
by = collections.defaultdict(lambda: collections.defaultdict(float)); passes = collections.Counter()
for d, a, b, n in ks:
    name = S.get(n, "")
    by[d][phase(name)] += b - a
    if PASS.search(name): passes[d] += 1
out = {}
for d in sorted(by):
    p = max(passes[d], 1)
    out[str(d)] = {"layer_passes": passes[d], "kernel_us_per_pass": {k: round(v / p / 1e3, 1) for k, v in sorted(by[d].items(), key=lambda x: -x[1])},
                   "sum_us_per_pass": round(sum(by[d].values()) / p / 1e3, 1)}
print(json.dumps(out, indent=1))
