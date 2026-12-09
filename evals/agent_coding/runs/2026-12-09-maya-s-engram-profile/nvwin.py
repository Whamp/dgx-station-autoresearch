import json,sys
from pathlib import Path
d=Path(sys.argv[1])
nv=[]
for l in (d/"nvme.log").read_text().splitlines():
    f=l.split()
    if len(f)>=19: nv.append((float(f[0]),int(f[1]),int(f[3]),int(f[5]),int(f[7]),int(f[18])))
recs=[json.loads(l) for l in (d/"drive.jsonl").read_text().splitlines() if l.strip()] if (d/"drive.jsonl").exists() else []
def win(t0,t1):
    a=[x for x in nv if t0<=x[0]<=t1]
    if len(a)<2: return None
    return dict(s=round(t1-t0,1), reads=a[-1][1]-a[0][1], readMiB=round((a[-1][2]-a[0][2])*512/2**20), writes=a[-1][3]-a[0][3], writeMiB=round((a[-1][4]-a[0][4])*512/2**20), cachedGiB=(round(a[0][5]/2**20,1), round(a[-1][5]/2**20,1)))
for r in recs:
    print(r["label"], [x["ttft_ms"] for x in r["requests"]], win(r["at"], r["at"]+r["wall_s"]))
# also 131k window if no record: from last record end to end of log
if recs:
    last=recs[-1]; t=last["at"]+last["wall_s"]
    print("after-last", win(t, nv[-1][0]))
