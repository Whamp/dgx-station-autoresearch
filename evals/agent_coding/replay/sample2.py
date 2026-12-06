"""Sample fixed agent cuts on one server and record reply lengths.
usage: sample2.py URL LABEL N OUT_DIR ARM[,ARM]   (arms: responses, chat)"""
import json, sys, time, urllib.request, concurrent.futures as cf, os
url, label, n, out, arms = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5].split(',')
cuts = ['cron_next', 'json_patch', 'expr_eval', 'semver']
D = '/home/will/tmp/agent-coding/replay/cuts'
os.makedirs(out, exist_ok=True)
jobs = [(t, a, i) for i in range(n) for t in cuts for a in arms]
ONLY = sys.argv[6].split(',') if len(sys.argv) > 6 else None   # e.g. responses:semver:3
if ONLY:
    jobs = [(t, a, int(i)) for a, t, i in (x.split(':') for x in ONLY)]
def run(job):
    t, arm, i = job
    if arm == 'responses':
        body = json.load(open(f'{D}/{t}.json')); path = '/v1/responses'
    else:
        c = json.load(open(f'{D}/{t}.chat.json'))
        body = {'messages': c['messages'], 'tools': c['tools'], 'reasoning_effort': 'high', 'max_tokens': 65536, 'stream': False}
        path = '/v1/chat/completions'
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={'content-type': 'application/json'})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=7200) as r:
            resp = json.load(r)
        err = None
    except Exception as e:
        resp, err = {}, repr(e)
    dt = time.time() - t0
    json.dump(resp, open(f'{out}/{label}-{arm}-{t}-{i}.json', 'w'))
    u = resp.get('usage') or {}
    if arm == 'responses':
        o, rt, it = u.get('output_tokens'), (u.get('output_tokens_details') or {}).get('reasoning_tokens'), u.get('input_tokens')
        kinds = [x.get('type') for x in resp.get('output') or []]
    else:
        o, rt, it = u.get('completion_tokens'), (u.get('completion_tokens_details') or {}).get('reasoning_tokens'), u.get('prompt_tokens')
        ch = (resp.get('choices') or [{}])[0]
        kinds = [ch.get('finish_reason')] + [tc['function']['name'] for tc in (ch.get('message') or {}).get('tool_calls') or []]
    rec = {'server': label, 'arm': arm, 'cut': t, 'sample': i, 'seconds': round(dt, 1), 'output_tokens': o,
           'reasoning_tokens': rt, 'input_tokens': it, 'kinds': kinds, 'error': err}
    with open(f'{out}/{label}.jsonl', 'a') as f:
        f.write(json.dumps(rec) + '\n')
    return rec
with cf.ThreadPoolExecutor(4) as ex:
    for rec in ex.map(run, jobs):
        print(json.dumps(rec), flush=True)
