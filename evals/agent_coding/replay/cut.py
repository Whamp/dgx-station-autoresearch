"""Rebuild the Responses request Pi sent just before an agent's first long reply.
usage: cut.py SESSION.jsonl BASE_REQUEST.json OUT.json"""
import json, sys
sess, base, out = sys.argv[1:4]
msgs = [json.loads(l)['message'] for l in open(sess) if json.loads(l).get('type') == 'message']
cut = next(i for i, m in enumerate(msgs) if m.get('role') == 'assistant' and (m.get('usage') or {}).get('output', 0) > 3000)
b = json.load(open(base))
dev = b['input'][0]['content'].replace('<think>', '[think]').replace('</think>', '[/think]')
items = [{'role': 'developer', 'content': dev}]
for m in msgs[:cut]:
    r = m.get('role')
    if r == 'user':
        items.append({'role': 'user', 'content': [{'type': 'input_text', 'text': ''.join(c.get('text', '') for c in m['content'])}]})
    elif r == 'assistant':
        for c in m['content']:
            if c['type'] == 'thinking':
                items.append(json.loads(c['thinkingSignature']))
            elif c['type'] == 'text':
                sig = json.loads(c.get('textSignature') or '{}')
                items.append({'type': 'message', 'role': 'assistant', 'id': sig.get('id', 'msg_x'), 'status': 'completed',
                              'content': [{'type': 'output_text', 'text': c['text'], 'annotations': []}]})
            elif c['type'] == 'toolCall':
                cid, _, fid = c['id'].partition('|')
                it = {'type': 'function_call', 'call_id': cid, 'name': c['name'], 'arguments': json.dumps(c['arguments'])}
                if fid: it['id'] = fid
                items.append(it)
    elif r == 'toolResult':
        items.append({'type': 'function_call_output', 'call_id': m['toolCallId'].partition('|')[0],
                      'output': ''.join(c.get('text', '') for c in m['content'])})
req = {k: v for k, v in b.items() if k not in ('input', 'prompt_cache_key')}
req.update(input=items, stream=False, max_output_tokens=65536)
json.dump(req, open(out, 'w'))
print(json.dumps({'cut_at_message': cut, 'original_output': msgs[cut]['usage']['output'], 'items': len(items)}))
