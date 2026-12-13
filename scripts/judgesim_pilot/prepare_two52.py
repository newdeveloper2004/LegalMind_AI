from pathlib import Path
import json,zipfile,hashlib
from transformers import AutoTokenizer
art=Path('judge-simulation/artifacts')
p=art/'step957-v52-run'
base=Path('output/finetune/judgesim')
m=json.loads((base/'structured_v5_2/manifest.json').read_bytes())
for n,h in m['held_out_sha256'].items():assert hashlib.sha256((base/n).read_bytes()).hexdigest()==h
meta={r['judgment_id']:r['case_type'] for r in map(json.loads,(base/'val_meta.jsonl').open('rb'))}
with zipfile.ZipFile(p/'train.zip') as z:system=json.loads(next(z.open('train.jsonl')))['messages'][0]['content']
with zipfile.ZipFile(p/'C-input.zip') as z:
 lock=json.loads(z.read('inference-lock.json'))
 template=z.read('chat_template.jinja')
 rows=list(map(json.loads,z.open('v3-validation-requests.jsonl')))
assert len(rows)==273 and set(meta)=={r['judgment_id'] for r in rows}
tok=AutoTokenizer.from_pretrained(art/'step957-pilot/checkpoint-957',local_files_only=True)
out=[];sizes=[]

import copy,textwrap
with zipfile.ZipFile(p/'diagnostic-input.zip') as z:
 raw=z.read('v3-validation-requests.jsonl')
 oldsha=hashlib.sha256(raw).hexdigest()
 out=[r for r in map(json.loads,raw.splitlines()) if r['task']=='remedy']
with zipfile.ZipFile(p/'diagnostic-results.zip') as z:
 cache={r['judgment_id']:r for r in map(json.loads,z.open('structured-v52.jsonl')) if r['task']=='remedy'}
lookup={r['judgment_id']:json.loads(r['native'][0][1][1]['content']) for r in rows}
assert len(out)==273 and set(lookup)=={r['judgment_id'] for r in out}
for r in out[:]:
 j=r['judgment_id'];u=lookup[j]
 t=copy.deepcopy(r);t['task']='principles'
 assert cache[j]['requests_sha256']==oldsha
 for g,h,o in zip(r['groups'],t['groups'],cache[j]['outputs'],strict=True):
  g['cached']=o
  msgs=h['messages'];q=json.loads(msgs[1]['content'])
  assert q['facts']==u['facts'].split('\n\nSTATUTE EXCERPTS:')[0]
  q.update(facts=u['facts'],precedents=u['precedents'])
  msgs[1]['content']=json.dumps(q,ensure_ascii=False,separators=(',',':'))
  sizes.append(len(tok.apply_chat_template(msgs,chat_template=template.decode(),add_generation_prompt=True,return_dict=False)))
 out.append(t)
print(max(sizes))
with zipfile.ZipFile(p/'train.zip') as z,zipfile.ZipFile(p/'step957.zip','w') as a:
 for n in ['adapter_model.safetensors','adapter_config.json']:
  d=z.read('checkpoint-957/'+n)
  assert hashlib.sha256(d).hexdigest()==json.loads(z.read('lock.json'))['training']['checkpoint_sha256'][n]
  a.writestr(n,d)
assert max(sizes)<=3072
raw=b''.join((json.dumps(x,ensure_ascii=False)+'\n').encode() for x in out)
lock.update(requests_sha256=hashlib.sha256(raw).hexdigest(),task_counts={x:273 for x in ['remedy','principles']},max_input_tokens=max(sizes))
with zipfile.ZipFile(p/'two-input.zip','w',zipfile.ZIP_DEFLATED) as z:
 z.writestr('v3-validation-requests.jsonl',raw)
 z.writestr('inference-lock.json',json.dumps(lock))
 z.writestr('chat_template.jinja',template)

s=(art/'modal_diag_v52.py').read_text().replace('diagnostic-input','two-input').replace('diagnostic-results','two-results').replace('diag1-','two1-').replace('v52-diagnostic','v52-two').replace('len(rows)==819','len(rows)==546')
s=s.replace('    .add_local_file(input_archive','    .add_local_file(HERE / "step957-v52-run/step957.zip",str(SOURCE / "step957.zip"))\n    .add_local_file(input_archive').replace('models = [','models = [("base",None),("step957",Path(SOURCE / "step957.zip")),').replace('inputs, rows, lock[','inputs, rows if name=="structured-v52" else rows[:273], lock[')
a=s.index('                    fields=dict');b=s.index('                    size=',a);c=s.index('                return dict(judgment_id=',b)
s=s[:a]+'''                    def call(messages,fields):
'''+textwrap.indent(s[b:c].replace('messages=group["messages"]','messages=messages').replace('outputs.append(dict','return (dict').replace('                            break',''),'    ')+'''                    ids={"enum":group["ids"]}
                    o=group["cached"] if v4 and "cached" in group else call(group["messages"],dict(id=ids,remedy=string(360)))
                    if v4:
                        requests=json.loads(group["messages"][1]["content"])["requests"]
                        messages=[dict(role="system",content="Classify each predicted remedy relative to the current request. Do not decide the merits again. Distinguish denial from partial or conditional relief and procedural directions. Return decisions in order with id, formal_verdict and relief_extent."),dict(role="user",content=json.dumps(dict(requests=requests,predicted_remedies=o["raw"])))]
                        o["stage2"]=call(messages,dict(id=ids,formal_verdict={"enum":["Allowed","Dismissed","Partly allowed","Disposed with directions","Disposed as infructuous","Answered in negative","Insufficient evidence"]},relief_extent={"enum":["full","partial","none","undetermined"]}))
                    outputs.append(o)
'''+s[c:]
(art/'modal_two_v52.py').write_text(s)
