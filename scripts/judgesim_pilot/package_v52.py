from pathlib import Path
import json,hashlib,zipfile,sys
here=Path(__file__).parent
art=Path('judge-simulation/artifacts')
p=art/'step957-v52-run'
p.mkdir(exist_ok=True)
base=Path('output/finetune/judgesim')
src=base/'structured_v5_2'
m=json.loads((src/'manifest.json').read_bytes())
def sha(x):return hashlib.sha256(x).hexdigest()
for file,h in m['held_out_sha256'].items():assert sha((base/file).read_bytes())==h
for file,h in m['sha256'].items():assert sha((src/file).read_bytes())==h
ids=[{x['judgment_id'] for x in map(json.loads,(base/(n+'_meta.jsonl')).open('rb'))} for n in ['train','val','test']]
train,val,test=ids
assigned={x['judgment_id'] for x in map(json.loads,(src/'source_audit.jsonl').open('rb'))}
assert len(assigned)==586 and assigned<=train and not assigned&(val|test) and len(val)==273 and len(test)==284 and not val&test
with zipfile.ZipFile(art/'step957-v4-audit/v4-upload.zip') as z:lock=json.loads(z.read('lock.json'))
assert lock['held_out_sha256']==m['held_out_sha256']
cfg=lock['training']
assert cfg['checkpoint_step']==957 and cfg['epochs']==1
task='simulation_v52'
cfg.update(training_examples=586,task_counts={task:586},task_weights={task:1.0})
code=(here/'train.py').read_text().replace('simulation_v4',task).replace('validate_v4','validate_v52').replace('d["verdict"]','d["formal_verdict"]')
code=code[:code.index('    if answer["authorities')] + '''        if d["relief_extent"] not in ("full","partial","none","undetermined") or not d["operative_actions"] or not set(d["operative_actions"]) <= set('''+repr(list(m['actions']))+'''):
            raise ValueError("invalid V5.2 action or extent")
''' +code[code.index('    return {d["formal_verdict"]'):]
(here/'train_v52.py').write_text(code)
from train_v52 import load_inputs
raw=b''.join((json.dumps(dict(task=task,**x),ensure_ascii=False)+'\n').encode() for x in map(json.loads,(src/'simulation_train.jsonl').open('rb')))
files={'train.py':code.encode(),'train.jsonl':raw,'resume.py':(here/'resume.py').read_bytes(),'requirements-train.txt':(here/'requirements-train.txt').read_bytes()}
lock.update(training_files={k:sha(v) for k,v in files.items()},dataset_manifest_sha256=sha((src/'manifest.json').read_bytes()),source_train_sha256=sha((src/'simulation_train.jsonl').read_bytes()))
files['lock.json']=json.dumps(lock).encode()
for n in cfg['checkpoint_sha256']: files['checkpoint-957/'+n]=(art/'step957-pilot/checkpoint-957'/n).read_bytes()
bundle=p/'train.zip'
with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as z:
 for k,v in files.items():z.writestr(k,v)
import tempfile
with tempfile.TemporaryDirectory(dir=p) as tmp:
 with zipfile.ZipFile(bundle) as z:z.extractall(tmp)
 *_,stats=load_inputs(Path(tmp))
print(stats)
assert stats['max_supervised_tokens']<=2048 and stats['distinct_train_prompts']==586
(p/'preflight.json').write_text(json.dumps(stats,indent=2))
app=(art/'modal_step957_pilot.py').read_text()
app=app[:app.index('VARIANT =')]+'VARIANT = "v4"\nTRAIN_ZIP, TRAINING_SHA256, APP_NAME = '+repr(('step957-v52-run/train.zip',sha(bundle.read_bytes()),'legalmind-step957-v52-l4'))+'\n'+app[app.index('VALIDATION_ZIP ='):]
(art/'modal_train_v52.py').write_text(app.split('@app.function(image=eval_image')[0]+'\n@app.local_entrypoint()\ndef main():\n    train.remote()\n')
