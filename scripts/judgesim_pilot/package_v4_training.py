"""Build and CPU-audit the civil split edition. Never starts training."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED
from hashlib import sha256
from collections import Counter
import json
import csv
from train import digest, load_inputs

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ART = ROOT / 'judge-simulation/artifacts'
BASE = ROOT / 'output/finetune/judgesim'
OUT = ART / 'step957-v4-audit'
SOURCE = BASE / 'structured_v4_civil_split'
TASK = 'simulation_v4'


def check(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    manifest = json.loads((SOURCE / 'manifest.json').read_bytes())
    source = SOURCE / 'simulation_train.jsonl'
    check(digest(source) == manifest['training_sha256'], 'Dataset hash changed')
    with ZipFile(ART / 'JudgeSim-Step957-Balanced-Train-Bundle.zip') as base:
        old = json.loads(base.read('lock.json'))
        for name in ('tokenizer.json','tokenizer_config.json','chat_template.jinja'):
            old['training']['checkpoint_sha256'][name] = sha256(base.read('checkpoint-957/'+name)).hexdigest()
    check(old['held_out_sha256'] == manifest['held_out_sha256'], 'Split lock mismatch')
    for name, h in old['held_out_sha256'].items():
        check(digest(BASE / name) == h, 'Held-out file changed')
    config = old['training'].copy()
    rows = [json.loads(line) for line in source.read_bytes().splitlines()]
    check(len(rows) == manifest['training_cases'] == 497, 'Unexpected source count')
    count = len(rows)
    config.update(training_examples=count, task_counts={TASK: count}, task_weights={TASK: 1.0})
    check(config['max_length'] == 4096 and config['checkpoint_step'] == 957, 'Wrong base')
    payload = {name: (HERE / name).read_bytes() for name in ('train.py','resume.py','requirements-train.txt')}
    payload['train.jsonl'] = b''.join(
        (json.dumps(dict(task=TASK, messages=r['messages']), ensure_ascii=False)+'\n').encode()
        for r in rows)
    hashes = {name:sha256(data).hexdigest() for name,data in payload.items()}
    lock = dict(training=config, held_out_sha256=manifest['held_out_sha256'],
                dataset_manifest_sha256=digest(SOURCE/'manifest.json'),
                source_train_sha256=digest(source), training_files=hashes)
    payload['lock.json'] = json.dumps(lock,indent=2).encode()
    OUT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUT) as temp:
        root = Path(temp)
        bundle = root/'JudgeSim-Step957-V4-Train-Bundle.zip'
        with ZipFile(bundle,'w',ZIP_DEFLATED) as z:
            for name, data in payload.items():
                z.writestr(name,data)
            for name in config['checkpoint_sha256']:
                z.write(ART/'step957-pilot/checkpoint-957'/name,'checkpoint-957/'+name)
        with ZipFile(bundle) as z:
            z.extractall(root)
        _,_,tok,records,stats = load_inputs(root)
        details = []
        totals = Counter()
        for i, (r, (ids, labels, weight, task)) in enumerate(zip(rows,records,strict=True),1):
            start = next(j for j,x in enumerate(labels) if x != -100)
            check(labels == [-100]*start + ids[start:], f'Mask mismatch {i}')
            check(task == TASK and weight == 1, 'Task mismatch')
            text = tok.decode(labels[start:-1], clean_up_tokenization_spaces=False)
            check(text == r['messages'][2]['content'], f'Changed target {i}')
            decisions = json.loads(text)['decisions']
            totals.update(d['verdict'] for d in decisions)
            details.append(dict(row=i,prompt=start,answer_with_stop=len(ids)-start,
                                total=len(ids),remaining=config['max_length']-len(ids),
                                decisions=len(decisions),target_sha256=sha256(text.encode()).hexdigest()))
        check(dict(totals) == manifest['combined'], 'Decision totals changed')
        stats.update(decisions=sum(totals.values()), verdict_counts=dict(totals),
                     max_length=config['max_length'], source_sha256=digest(source),
                     longest_row=max(details,key=lambda x:x['total']),
                     max_prompt=max(x['prompt'] for x in details),
                     sequence_overflows={n:sum(x['total']>n for x in details) for n in (2048,3072,4096)},
                     answer_overflows={n:sum(x['answer_with_stop']>n for x in details)
                                       for n in (500,512,1024,1536,2048)},
                     verified_exact_answers=len(details),bundle_sha256=digest(bundle))
        with (OUT/'lengths.csv').open('w',encoding='utf8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(details[0]))
            writer.writeheader()
            writer.writerows(details)
        (OUT/'audit.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
        bundle.replace(OUT/bundle.name)
        print(json.dumps(stats,indent=2))


if __name__ == '__main__':
    main()
