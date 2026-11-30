"""LegalMind fine-tuning data, Phase 1 (clause understanding): CUAD v1 + LEDGAR -> chat examples.

Scope (Module 8 FE-3): "Two-phase QLoRA fine-tuning of LLaMA 3 8B: Phase 1 on CUAD and LEDGAR; Phase 2 on PakLex".
Phase 1 teaches what contract clauses are, for the Module 1 Clause Extractor and BO-2 (clause classification F1).

Input : data/external/ledgar/{train,validation,test}.parquet   (label names from the files' own metadata)
        data/external/cuad/CUAD_v1.json
Output: output/finetune/phase1/{train,val,test}.jsonl + *_meta.jsonl, output/logs/phase1_data_report.txt

Three tasks, same chat format as Phase 2 ({"messages": [system, user, assistant]}):
  ledgar_type  provision text -> provision type (100 LEDGAR labels), balanced sample
  cuad_type    CUAD clause text -> CUAD category (36 clause categories; the 5 metadata ones are left out)
  cuad_find    contract excerpt + "does it contain a <category> clause? quote it" -> exact quote or "No such clause."
CUAD is split by contract (no contract in two splits); LEDGAR keeps its own train/validation/test split.
"""

import argparse
import json
import os
import random
import re
import zlib
from collections import Counter, defaultdict

import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = os.path.join(ROOT, "data", "external")
OUT = os.path.join(ROOT, "output", "finetune", "phase1")

SYSTEM = ("You are LegalMind's contract analyst. You read contract text carefully and answer exactly what is asked, "
          "using only the text given.")
CUAD_SKIP = {"Document Name", "Parties", "Agreement Date", "Effective Date", "Expiration Date"}  # metadata, not clauses
NO_CLAUSE = "No such clause."


def words(t, n):
    w = str(t).split()
    return " ".join(w[:n]) + (" ..." if len(w) > n else "")


def chat(user, answer):
    return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user},
                         {"role": "assistant", "content": answer}]}


def ledgar(per_label, rnd):
    out = {}
    for split, cap in (("train", per_label), ("validation", max(5, per_label // 10)), ("test", max(10, per_label // 5))):
        path = os.path.join(EXT, "ledgar", f"{split}.parquet")
        table = pq.read_table(path)
        names = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]["label"]["names"]
        by = defaultdict(list)
        for text, lab in zip(table.column("text").to_pylist(), table.column("label").to_pylist()):
            by[lab].append(text)
        rows = []
        for lab, texts in by.items():
            rnd.shuffle(texts)
            for t in texts[:cap]:
                user = ("What type of contract provision is this? Answer with the provision type only.\n\n"
                        f"PROVISION:\n{words(t, 400)}")
                rows.append((chat(user, names[lab]), {"task": "ledgar_type", "label": names[lab], "source": "LEDGAR"}))
        out["val" if split == "validation" else split] = rows
    return out


def cuad(type_cap, find_pos, find_neg, rnd):
    data = json.load(open(os.path.join(EXT, "cuad", "CUAD_v1.json"), encoding="utf-8"))["data"]
    out = defaultdict(list)
    for doc in data:
        title = doc["title"]
        h = zlib.crc32(title.encode()) % 10
        split = "test" if h == 0 else "val" if h == 1 else "train"
        for para in doc["paragraphs"]:
            ctx = para["context"]
            for qa in para["qas"]:
                m = re.search(r'"([^"]+)"', qa["question"])
                cat = m.group(1) if m else None
                if not cat or cat in CUAD_SKIP:
                    continue
                spans = [a["text"].strip() for a in qa["answers"] if len(a["text"].split()) >= 8]
                meta = {"source": "CUAD", "contract": title, "label": cat}
                # task 1: clause -> category (at most type_cap spans per contract and category)
                for s in spans[:type_cap]:
                    user = ("Which CUAD clause category does this contract clause belong to? "
                            f"Answer with the category name only.\n\nCLAUSE:\n{words(s, 300)}")
                    out[split].append((chat(user, cat), dict(meta, task="cuad_type")))
                # task 2: find the clause in an excerpt (positive) or say there is none (negative)
                cw = ctx.split()
                if spans and rnd.random() < find_pos:
                    a = qa["answers"][0]
                    start_w = len(ctx[:a["answer_start"]].split())
                    lo = max(0, start_w - rnd.randint(80, 400))
                    excerpt = " ".join(cw[lo:lo + 600])
                    if spans[0] in excerpt or a["text"].strip() in excerpt:
                        user = (f"Does this contract excerpt contain a \"{cat}\" clause? If it does, quote it exactly; "
                                f"if not, answer \"{NO_CLAUSE}\"\n\nEXCERPT:\n{excerpt}")
                        out[split].append((chat(user, a["text"].strip()), dict(meta, task="cuad_find", found=True)))
                elif not qa["answers"] and rnd.random() < find_neg:
                    lo = rnd.randint(0, max(0, len(cw) - 600))
                    user = (f"Does this contract excerpt contain a \"{cat}\" clause? If it does, quote it exactly; "
                            f"if not, answer \"{NO_CLAUSE}\"\n\nEXCERPT:\n{' '.join(cw[lo:lo + 600])}")
                    out[split].append((chat(user, NO_CLAUSE), dict(meta, task="cuad_find", found=False)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ledgar-per-label", type=int, default=100)
    ap.add_argument("--cuad-type-cap", type=int, default=2)
    ap.add_argument("--find-pos", type=float, default=0.45, help="share of answered CUAD questions used for find")
    ap.add_argument("--find-neg", type=float, default=0.09, help="share of unanswered CUAD questions used for find")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rnd = random.Random(a.seed)

    led = ledgar(a.ledgar_per_label, rnd)
    cu = cuad(a.cuad_type_cap, a.find_pos, a.find_neg, rnd)
    os.makedirs(OUT, exist_ok=True)
    lines, tok = ["LegalMind fine-tuning data, Phase 1 (CUAD + LEDGAR)", "=" * 50], 0
    for split in ("train", "val", "test"):
        rows = led.get(split, []) + cu.get(split, [])
        rnd.shuffle(rows)
        with open(os.path.join(OUT, f"{split}.jsonl"), "w", encoding="utf-8") as f, \
                open(os.path.join(OUT, f"{split}_meta.jsonl"), "w", encoding="utf-8") as fm:
            for ex, meta in rows:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
                fm.write(json.dumps(meta, ensure_ascii=False) + "\n")
        n_tok = sum(int(sum(len(m["content"].split()) for m in ex["messages"]) * 1.4) for ex, _ in rows)
        tok += n_tok if split == "train" else 0
        tasks = Counter(m["task"] + ("+" if m.get("found") else "-" if m["task"] == "cuad_find" else "")
                        for _, m in rows)
        lines.append(f"{split:5s} {len(rows):6d} examples  {dict(tasks)}  ~{n_tok / 1e6:.1f} M tokens")
    contracts = {s: {m['contract'] for _, m in cu.get(s, [])} for s in ("train", "val", "test")}
    lines.append(f"CUAD contracts per split: { {s: len(c) for s, c in contracts.items()} }; "
                 f"shared between splits (must be 0): {len(contracts['train'] & (contracts['val'] | contracts['test']))}")
    lines.append(f"LEDGAR labels: {len({m['label'] for _, m in led['train']})}; "
                 f"CUAD categories: {len({m['label'] for _, m in cu['train']})}")
    lines.append(f"training tokens per epoch: ~{tok / 1e6:.1f} M")
    report = "\n".join(lines)
    with open(os.path.join(ROOT, "output", "logs", "phase1_data_report.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
