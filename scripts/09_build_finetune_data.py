"""PakLex -> LegalMind fine-tuning data, Phase 2 (QLoRA on LLaMA 3 8B Instruct).

Input : output/qa/qa_pairs.jsonl (+ statutes, Constitution and judgments for extra passages)
Output: output/finetune/phase2/{train,val,test}.jsonl      chat examples {"messages": [...]}
        output/finetune/phase2/{train,val,test}_meta.jsonl  one line per example (qa_id, qa_type, ...) for evaluation
        output/logs/finetune_data_report.txt

Selection (decided 2026-11-22): every English pair except laws_applied. Roman Urdu is left out (scope LI-2:
English only in the first release); laws_applied is left out because "case name -> list of citations" teaches the
model to invent citations.

Format: system prompt for the pair's agent; user turn = "SOURCES:" with the pair's own source as one numbered
passage (in about half the examples mixed with 1-3 unrelated "distractor" passages, in random order) + the
question; assistant turn = the pair's answer, unchanged. About 5% extra examples carry only unrelated passages and
the answer "the sources do not cover this" (abstention), so the model learns not to answer from memory.

Split: 80/10/10 by source. A statute section, Article or judgment never appears in two splits.
Deterministic: --seed 42.
"""

import argparse
import json
import os
import random
import re
import zlib
from collections import Counter, defaultdict

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "output")

SYSTEM = {
    "citizen_advisory": (
        "You are LegalMind, a legal information assistant for Pakistani citizens. Answer only from the SOURCES "
        "provided. Cite the section or Article you rely on. Use plain, simple language. If the sources do not "
        "answer the question, say so. Suggest consulting a lawyer for a personal matter."),
    "contract_analysis": (
        "You are LegalMind's contract analyst for Pakistani law. Judge the clause only against the SOURCES "
        "provided. Start with the verdict (Enforceable, Not enforceable or Partly enforceable), give the reasons "
        "with the section relied on, and suggest safer wording where needed. If the sources do not apply, say so."),
    "judicial_simulation": (
        "You are LegalMind's judicial reasoning assistant for Pakistani courts. Reason only from the SOURCES "
        "provided (judgments and law). State what the court decided and why, citing only material in the "
        "sources. If the sources do not answer the question, say so."),
    "general": (
        "You are LegalMind, a Pakistani legal research assistant. Answer only from the SOURCES provided and cite "
        "the section or Article you rely on. If the sources do not answer the question, say so."),
}
ABSTAIN = ("The provided sources do not cover this question, so I cannot answer it from them. "
           "Please consult a lawyer or provide the relevant law.")

MAX_TOKENS = 4096          # training sequence length
TOK_PER_WORD = 1.45        # conservative estimate for the Llama 3 tokenizer on English legal text
DISTRACTOR_WORDS = 250     # length of each distractor passage


def toks(text):
    return int(len(str(text).split()) * TOK_PER_WORD) + 4


def cut_words(text, n):
    w = str(text).split()
    return text if len(w) <= n else " ".join(w[:n]) + " ..."


def trim_middle(text, max_words):
    """Keep the start and the end (facts and decision of a judgment), drop the middle."""
    w = str(text).split()
    if len(w) <= max_words:
        return text
    head = int(max_words * 0.55)
    return " ".join(w[:head]) + " [...] " + " ".join(w[-(max_words - head):])


def split_of(group_key, seed):
    """Deterministic 80/10/10 split by source group."""
    h = zlib.crc32(f"{seed}|{group_key}".encode()) % 10
    return "test" if h == 0 else "val" if h == 1 else "train"


# ============================================================ corpus lookups
def load_corpus():
    st = pd.read_csv(os.path.join(OUT, "statutes", "all_statutes.csv"), encoding="utf-8-sig", dtype=str).fillna("")
    sections = {r.section_id: {"header": f"Section {r.section_number}, {r.act_name}", "text": r.section_text,
                               "act": r.act_name, "area": r.legal_area} for r in st.itertuples()}
    by_act, by_area = defaultdict(list), defaultdict(list)
    for sid, s in sections.items():
        by_act[s["act"]].append(sid)
        by_area[s["area"]].append(sid)

    ca = pd.read_csv(os.path.join(OUT, "constitution", "constitution_articles.csv"),
                     encoding="utf-8-sig", dtype=str).fillna("")
    articles = {r.article_id: {"header": f"Article {r.article_number}, Constitution of Pakistan 1973",
                               "text": r.article_text} for r in ca.itertuples()}

    judgments = {}
    with open(os.path.join(OUT, "court_judgments", "cleaned_judgments.jsonl"), encoding="utf-8") as f:
        for line in f:
            j = json.loads(line)
            words = j.get("full_text", "").split()
            mid = len(words) // 2
            judgments[j["judgment_id"]] = {
                "header": f"Judgment {j['judgment_id']} ({j['court']}, {j.get('year') or 'n.d.'})",
                "chunk": " ".join(words[max(0, mid - DISTRACTOR_WORDS // 2): mid + DISTRACTOR_WORDS // 2]),
                "case_type": j.get("case_type", "")}
    by_type = defaultdict(list)
    for jid, j in judgments.items():
        by_type[j["case_type"]].append(jid)
    return sections, by_act, by_area, articles, judgments, by_type


def own_header(r, sections, articles, judgments):
    sid = r["source_ids"][0]
    if r["source_type"] == "statute" and sid in sections:
        return sections[sid]["header"]
    if r["source_type"] == "constitution" and sid in articles:
        return articles[sid]["header"]
    if r["source_type"] == "judgment" and sid in judgments:
        return judgments[sid]["header"]
    return {"statute": "Statute section", "constitution": "Constitution of Pakistan 1973",
            "judgment": f"Judgment {sid}"}.get(r["source_type"], sid)


def distractors(r, k, rnd, ctx, exclude):
    """k unrelated passages: same Act / legal area for statutes (hard negatives), same case type for judgments."""
    sections, by_act, by_area, articles, judgments, by_type, src_split, split = ctx
    by_type = {t: v for t, v in by_type.items() if v}
    sid = r["source_ids"][0]
    out = []
    # a source that belongs to another split is never used as a distractor (no test text in training)
    exclude = set(exclude) | {x for x, s in src_split.items() if s != split}
    if r["source_type"] == "judgment":
        pool = by_type.get(judgments.get(sid, {}).get("case_type", ""), []) or list(judgments)
        for jid in rnd.sample(pool, min(len(pool), k + 3)):
            if jid not in exclude and len(out) < k:
                out.append((judgments[jid]["header"], judgments[jid]["chunk"]))
                exclude.add(jid)
        return out
    if r["source_type"] == "statute" and sid in sections:
        same_act = by_act[sections[sid]["act"]]
        same_area = by_area[sections[sid]["area"]]
        pool = rnd.sample(same_act, min(len(same_act), 6)) + rnd.sample(same_area, min(len(same_area), 6))
    else:  # constitution: other Articles
        pool = rnd.sample(list(articles), 12)
    for x in pool:
        if x in exclude or len(out) >= k:
            continue
        src = sections.get(x) or articles.get(x)
        if src and src["text"].strip():
            out.append((src["header"], cut_words(src["text"], DISTRACTOR_WORDS)))
            exclude.add(x)
    return out


def unrelated_passages(r, k, rnd, ctx):
    """For abstention: sections from other Acts and other legal areas than the question's source."""
    sections = ctx[0]
    own = sections.get(r["source_ids"][0], {})
    out, tries = [], 0
    keys = list(sections)
    while len(out) < k and tries < 200:
        tries += 1
        s = sections[rnd.choice(keys)]
        if s["act"] == own.get("act") or s["area"] == own.get("area") or not s["text"].strip():
            continue
        out.append((s["header"], cut_words(s["text"], DISTRACTOR_WORDS)))
    return out


def clean(text):
    """Drop U+FFFD replacement characters (a few OCR'd / legacy-font judgment texts) and collapse runs of spaces."""
    return re.sub(r"[ \t]{2,}", " ", str(text).replace("�", ""))


def render(passages, question):
    body = "\n\n".join(f"[{i}] {h}:\n{clean(t)}" for i, (h, t) in enumerate(passages, 1))
    return f"SOURCES:\n{body}\n\nQUESTION: {clean(question)}"


def build_example(system, own, extra, question, answer, rnd):
    """own: (header, text) of the pair's source or None; extra: unrelated passages.
    Fit into MAX_TOKENS by dropping extra passages first, then trimming the own passage from the middle;
    then shuffle so the right passage is not always [1]."""
    budget = MAX_TOKENS - toks(system) - toks(answer) - toks(question) - 60
    extra = list(extra)

    def used():
        return sum(toks(h) + toks(t) for h, t in ([own] if own else []) + extra)

    while used() > budget and extra and (own or len(extra) > 1):
        extra.pop()
    trimmed = False
    if used() > budget:
        if own:
            h, t = own
            other = sum(toks(x) + toks(y) for x, y in extra)
            own = (h, trim_middle(t, max(150, int((budget - other - toks(h)) / TOK_PER_WORD))))
        else:
            h, t = extra[0]
            extra[0] = (h, trim_middle(t, max(150, int((budget - toks(h)) / TOK_PER_WORD))))
        trimmed = True
    passages = ([own] if own else []) + extra
    rnd.shuffle(passages)
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": render(passages, question)},
            {"role": "assistant", "content": answer}]
    n_tok = sum(toks(m["content"]) for m in msgs) + 20
    return msgs, trimmed, n_tok, len(extra)


# ============================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qa", default=os.path.join(OUT, "qa", "qa_pairs.jsonl"))
    ap.add_argument("--out-dir", default=os.path.join(OUT, "finetune", "phase2"))
    ap.add_argument("--report", default=os.path.join(OUT, "logs", "finetune_data_report.txt"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--distractor-share", type=float, default=0.5)
    ap.add_argument("--abstain-share", type=float, default=0.05)
    a = ap.parse_args()
    rnd = random.Random(a.seed)

    rows = [json.loads(l) for l in open(a.qa, encoding="utf-8") if l.strip()]
    dropped = Counter()
    keep = []
    for r in rows:
        if r["language"] != "English":
            dropped["Roman Urdu"] += 1
        elif r["qa_type"] == "laws_applied":
            dropped["laws_applied"] += 1
        else:
            keep.append(r)

    ctx = load_corpus()
    sections, _, _, articles, judgments, _ = ctx
    splits = defaultdict(list)
    stats = defaultdict(Counter)
    tok_lens = defaultdict(list)

    # group sources that share a pair (union-find), so a multi-source pair never straddles two splits
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for r in keep:
        for s in r["source_ids"][1:]:
            parent[find(s)] = find(r["source_ids"][0])
    src_split = {}
    for r in keep:
        for s in r["source_ids"]:
            src_split[s] = split_of(find(s), a.seed)

    for r in keep:
        split = src_split[r["source_ids"][0]]
        ctx_split = (*ctx, src_split, split)
        system = SYSTEM.get(r["agent"], SYSTEM["general"])
        own = (own_header(r, sections, articles, judgments), r["source_text"])
        extra = []
        if rnd.random() < a.distractor_share:
            k = 1 if r["source_type"] == "judgment" else rnd.randint(1, 3)
            extra = distractors(r, k, rnd, ctx_split, set(r["source_ids"]))
        msgs, trimmed, n_tok, n_dis = build_example(system, own, extra, r["question"], r["answer"], rnd)
        splits[split].append(({"messages": msgs},
                              {"qa_id": r["qa_id"], "qa_type": r["qa_type"], "agent": r["agent"],
                               "source_type": r["source_type"], "source_ids": r["source_ids"],
                               "label": r.get("label"), "judge_score": r.get("judge_score"),
                               "distractors": n_dis, "trimmed": trimmed, "abstain": False, "est_tokens": n_tok}))
        stats[split][r["qa_type"]] += 1
        stats["_distractors"][split] += bool(n_dis)
        stats["_trimmed"][split] += trimmed
        tok_lens[r["qa_type"]].append(n_tok)

    # abstention examples: questions about statutes/Articles paired with unrelated sections only
    for split in ("train", "val", "test"):
        pool = [m for _, m in splits[split] if m["qa_type"] in ("citizen_advice", "statute_explain", "law_lookup")]
        by_id = {r["qa_id"]: r for r in keep}
        n = int(len(splits[split]) * a.abstain_share)
        for m in rnd.sample(pool, min(n, len(pool))):
            r = by_id[m["qa_id"]]
            system = SYSTEM.get(r["agent"], SYSTEM["general"])
            passages = unrelated_passages(r, rnd.randint(2, 3), rnd, ctx)
            msgs, _, n_tok, n_dis = build_example(system, None, passages, r["question"], ABSTAIN, rnd)
            splits[split].append(({"messages": msgs},
                                  {"qa_id": r["qa_id"] + "-ABSTAIN", "qa_type": "abstain", "agent": r["agent"],
                                   "source_type": r["source_type"], "source_ids": [], "label": None,
                                   "judge_score": None, "distractors": n_dis, "trimmed": False,
                                   "abstain": True, "est_tokens": n_tok}))
            stats[split]["abstain"] += 1

    os.makedirs(a.out_dir, exist_ok=True)
    for split, items in splits.items():
        rnd.shuffle(items)
        with open(os.path.join(a.out_dir, f"{split}.jsonl"), "w", encoding="utf-8") as f, \
                open(os.path.join(a.out_dir, f"{split}_meta.jsonl"), "w", encoding="utf-8") as fm:
            for ex, meta in items:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
                fm.write(json.dumps(meta, ensure_ascii=False) + "\n")

    # leakage check: no source in two splits
    seen = defaultdict(set)
    for split, items in splits.items():
        for _, m in items:
            for s in m["source_ids"]:
                seen[s].add(split)
    leaks = sum(1 for v in seen.values() if len(v) > 1)

    types = sorted({t for s in ("train", "val", "test") for t in stats[s]})
    all_tok = [m["est_tokens"] for s in splits.values() for _, m in s]
    lines = ["PakLex fine-tuning data, Phase 2", "=" * 40,
             f"pairs read: {len(rows)}   kept: {len(keep)}   left out: {dict(dropped)}", "",
             f"{'type':20s} {'train':>7s} {'val':>6s} {'test':>6s}"]
    for t in types:
        lines.append(f"{t:20s} {stats['train'][t]:7d} {stats['val'][t]:6d} {stats['test'][t]:6d}")
    lines.append(f"{'TOTAL':20s} {len(splits['train']):7d} {len(splits['val']):6d} {len(splits['test']):6d}")
    lines += ["", f"examples with distractor passages: {dict(stats['_distractors'])}",
              f"examples whose source was trimmed to fit {MAX_TOKENS} tokens: {dict(stats['_trimmed'])}",
              f"sources appearing in more than one split (must be 0): {leaks}", "",
              f"estimated tokens per example: mean {sum(all_tok) / len(all_tok):.0f}, max {max(all_tok)}; "
              f"train total ~{sum(m['est_tokens'] for _, m in splits['train']) / 1e6:.1f} M tokens per epoch",
              "mean estimated tokens by type: " + ", ".join(
                  f"{t} {sum(v) / len(v):.0f}" for t, v in sorted(tok_lens.items())),
              "", f"files: {a.out_dir}"]
    report = "\n".join(lines)
    os.makedirs(os.path.dirname(a.report), exist_ok=True)
    with open(a.report, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
