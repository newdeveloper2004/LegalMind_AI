"""PakLex Q&A generation / judging on Kaggle (Plan 1, Steps 3-4). Called by qa_generation_kaggle.ipynb.

Commands
  generate  run prompts.jsonl (or prompts_pilot.jsonl) through a model -> generations_<model>.jsonl
  judge     score generated pairs and the template legal_issue pairs 1-5 -> judgments_<model>.jsonl
  compare   pilot report for two models -> <out>.txt and <out>_side_by_side.md

Everything resumes: rows already in the output file are skipped, and the file is
appended after every batch, so a disconnect loses at most one batch.

  --backend dummy   fake model, for testing on a laptop without a GPU
"""

import argparse
import json
import os
import re
import sys
import time
import zlib
from collections import Counter, defaultdict

MODELS = {
    "qwen14": {"repo": "Qwen/Qwen2.5-14B-Instruct-AWQ", "quantization": "awq"},
    "llama8": {"repo": "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4", "quantization": "awq"},
}
URDU_SCRIPT = re.compile(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]")
ROMAN_MARKERS = {"kya", "hai", "hain", "mein", "ka", "ki", "ke", "nahi", "nahin", "kar", "aap", "mera", "meri",
                 "mere", "apna", "apni", "ko", "se", "ho", "raha", "rahi", "kaise", "kyun", "agar", "lekin", "aur",
                 "yeh", "woh", "karun", "chahiye", "sakta", "sakti", "sakte", "qanoon", "adalat", "haq", "tou",
                 "bhi", "hota", "hoti", "liye", "kuch", "kab", "kahan", "wala", "wali"}
# Hindi (not Pakistani Urdu) words that the models used in Roman Urdu answers during the pilot
HINDI_WORDS = {"anusaar", "anusar", "vyakti", "adhikar", "dhara", "patni", "pati", "vichar", "sambandh",
               "upyog", "nyay", "nyayalay", "yadi", "prakar", "vishesh", "sampark", "bhugtan", "karyakal",
               "nirnay", "nirnaya", "pradarshan", "maadhyam", "madhyam", "mukhya", "avashyak", "aavashyak",
               "kripya", "dwara", "evam", "tatha", "parantu", "kintu", "uchit", "nishchit", "suchna", "vibhag",
               "samasya", "samadhan", "pratyek", "anubhav", "vivah", "dand", "apradh", "sanvidhan", "adhiniyam",
               "adhyaksh", "adhyaksha", "shartiyon", "vishwasghat", "sambhavana", "sambhav", "jaankari"}
VERDICTS_6 = {"Enforceable", "Not enforceable", "Partly enforceable"}
VERDICTS_7 = {"Appeal Allowed", "Appeal Dismissed", "Petition Accepted", "Petition Dismissed", "Case Remanded",
              "Acquitted", "Convicted", "Order Modified"}

JUDGE_SYSTEM = (
    "You are a strict reviewer of a Pakistani legal Q&A dataset. You compare a QUESTION and ANSWER with the "
    "SOURCE they must be based on. Reply with ONE JSON object only: {\"score\": <1-5>, \"reason\": \"<one sentence>\"}."
)
JUDGE_GENERATED = (
    "SOURCE ({cite}):\n<<<\n{source}\n>>>\n\nQUESTION:\n{question}\n\nANSWER:\n{answer}\n\n"
    "Score the pair:\n"
    "5 = the answer fully answers the question and every legal statement in it is supported by the SOURCE;\n"
    "4 = answers it and is supported, with minor omissions or awkward wording;\n"
    "3 = only partly supported, or only partly answers the question;\n"
    "2 = mostly unsupported, or answers a different question;\n"
    "1 = wrong, invents law, sections, fees or deadlines not in the SOURCE, or is unrelated.\n"
    "{lang_rule}"
    "Return JSON: {{\"score\": n, \"reason\": \"...\"}}"
)
JUDGE_TEMPLATE_ISSUE = (
    "The ANSWER below was copied word for word from a court judgment (SOURCE), so it is never invented. "
    "Judge ONLY whether it really answers the QUESTION: does the court's conclusion or final order concern the "
    "same issue that the question asks about?\n\n"
    "SOURCE (judgment {jid}):\n<<<\n{source}\n>>>\n\nQUESTION:\n{question}\n\nANSWER:\n{answer}\n\n"
    "5 = the conclusion clearly decides exactly this issue; 4 = it decides this issue, though less directly;\n"
    "3 = unclear whether it decides this issue; 2 = the conclusion is mainly about a different issue;\n"
    "1 = the issue is not really a legal question of this case (e.g. from a cited precedent) or the answer is unrelated.\n"
    "Return JSON: {{\"score\": n, \"reason\": \"...\"}}"
)


# =========================================================================== io helpers
def read_jsonl(path):
    if not path or not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass            # a half-written last line after a crash
    return rows


def append_jsonl(path, rows):
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def parse_json(raw):
    """First JSON object in a model reply (tolerates ```json fences, text around it, trailing commas)."""
    if not raw:
        return None
    s = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    start = s.find("{")
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(s)):
        c = s[i]
        if in_str:
            esc = (c == "\\") and not esc
            if c == '"' and not esc:
                in_str = False
            elif c != "\\":
                esc = False
            continue
        if c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                chunk = s[start:i + 1]
                for attempt in (chunk, re.sub(r",\s*([}\]])", r"\1", chunk)):
                    try:
                        obj = json.loads(attempt, strict=False)   # strict=False: allow line breaks in strings
                        return obj if isinstance(obj, dict) else None
                    except json.JSONDecodeError:
                        continue
                return None
    return None


# =========================================================================== backends
class VLLMBackend:
    def __init__(self, model_key, max_model_len):
        from vllm import LLM  # imported here so the dummy backend works without vLLM
        import torch
        cfg = MODELS[model_key]
        tp = max(1, torch.cuda.device_count())
        # PAKLEX_EAGER=1 turns off CUDA graphs / torch.compile (slower, but the safest mode on old T4 GPUs).
        # PAKLEX_QUANT: "auto" (default) lets vLLM pick the AWQ kernel that fits the GPU; "awq" forces the plain one.
        eager = os.environ.get("PAKLEX_EAGER", "0") == "1"
        quant = os.environ.get("PAKLEX_QUANT", "auto")
        kw = dict(model=cfg["repo"], dtype="half", tensor_parallel_size=tp, max_model_len=max_model_len,
                  gpu_memory_utilization=0.90, seed=0, enforce_eager=eager)
        if quant != "auto":
            kw["quantization"] = quant
        print(f"Loading {cfg['repo']} on {tp} GPU(s), max_model_len={max_model_len}, "
              f"eager={eager}, quantization={quant} ...", flush=True)
        self.llm = LLM(**kw)
        self.tok = self.llm.get_tokenizer()
        self.max_model_len = max_model_len

    def render(self, messages):
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        # Llama's template already starts with <|begin_of_text|>; vLLM adds BOS again when tokenizing
        bos = getattr(self.tok, "bos_token", None)
        if bos and text.startswith(bos):
            text = text[len(bos):]
        return text

    def n_tokens(self, text):
        return len(self.tok(text).input_ids)

    def run(self, prompts, params):
        from vllm import SamplingParams
        sps = [SamplingParams(temperature=p["temperature"], top_p=p["top_p"], max_tokens=p["max_tokens"],
                              repetition_penalty=p.get("repetition_penalty", 1.1), seed=p["seed"])
               for p in params]
        outs = self.llm.generate(prompts, sps, use_tqdm=True)
        return [{"text": o.outputs[0].text, "finish_reason": o.outputs[0].finish_reason,
                 "prompt_tokens": len(o.prompt_token_ids), "output_tokens": len(o.outputs[0].token_ids)}
                for o in outs]


class DummyBackend:
    """Fake model for testing the pipeline without a GPU."""

    def __init__(self, model_key, max_model_len):
        self.max_model_len = max_model_len
        self.model_key = model_key

    def render(self, messages):
        return "\n\n".join(f"<{m['role']}>\n{m['content']}" for m in messages)

    def n_tokens(self, text):
        return int(len(text.split()) * 1.4)

    def run(self, prompts, params):
        outs = []
        for p in prompts:
            if "Score the pair" in p or "Judge ONLY" in p:
                text = '{"score": 4, "reason": "dummy judge"}'
            elif '"findings_of_fact"' in p:
                text = json.dumps({"facts": "The petitioner, an accused in a criminal case, sought post-arrest bail. "
                                            "He claimed he was falsely implicated and that the investigation was complete. "
                                            "The prosecution opposed bail, saying the offence was serious and the "
                                            "co-accused had named him. The trial court had refused bail earlier.",
                                   "findings_of_fact": "The court found the case one of further inquiry.",
                                   "applicable_law": [],
                                   "reasoning": "Because the evidence against the petitioner needed further inquiry and "
                                                "he was no longer required for investigation, keeping him in custody "
                                                "served no purpose, so the court exercised its discretion in his favour.",
                                   "verdict": "Petition Accepted", "remedy": "Bail granted on surety.",
                                   "key_holding": "Bail may be granted where the case calls for further inquiry."})
            else:
                cite = re.search(r"CITE: ([^\n]+)", p)
                cite = cite.group(1) if cite else "the judgment"
                ru = "Roman Urdu" in p and "LANGUAGE: Write the question AND" in p
                q = (f"Mera masla hai, {cite} ke tehat kya hota hai?" if ru else f"What does {cite} say?")
                a = (f"Aap ka sawal {cite} ke baare mein hai. Yeh qanoon kehta hai ke ... Kisi wakeel se zaroor "
                     f"mashwara karein." if ru else f"Under {cite}, the law provides that ... Consult a lawyer.")
                text = "```json\n" + json.dumps({"question": q, "answer": a, "citations": [cite],
                                                  "verdict": "Enforceable", "decision": "Petition Dismissed"}) + "\n```"
            outs.append({"text": text, "finish_reason": "stop", "prompt_tokens": self.n_tokens(p),
                         "output_tokens": 60})
        return outs


def make_backend(name, model_key, max_model_len):
    return DummyBackend(model_key, max_model_len) if name == "dummy" else VLLMBackend(model_key, max_model_len)


# =========================================================================== shared loop
def fit_messages(backend, messages, max_tokens):
    """Render the chat prompt; if it is too long, trim the longest <<< >>> block from its middle."""
    messages = [dict(m) for m in messages]
    truncated = False
    for _ in range(8):
        prompt = backend.render(messages)
        if backend.n_tokens(prompt) + max_tokens <= backend.max_model_len - 16:
            return prompt, truncated
        user = messages[-1]["content"]
        blocks = list(re.finditer(r"<<<\n(.*?)\n>>>", user, re.S))
        if not blocks:
            break
        b = max(blocks, key=lambda m: len(m.group(1)))
        words = b.group(1).split()
        keep = int(len(words) * 0.8)
        if keep < 100:
            break
        new = " ".join(words[:keep // 2 + keep // 4]) + " [...] " + " ".join(words[-(keep // 4):])
        messages[-1]["content"] = user[:b.start(1)] + new + user[b.end(1):]
        truncated = True
    return backend.render(messages), truncated


def run_items(backend, items, out_path, batch, max_hours, make_row, label, retry=False):
    """items: list of (item_id, messages, sampling dict, extra fields). Appends rows to out_path.
    retry=True: rows whose 'problems' list is not empty are generated once more with another seed, and the
    better of the two tries is kept."""
    done = {r.get("item_id") for r in read_jsonl(out_path)}
    todo = [it for it in items if it[0] not in done]
    print(f"[{label}] {len(items)} items, {len(done & {it[0] for it in items})} already done, {len(todo)} to run",
          flush=True)
    t0 = time.time()
    for b in range(0, len(todo), batch):
        if (time.time() - t0) / 3600 > max_hours:
            print(f"[{label}] time limit of {max_hours} h reached; stopping cleanly. Rerun to continue.", flush=True)
            return False
        chunk = todo[b:b + batch]
        prompts, truncs = [], []
        for _, messages, sp, _ in chunk:
            p, tr = fit_messages(backend, messages, sp["max_tokens"])
            prompts.append(p)
            truncs.append(tr)
        tb = time.time()
        outs = backend.run(prompts, [sp for _, _, sp, _ in chunk])
        rows = [make_row(it, o, tr) for it, o, tr in zip(chunk, outs, truncs)]
        if retry:
            redo = [i for i, r in enumerate(rows) if r.get("problems")]
            if redo:
                sps = [dict(chunk[i][2], seed=(chunk[i][2]["seed"] + 7919) % (2 ** 31)) for i in redo]
                outs2 = backend.run([prompts[i] for i in redo], sps)
                fixed = 0
                for i, o in zip(redo, outs2):
                    r2 = make_row(chunk[i], o, truncs[i])
                    first = rows[i]["problems"]
                    keep = r2 if len(r2["problems"]) <= len(first) else rows[i]
                    keep["attempts"], keep["first_try_problems"] = 2, first
                    rows[i] = keep
                    fixed += not keep["problems"]
                print(f"[{label}] retried {len(redo)} with problems; {fixed} fixed on the second try", flush=True)
        append_jsonl(out_path, rows)
        n_done = b + len(chunk)
        rate = len(chunk) / max(1e-6, time.time() - tb)
        eta = (len(todo) - n_done) / max(1e-6, rate) / 3600
        print(f"[{label}] {n_done}/{len(todo)} saved  ({rate:.2f} items/s, ~{eta:.1f} h left)", flush=True)
    print(f"[{label}] finished.", flush=True)
    return True


# =========================================================================== generate
def cmd_generate(a):
    prompts = read_jsonl(a.prompts)
    if a.limit:
        prompts = prompts[:a.limit]
    backend = make_backend(a.backend, a.model, a.max_model_len)

    items = []
    for p in prompts:
        sp = {"temperature": a.temperature, "top_p": 0.9, "max_tokens": int(p.get("max_tokens", 800)),
              "seed": zlib.crc32(p["prompt_id"].encode()) % (2 ** 31)}
        items.append((p["prompt_id"], p["messages"], sp, p))

    def make_row(it, o, tr):
        p = it[3]
        parsed = parse_json(o["text"])
        return {"item_id": p["prompt_id"], "prompt_id": p["prompt_id"], "model": a.model,
                "qa_type": p["qa_type"], "language": p["language"], "raw": o["text"], "parsed": parsed,
                "parse_ok": parsed is not None, "skipped": bool(parsed and parsed.get("skip")),
                "finish_reason": o["finish_reason"], "truncated": tr,
                "problems": quality_problems(p, parsed, o["finish_reason"]), "attempts": 1,
                "prompt_tokens": o["prompt_tokens"], "output_tokens": o["output_tokens"]}

    finished = run_items(backend, items, a.out, a.batch, a.max_hours, make_row, f"generate {a.model}",
                         retry=not a.no_retry)
    summarize_generations(a.out, prompts)
    sys.exit(0 if finished else 3)


# =========================================================================== judge
def cmd_judge(a):
    prompts = {p["prompt_id"]: p for p in read_jsonl(a.prompts)}
    gens = read_jsonl(a.generations)
    items = []
    for g in gens:
        q = (g.get("parsed") or {})
        if not g.get("parse_ok") or q.get("skip") or not q.get("question") or not q.get("answer"):
            continue
        p = prompts.get(g["prompt_id"])
        if not p:
            continue
        lang_rule = ("Also: the question and answer must be in Roman Urdu (Urdu in Latin letters, no Urdu script); "
                     "if not, give at most 2.\n" if p["language"] == "Roman Urdu" else "")
        user = JUDGE_GENERATED.format(cite="; ".join(p.get("cite") or []) or "judgment " + p["source_ids"][0],
                                      source=p["source_text"], question=q["question"], answer=q["answer"],
                                      lang_rule=lang_rule)
        items.append((g["prompt_id"], [{"role": "system", "content": JUDGE_SYSTEM},
                                       {"role": "user", "content": user}], None, {"kind": "generated"}))
    if a.template:
        for r in read_jsonl(a.template):
            if r.get("qa_type") != "legal_issue":
                continue
            user = JUDGE_TEMPLATE_ISSUE.format(jid=r["source_ids"][0], source=r["source_text"],
                                               question=r["question"], answer=r["answer"])
            items.append((r["qa_id"], [{"role": "system", "content": JUDGE_SYSTEM},
                                       {"role": "user", "content": user}], None, {"kind": "template"}))
    if a.limit:
        items = items[:a.limit]
    sp = {"temperature": 0.0, "top_p": 1.0, "max_tokens": 160, "seed": 0}
    items = [(i, m, sp, x) for i, m, _, x in items]
    backend = make_backend(a.backend, a.model, a.max_model_len)

    def make_row(it, o, tr):
        parsed = parse_json(o["text"]) or {}
        score = parsed.get("score")
        try:
            score = int(score)
        except (TypeError, ValueError):
            m = re.search(r"\b([1-5])\b", o["text"])
            score = int(m.group(1)) if m else None
        return {"item_id": it[0], "kind": it[3]["kind"], "judge_model": a.model, "score": score,
                "reason": parsed.get("reason", ""), "raw": o["text"], "truncated": tr}

    finished = run_items(backend, items, a.out, a.batch, a.max_hours, make_row, f"judge {a.model}")
    rows = read_jsonl(a.out)
    by = defaultdict(Counter)
    for r in rows:
        by[r["kind"]][r["score"]] += 1
    for kind, c in by.items():
        n = sum(c.values())
        keep = sum(v for s, v in c.items() if s is not None and s >= 4)
        print(f"[judge] {kind}: {n} scored, score>=4: {keep} ({keep / max(1, n):.0%}), distribution {dict(sorted(c.items(), key=lambda x: (x[0] is None, x[0])))}")
    sys.exit(0 if finished else 3)


# =========================================================================== checks / compare
def words(s):
    return re.findall(r"[a-z']+", (s or "").lower())


def language_ok(language, q, a):
    text = f"{q} {a}"
    if URDU_SCRIPT.search(text):
        return False
    markers = sum(1 for w in words(text) if w in ROMAN_MARKERS)
    n = max(1, len(words(text)))
    if language == "Roman Urdu":
        return markers >= 4 and markers / n >= 0.08
    return markers / n < 0.05


def cite_ok(prompt, answer):
    cites = prompt.get("cite") or []
    if not cites:
        return None
    m = re.match(r"(Section|Article)\s+(\w+)", cites[0])
    if not m:
        return None
    return bool(re.search(rf"\b{m.group(1)}\s+{re.escape(m.group(2))}\b", answer or "", re.I))


def hindi_words(text):
    return {w for w in words(text) if w in HINDI_WORDS}


def repetitive(text, n=5, times=4):
    """True if some run of n words appears `times` or more times (a generation loop)."""
    w = re.findall(r"\w+", (text or "").lower())
    if len(w) < n * times:
        return False
    return Counter(tuple(w[i:i + n]) for i in range(len(w) - n + 1)).most_common(1)[0][1] >= times


RULING_VERDICTS = VERDICTS_7 | {"Disposed With Directions"}
RULING_KEYS = ("facts", "findings_of_fact", "applicable_law", "reasoning", "verdict", "remedy", "key_holding")
# THIS court's decision showing up in the facts summary (lower-court history is allowed)
FACTS_LEAK = re.compile(
    r"\b(this|the present|the instant)\s+(court|petition|appeal|application|revision|case|bench)\b[^.]{0,80}?"
    r"\b(allow|dismiss|accept|acquit|convict|grant|refus|reject|quash|set aside|remand|uph[eo]ld|disposed)"
    r"|\bhereby\b|\bwe (allow|dismiss|accept|grant|hold|find)\b", re.I)


def ruling_source(p):
    """The judgment excerpt inside the prompt (between <<< >>> markers)."""
    user = p["messages"][-1]["content"]
    return " ".join(re.findall(r"<<<\n(.*?)\n>>>", user, re.S))


def ruling_problems(p, parsed, finish_reason):
    """Checks for an extracted ruling (judge-simulation data, scripts/10_prepare_ruling_prompts.py)."""
    probs = []
    empty = [k for k in RULING_KEYS if k != "applicable_law" and not str(parsed.get(k) or "").strip()]
    if empty or "applicable_law" not in parsed:
        return ["empty"]
    if finish_reason == "length":
        probs.append("cut_off")
    if parsed.get("verdict") not in RULING_VERDICTS:
        probs.append("label")
    facts, reasoning = str(parsed["facts"]), str(parsed["reasoning"])
    if not 40 <= len(facts.split()) <= 260:
        probs.append("facts_length")
    if len(reasoning.split()) < 25:
        probs.append("too_short")
    if FACTS_LEAK.search(facts):
        probs.append("facts_leak")
    law = parsed.get("applicable_law")
    law = law if isinstance(law, list) else [law] if law else []
    src = ruling_source(p)
    for item in law:
        m = re.search(r"\b(\d+[A-Za-z]?(?:-[A-Za-z])?)\b", str(item))
        if m and not re.search(rf"\b{re.escape(m.group(1))}\b", src):
            probs.append("law_not_in_text")
            break
    if URDU_SCRIPT.search(facts + reasoning):
        probs.append("urdu_script")
    if repetitive(facts) or repetitive(reasoning):
        probs.append("repetition")
    return probs


def quality_problems(p, parsed, finish_reason):
    """Automatic checks on one generated pair; an empty list means it passed. A model 'skip' is not a problem."""
    if parsed is None:
        return ["json"]
    if parsed.get("skip"):
        return []
    if p.get("qa_type") == "ruling":
        return ruling_problems(p, parsed, finish_reason)
    q, a = str(parsed.get("question") or ""), str(parsed.get("answer") or "")
    if not q.strip() or not a.strip():
        return ["empty"]
    probs = []
    if finish_reason == "length":
        probs.append("cut_off")
    if URDU_SCRIPT.search(q + a):
        probs.append("urdu_script")
    elif not language_ok(p["language"], q, a):
        probs.append("language")
    if p["language"] == "Roman Urdu" and len(hindi_words(q + " " + a)) >= 2:
        probs.append("hindi_words")
    if repetitive(q) or repetitive(a):
        probs.append("repetition")
    if p["qa_type"] == "contract_analysis":
        if parsed.get("verdict") not in VERDICTS_6:
            probs.append("label")
        if len(a.split()) < 35:
            probs.append("too_short")
    if p["qa_type"] == "judicial_reasoning" and parsed.get("decision") not in VERDICTS_7:
        probs.append("label")
    # statute_explain questions already name the provision ("Explain Section 73 of ..."), so the answer may say
    # "this section" instead of repeating it: the citation counts if it is in the question or the answer
    cited_in = q + " " + a if p["qa_type"] == "statute_explain" else a
    if cite_ok(p, cited_in) is False:
        probs.append("no_citation")
    return probs


def check_row(g, p):
    q = g.get("parsed") or {}
    res = {"parse_ok": g.get("parse_ok", False), "skipped": bool(q.get("skip")),
           "has_qa": bool(q.get("question") and q.get("answer")), "finish_length": g.get("finish_reason") == "length",
           "retried": g.get("attempts", 1) > 1}
    probs = quality_problems(p, parse_json(g.get("raw")) if g.get("raw") else g.get("parsed"),
                             g.get("finish_reason"))
    res["clean"] = not probs
    res["_problems"] = probs
    if res["has_qa"]:
        res["answer_words"] = len(str(q["answer"]).split())
        res["language_ok"] = language_ok(p["language"], str(q["question"]), str(q["answer"]))
        res["cite_ok"] = cite_ok(p, str(q["answer"]))
        if p["qa_type"] == "contract_analysis":
            res["label_ok"] = q.get("verdict") in VERDICTS_6
        if p["qa_type"] == "judicial_reasoning":
            res["label_ok"] = q.get("decision") in VERDICTS_7
            res["agrees_rule_verdict"] = q.get("decision") == (p.get("meta") or {}).get("rule_verdict")
    return res


def summarize_generations(path, prompts):
    pmap = {p["prompt_id"]: p for p in prompts}
    rows = [g for g in read_jsonl(path) if g["prompt_id"] in pmap]
    stats = aggregate(rows, pmap)
    print(format_stats(os.path.basename(path), stats))


def aggregate(rows, pmap):
    agg = defaultdict(list)
    for g in rows:
        c = check_row(g, pmap[g["prompt_id"]])
        agg["_problems"].extend(c.pop("_problems"))
        for k, v in c.items():
            if v is not None:
                agg[k].append(v)
        agg["output_tokens"].append(g.get("output_tokens", 0))
    return agg


def format_stats(name, agg):
    def pct(k):
        v = agg.get(k, [])
        return f"{sum(v) / len(v):.0%} of {len(v)}" if v else "n/a"
    aw = agg.get("answer_words", [])
    return (f"{name}\n  JSON parsed: {pct('parse_ok')}   skipped by model: {pct('skipped')}   "
            f"cut off at max_tokens: {pct('finish_length')}\n"
            f"  language correct: {pct('language_ok')}   provision cited in answer: {pct('cite_ok')}   "
            f"label valid: {pct('label_ok')}   type-7 decision = rule verdict: {pct('agrees_rule_verdict')}\n"
            f"  answer words (mean): {sum(aw) / max(1, len(aw)):.0f}   "
            f"output tokens (mean): {sum(agg['output_tokens']) / max(1, len(agg['output_tokens'])):.0f}\n"
            f"  passed all checks: {pct('clean')}   retried: {pct('retried')}\n"
            f"  problems left: {dict(Counter(agg['_problems']).most_common()) or 'none'}")


def cmd_compare(a):
    prompts = read_jsonl(a.prompts)
    pmap = {p["prompt_id"]: p for p in prompts}
    runs = {os.path.basename(f): {g["prompt_id"]: g for g in read_jsonl(f)} for f in a.files}
    lines = ["PakLex pilot comparison", "=" * 40, ""]
    for name, rows in runs.items():
        lines.append(format_stats(name, aggregate(list(rows.values()), pmap)))
        by_type = defaultdict(list)
        for g in rows.values():
            by_type[g["qa_type"]].append(g)
        for t, gs in sorted(by_type.items()):
            agg = aggregate(gs, pmap)
            ok = agg.get("language_ok", [])
            lines.append(f"    {t:20s} n={len(gs):3d}  usable={sum(agg.get('has_qa', [])):3d}  "
                         f"language ok={sum(ok)}/{len(ok)}")
        lines.append("")
    lines.append("Read the side-by-side file before choosing: Roman Urdu quality and whether answers stay "
                 "inside the SOURCE matter more than these counts.")
    report = "\n".join(lines)
    with open(a.out + ".txt", "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(report)

    md = ["# PakLex pilot: side by side", ""]
    for p in prompts:
        md += [f"## {p['prompt_id']} · {p['qa_type']} · {p['language']}",
               f"**Source:** {'; '.join(p.get('cite') or []) or p['source_ids'][0]}", "",
               "<details><summary>source text</summary>", "", p["source_text"][:3000], "", "</details>", ""]
        for name, rows in runs.items():
            g = rows.get(p["prompt_id"])
            q = (g or {}).get("parsed") or {}
            md.append(f"**{name}**")
            if not g:
                md.append("_not run_")
            elif not g.get("parse_ok"):
                md.append("_could not parse JSON_\n\n```\n" + (g.get("raw") or "")[:1500] + "\n```")
            elif q.get("skip"):
                md.append(f"_skipped: {q.get('reason', '')}_")
            else:
                extra = q.get("verdict") or q.get("decision") or ""
                md.append(f"- **Q:** {q.get('question')}\n- **A:** {q.get('answer')}"
                          + (f"\n- **label:** {extra}" if extra else ""))
            md.append("")
        md.append("---")
    with open(a.out + "_side_by_side.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"\nSaved {a.out}.txt and {a.out}_side_by_side.md")


# =========================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, max_len):
        p.add_argument("--model", choices=sorted(MODELS), default="qwen14")
        p.add_argument("--backend", choices=["vllm", "dummy"], default="vllm")
        p.add_argument("--out", required=True)
        p.add_argument("--batch", type=int, default=500)
        p.add_argument("--max-hours", type=float, default=11.0)
        p.add_argument("--max-model-len", type=int, default=max_len)
        p.add_argument("--limit", type=int, default=0)

    g = sub.add_parser("generate")
    common(g, 4096)
    g.add_argument("--prompts", required=True)
    g.add_argument("--temperature", type=float, default=0.6)
    g.add_argument("--no-retry", action="store_true", help="do not regenerate answers that fail the checks")

    j = sub.add_parser("judge")
    common(j, 6144)
    j.add_argument("--prompts", required=True)
    j.add_argument("--generations", required=True)
    j.add_argument("--template", default="")

    c = sub.add_parser("compare")
    c.add_argument("--prompts", required=True)
    c.add_argument("--files", nargs="+", required=True)
    c.add_argument("--out", required=True)

    a = ap.parse_args()
    {"generate": cmd_generate, "judge": cmd_judge, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
