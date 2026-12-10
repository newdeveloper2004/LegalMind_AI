"""Load statute sections into [{id, act, section_no, text}]. Uses the PakLex file if given, else the 5-section fallback."""
import os, json, re
import pandas as pd

HERE = os.path.dirname(__file__)
GUESS = {"id": ["section_id", "id", "sec_id", "uid"],
         "act": ["act_name", "act", "act_title", "statute", "title", "short_title"],
         "section_no": ["section_number", "section_no", "section_num", "section", "sec_no", "sec", "number"],
         "text": ["text", "section_text", "content", "body", "full_text"]}

def _pick(cols, names):
    low = {c.lower(): c for c in cols}
    return next((low[n] for n in names if n in low), None)

def load_statutes(path=None, colmap=None, act_filter=None):
    """colmap overrides detection, e.g. {'id':'section_id','act':'act_name','section_no':'section_number','text':'text'}.
    act_filter: list of substrings; keep only sections whose act name contains one of them."""
    if not path or not os.path.exists(path):
        print("[statutes] PakLex file not found; using 5-section fallback (s.23, 27, 28, 73, 74 of the Contract Act).")
        return json.load(open(os.path.join(HERE, "fallback_sections.json"), encoding="utf-8"))
    ext = os.path.splitext(path)[1].lower()
    df = pd.read_csv(path) if ext == ".csv" else pd.read_json(path, lines=ext in (".jsonl", ".ndjson"))
    cm = {k: (colmap or {}).get(k) or _pick(df.columns, v) for k, v in GUESS.items()}
    miss = [k for k, v in cm.items() if v is None and k != "id"]
    if miss:
        raise ValueError(f"Could not detect columns {miss}. Columns are {list(df.columns)}. Pass colmap=...")
    out = []
    for i, r in df.iterrows():
        act = str(r[cm["act"]]); sec = str(r[cm["section_no"]]).strip()
        sec = re.sub(r"^(s\.?|section)\s*", "", sec, flags=re.I)
        if act_filter and not any(a.lower() in act.lower() for a in act_filter):
            continue
        sid = str(r[cm["id"]]) if cm["id"] else re.sub(r"\W+", "", act) + "-s" + sec
        txt = str(r[cm["text"]])
        if len(txt.split()) >= 5:
            out.append({"id": sid, "act": act, "section_no": sec, "text": txt})
    print(f"[statutes] loaded {len(out)} sections; columns used: {cm}")
    return out
