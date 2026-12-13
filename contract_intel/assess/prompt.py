"""Prompt builder and tolerant JSON parser for the LLM assessor (signal B). The LLM never sees the rules rating."""
import json, re

SYSTEM = ("You are a contract-risk analyst for Pakistani law. Using only the clause and the retrieved statute sections, "
          "return one JSON object and nothing else. Cite only the section ids listed under RETRIEVED SECTIONS. "
          "This is informational analysis, not legal advice.")

def build_user(clause_text, clause_type, sections):
    secs = "\n".join(f"[{s['id']}] ({s['act']} s.{s['section_no']}) " + " ".join(s["text"].split()[:90]) for s in sections) or "(none)"
    return (f"CLAUSE (likely type: {clause_type or 'unknown'}):\n{clause_text}\n\nRETRIEVED SECTIONS:\n{secs}\n\n"
            'Return JSON with keys: "risk" (Critical, Warning or Safe), "explanation" (at most 60 words, plain language), '
            '"quote" (at most 25 words copied exactly from the clause that justify the rating), '
            '"citations" (list of section ids from RETRIEVED SECTIONS, may be empty), '
            '"safer_alternative" (at most 70 words if risk is Critical, otherwise an empty string).')

def build_messages(clause_text, clause_type, sections):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": build_user(clause_text, clause_type, sections)}]

def parse_json(raw):
    """Tolerant: take the first '{' to the last '}', retry with light repairs. Returns dict or None."""
    if not raw: return None
    a, b = raw.find("{"), raw.rfind("}")
    if a < 0 or b <= a: return None
    s = raw[a:b + 1]
    for cand in (s, re.sub(r",\s*([}\]])", r"\1", s), s.replace("\n", " ")):
        try:
            d = json.loads(cand)
            return d if isinstance(d, dict) else None
        except Exception:
            pass
    return None
