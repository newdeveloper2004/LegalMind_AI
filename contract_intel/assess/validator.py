"""Citation validator: nothing unchecked is shown. Quote must be a substring of the clause; citations must be retrieved ids."""
import re

def _n(s): return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()
RISKS = {"critical": "Critical", "warning": "Warning", "safe": "Safe"}

def validate(clause_text, llm, allowed_ids):
    """llm: parsed dict or None. Returns a cleaned record; never raises."""
    if not llm or str(llm.get("risk", "")).lower() not in RISKS:
        return {"json_valid": False, "risk": None, "explanation": "", "quote": "", "citations": [], "safer_alternative": "",
                "quote_verified": False, "dropped_citations": [], "status": "llm_unavailable"}
    allowed = {a.lower(): a for a in allowed_ids}
    cites = [c for c in (llm.get("citations") or []) if isinstance(c, str)]
    kept = [allowed[c.lower()] for c in cites if c.lower() in allowed]
    dropped = [c for c in cites if c.lower() not in allowed]
    quote = str(llm.get("quote") or "").strip()
    qv = bool(quote) and _n(quote) in _n(clause_text)
    status = "verified" if (qv and not dropped) else "unverified"
    return {"json_valid": True, "risk": RISKS[str(llm["risk"]).lower()], "explanation": str(llm.get("explanation") or "").strip(),
            "quote": quote if qv else "", "citations": kept, "safer_alternative": str(llm.get("safer_alternative") or "").strip(),
            "quote_verified": qv, "dropped_citations": dropped, "status": status}
