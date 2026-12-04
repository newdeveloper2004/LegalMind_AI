"""Answer checks, ported unchanged from the evaluation notebook (notebooks/legalmind_eval_kaggle.ipynb) so the app
measures exactly what the evaluation measured."""

import re

VERDICTS = ["Petition Dismissed", "Petition Accepted", "Appeal Dismissed", "Appeal Allowed", "Acquitted", "Convicted",
            "Case Remanded", "Order Modified", "Disposed With Directions"]
SECTIONS = ["findings of fact", "applicable law", "reasoning", "verdict", "remedy"]
SECTION_TITLES = ["Findings of fact", "Applicable law", "Reasoning", "Verdict", "Remedy"]
ABSTAIN = re.compile(r"do(es)? not (cover|contain|answer|address|mention|provide)|cannot answer|can't answer|"
                     r"not (covered|answered|addressed) (in|by) the (provided )?sources|no (relevant )?information", re.I)


def norm(s):
    return " ".join(str(s).lower().strip().strip(" .\"'").split())


def parse_verdict(text):
    m = re.search(r"verdict\s*:\s*([^\n]+)", str(text), re.I)
    if not m:
        return "NONE"
    v = norm(m.group(1))
    for c in VERDICTS:
        if norm(c) == v:
            return c
    for c in VERDICTS:
        if norm(c) in v:
            return c
    return "OTHER"


def sections_ok(text):
    return all(re.search(rf"(^|\n)\s*\**{s}\**\s*:", str(text), re.I) for s in SECTIONS)


def split_sections(text):
    """{'Findings of fact': '...', ...} for the five ruling sections (missing ones are absent)."""
    pat = re.compile(r"(?:^|\n)\s*\**(" + "|".join(SECTION_TITLES) + r")\**\s*:\s*", re.I)
    parts = pat.split(str(text))
    out = {}
    for i in range(1, len(parts) - 1, 2):
        title = next(t for t in SECTION_TITLES if t.lower() == parts[i].lower())
        out[title] = parts[i + 1].strip()
    return out


def refs(text):
    """Statute references cited in a text: 'Section 302', 'section 9(c)', 'Article 199', 's.497' -> {'s302','a199',...}."""
    out = set()
    for kind, num in re.findall(r"\b(sections?|ss?\.|articles?|art\.)\s*(\d+[a-z]?(?:-[a-z])?)", str(text), re.I):
        out.add(("a" if kind.lower().startswith("a") else "s") + num.lower())
    return out


def ungrounded(pred, prompt_text):
    """Cited references that do not appear anywhere in the question/sources (possible hallucination)."""
    return sorted(refs(pred) - refs(prompt_text))


def is_abstain(text):
    return bool(ABSTAIN.search(str(text)))


def ref_label(r):
    return ("Article " if r[0] == "a" else "Section ") + r[1:].upper()
