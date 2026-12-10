"""Text helpers shared by index building and querying."""

import re

# Small English stop list (legal words such as "section", "court", "act" are kept: they matter for search).
STOP = set("""a an and are as at be been but by for from had has have he her his i if in into is it its of on or
our she so such that the their them then there these they this those to was we were which who whom will with
would you your shall may said""".split())

_TOKEN = re.compile(r"[a-z0-9]+(?:[-/][a-z0-9]+)*")
_SUFFIX = re.compile(r"(?:ing|edly|ed|es|s)$")


def _stem(w):
    """Very light suffix stripping (PyStemmer's DLL is blocked on this PC); numbers are kept as they are."""
    if w.isdigit() or len(w) <= 4:
        return w
    return _SUFFIX.sub("", w) or w


def bm25_tokens(text):
    """Lower-case word tokens for BM25. Keeps legal references whole: '302-b', 'a/2' and '10a' stay one token."""
    out = []
    for w in _TOKEN.findall(str(text).lower()):
        if w in STOP:
            continue
        if "-" in w:
            w = w.replace("-e-", "-i-")          # qatl-e-amd == qatl-i-amd, zina-bil-jabr etc.
            out.append(w)                        # whole term ...
            out.extend(_stem(p) for p in w.split("-") if p not in STOP and len(p) > 1)  # ... and its parts
            continue
        out.append(_stem(w))
    return out
