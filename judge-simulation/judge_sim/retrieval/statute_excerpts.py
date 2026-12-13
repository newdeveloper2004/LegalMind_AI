"""Choose statutory text at provision boundaries instead of truncating mid-clause."""

from __future__ import annotations

import re

from .bm25 import tokenize

_SUBSECTION_START = re.compile(
    r"(?m)(?:^\s*|(?<=[.;])\s+)\[?\((\d+)([a-z]?)\)\]?(?=\s+[A-Z])", re.I,
)
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.?])\s+(?=[A-Z])")


def subsection_excerpt(text: str, query: str, preferred: tuple[str, ...], max_words: int) -> str:
    """Return intact clauses within the budget, or an empty string if they cannot fit."""
    markers = []
    previous = (0, "")
    for match in _SUBSECTION_START.finditer(text):
        number = (int(match[1]), match[2].lower())
        if number > previous:
            markers.append((match, "".join(match.groups()).lower()))
            previous = number

    if markers:
        leading = text[:markers[0][0].start()].strip()
        sections = [
            (number, text[match.start():end].strip())
            for (match, number), end in zip(markers, [m.start() for m, _ in markers[1:]] + [len(text)], strict=True)
        ]
        preferred_passages = [passage for number, passage in sections if number in preferred]
        if preferred and set(preferred).issubset({number for number, _ in sections}):
            passage = "\n[...]\n".join(([leading] if leading else []) + preferred_passages)
            return passage if len(passage.split()) <= max_words else ""
        if len(text.split()) <= max_words:
            return text
        if preferred:
            return ""
        terms = set(tokenize(query))
        options = [f"{leading}\n{part}" if leading else part for _, part in sections]
        return max((part for part in options if len(part.split()) <= max_words),
                   key=lambda part: len(terms.intersection(tokenize(part))), default="")

    if len(text.split()) <= max_words:
        return text
    if preferred:
        return ""
    # Plain sections without recognizable numbered clauses still end on a sentence boundary.
    # Keep any following proviso together with its sentence rather than dropping the exception.
    sentences = _SENTENCE_BOUNDARY.split(text)
    selected: list[str] = []
    count = 0
    for sentence in sentences:
        total = count + len(sentence.split())
        if total > max_words:
            if sentence.casefold().startswith(("provided", "[provided")):
                return ""
            break
        selected.append(sentence)
        count = total
    return " ".join(selected)
