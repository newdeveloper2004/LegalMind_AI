"""Match a numbered legal reference to its Act or the Constitution."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import re

from ..schemas import StatuteSection

CONSTITUTION = "Constitution of the Islamic Republic of Pakistan 1973"

_ACT_ALIASES = {
    "Code of Criminal Procedure 1898": ("CrPC", "Criminal Procedure Code", "Criminal Procedure Code 1898"),
    "Code of Civil Procedure 1908": ("CPC", "Civil Procedure Code", "Civil Procedure Code 1908",
                                    "Code of Civil Procedure Code"),
    "Pakistan Penal Code 1860": ("PPC", "Penal Code"),
    "Qanun-e-Shahadat Order 1984": ("QSO", "Qanun e Shahadat", "Qanoon-e-Shahadat Order"),
    "Control of Narcotic Substances Act 1997": ("CNSA", "Control of Narcotics Substances Act"),
    "Anti-Rape (Investigation and Trial) Act 2021": ("Anti-Rape Act", "Anti Rape Investigation & Trial Act"),
    "Pakistan Electronic Media Regulatory Authority Ordinance 2002": ("PEMRA Ordinance",),
    "Regulation of Generation Transmission and Distribution of Electric Power Act 1997": ("NEPRA Act",),
    "Income Tax Ordinance 2001": ("ITO 2001", "ITO"),
    CONSTITUTION: ("Constitution", "Constitution of Pakistan", "Constitution of Pakistan 1973"),
}
_NUMBER = r"\d+[a-z]*(?:-[a-z]+)?"
_SUBSECTION = r"(?:\s*\(\s*[a-z0-9]+\s*\))*"
_JOIN = r"\s*(?:,\s*(?:and\s+)?|/|\band\b\s+|&\s*)(?:(?:ss?|arts?)\.\s*)?"
_NUMBERED = rf"{_NUMBER}{_SUBSECTION}"
_REFERENCE = re.compile(
    rf"(?<!\w)(?P<kind>sections?\s+|u\s*/\s*s\.?\s*|secs?\.?\s+|ss?\.\s*|§{{1,2}}\s*|articles?\s+|arts?\.?\s+)"
    rf"(?P<numbers>{_NUMBERED}(?:{_JOIN}{_NUMBERED})*)"
    rf"|\border\s+(?P<order>[ivxlc]+|\d+)\s*[,]?\s+rules?\s+"
    rf"(?P<rules>{_NUMBERED}(?:{_JOIN}{_NUMBERED})*)",
    re.I,
)
_NUMBER_PARTS = re.compile(rf"({_NUMBER})({_SUBSECTION})", re.I)
_ROMAN_VALUES = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}


def normalize_alias(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", name.casefold()).strip()


def _order_number(value: str) -> int:
    if value.isdigit():
        return int(value)
    digits = [_ROMAN_VALUES[c] for c in value.upper()]
    return sum(-left if left < right else left for left, right in zip(digits, digits[1:] + [0]))


@dataclass(frozen=True)
class LegalReference:
    section: StatuteSection
    subsections: tuple[str, ...] = ()


class LegalReferenceLookup:
    def __init__(self, sections: list[StatuteSection]):
        self.by_act = defaultdict(lambda: defaultdict(list))
        # Store every target of a short title so ambiguous versions cannot silently overwrite each other.
        self.aliases = defaultdict(set)
        for section in sections:
            act = section.act_name
            number = section.section_number.casefold().removeprefix("article ").replace(" ", "")
            self.by_act[act][number].append(section)
            for alias in (act, re.sub(r"\s+\d{4}$", "", act), *_ACT_ALIASES.get(act, ())):
                self.aliases[normalize_alias(alias)].add(act)
        aliases = sorted(filter(None, self.aliases), key=len, reverse=True)
        if aliases:
            self.alias_pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, aliases)) + r")\b")
        else:
            self.alias_pattern = None

    def mentioned_acts(self, text: str) -> set[str]:
        if self.alias_pattern is None:
            return set()
        return {act for match in self.alias_pattern.finditer(normalize_alias(text))
                if len(self.aliases[match.group()]) == 1 for act in self.aliases[match.group()]}

    def find(self, text: str, legal_area: str = "") -> list[LegalReference]:
        for alias, spelling in (("CrPC", r"Cr\.\s*P\.\s*C\.?"),
                                ("CPC", r"C\.\s*P\.\s*C\.?"),
                                ("PPC", r"P\.\s*P\.\s*C\.?")):
            text = re.sub(r"\b" + spelling, alias, text, flags=re.I)
        text = re.sub(r"(?i)(\b(?:section|u\s*/\s*s)\s*9)-([bc])(?=\s|/|,)", r"\1(\2)", text)
        found = []
        # A reference may share its Act with adjacent numbered references in the same sentence.
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])|\n\s*\n", text):
            aliases = list(self.alias_pattern.finditer(normalize_alias(sentence))) if self.alias_pattern else []
            for match in _REFERENCE.finditer(sentence):
                if aliases:
                    start = len(normalize_alias(sentence[:match.start()]))
                    end = len(normalize_alias(sentence[:match.end()]))
                    def distance(alias: re.Match[str]) -> tuple[int, bool]:
                        return max(start - alias.end(), alias.start() - end, 0), alias.end() <= start
                    closest = min(aliases, key=distance)
                    acts = self.aliases[closest.group()]
                elif (match["kind"] or "").casefold().startswith("art") and (
                    "constitution" in legal_area.casefold() or len(sentence.strip()) <= len(match[0]) + 1
                ):
                    acts = {CONSTITUTION}
                else:
                    continue
                for item in re.split(_JOIN, match["numbers"] or match["rules"], flags=re.I):
                    parts = _NUMBER_PARTS.fullmatch(item.strip())
                    if parts is None:
                        continue
                    number, suffix = parts.groups()
                    key = number.casefold()
                    if match["order"]:
                        key = f"o{_order_number(match['order'])}-r{key}"
                    hits = {
                        section.section_id: section
                        for act in acts for section in self.by_act[act][key]
                        if section.act_name != CONSTITUTION or (match["kind"] or "").casefold().startswith("art")
                    }
                    if len(hits) == 1:
                        # Keep the containing subsection intact, including any nested paragraph or proviso.
                        subsections = tuple(re.findall(r"\(\s*([a-z0-9]+)\s*\)", suffix.casefold())[:1])
                        found.append(LegalReference(next(iter(hits.values())), subsections))
        return found
