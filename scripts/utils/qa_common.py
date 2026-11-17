"""Shared helpers for the Q&A scripts (06 template pairs, 07 AI prompts, 08 validation)."""

import csv
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "output"
QA_DIR = OUT / "qa"
JUDGMENTS = OUT / "court_judgments" / "cleaned_judgments.jsonl"
STATUTES = OUT / "statutes" / "all_statutes.csv"
ARTICLES = OUT / "constitution" / "constitution_articles.csv"
SCHEDULES = OUT / "constitution" / "constitution_schedules.csv"

CONSTITUTION = "Constitution of Pakistan 1973"

# Priority Acts as they are named in all_statutes.csv (PRIORITY_ACTS in script 02,
# minus the three that are not on the federal Pakistan Code).
PRIORITY_ACTS = {
    "Contract Act 1872", "Pakistan Penal Code 1860", "Code of Civil Procedure 1908",
    "Code of Criminal Procedure 1898", "Transfer of Property Act 1882", "Specific Relief Act 1877",
    "Companies Act 2017", "Payment of Wages Act 1936", "Muslim Family Laws Ordinance 1961",
    "Income Tax Ordinance 2001", "Sales Tax Act 1990", "Limitation Act 1908", "Registration Act 1908",
    "Stamp Act 1899", "Sale of Goods Act 1930", "Partnership Act 1932", "Negotiable Instruments Act 1881",
    "Arbitration Act 1940", "Industrial Relations Act 2012", "Employees' Old-Age Benefits Act 1976",
    "Factories Act 1934", "Workmen's Compensation Act 1923", "Dissolution of Muslim Marriages Act 1939",
    "Guardians and Wards Act 1890", "The Family Courts Act 1964", "Child Marriage Restraint Act 1929",
    "Qanun-e-Shahadat Order 1984", "Prevention of Electronic Crimes Act 2016", "Anti-Terrorism Act 1997",
    "Securities and Exchange Commission of Pakistan Act 1997", "Federal Excise Act 2005",
}

csv.field_size_limit(10 ** 9)


def norm(text):
    """Normalise PDF artefacts: NBSP, soft hyphens, zero-width chars, repeated spaces."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    text = re.sub(r"[­​-‏﻿]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def strip_brackets(title):
    """'[Majlis-e-Shoora (Parliament)]' -> 'Majlis-e-Shoora (Parliament)' (amendment brackets)."""
    return norm(re.sub(r"[\[\]]", "", title or "")).strip(" .:;-—")


def clean_chapter(chapter):
    """'Chapter XXXI - Of Appeals1' -> 'Chapter XXXI - Of Appeals' (footnote markers)."""
    chapter = re.sub(r"(?<=[a-z\)])\d+\b", "", norm(chapter))
    return chapter.strip(" -")


def cap_words(text, n):
    words = text.split()
    return text if len(words) <= n else " ".join(words[:n]) + " ..."


def provision_label(act, number):
    """'Section 73' for most Acts, 'Article 17' for the Qanun-e-Shahadat Order."""
    return f"Article {number}" if act == "Qanun-e-Shahadat Order 1984" else f"Section {number}"


def read_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))
