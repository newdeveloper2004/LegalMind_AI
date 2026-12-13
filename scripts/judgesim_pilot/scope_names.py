"""Verified validation aliases for party-specific remedy scoring; never sent to inference."""
import re
from pathlib import Path

FILE = Path(__file__).with_name("verified_scope_names.json")

def normalize(text):
    return " ".join(re.findall(r"[^\W_]+",text.casefold()))

def claimant_part(scope):
    return re.split(r"\s+(?:v(?:s)?\.?|versus|against|opposed by)\s+",scope, maxsplit=1, flags=re.I)[0]

def alias_group(decisions, record):
    """Each member of a collective target needs an identified disposition."""
    if not record:
        return []
    found = []
    for alternatives in record["members"]:
        member = [d for d in decisions if any(
            f" {normalize(name)} " in f" {normalize(claimant_part(d.scope))} " for name in alternatives)]
        if not member:
            return []
        found.append(member)
    return found
