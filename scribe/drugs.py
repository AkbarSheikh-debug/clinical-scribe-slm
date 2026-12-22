"""Finds drug names in text using RxNorm, the public US National Library of Medicine list.

RxNorm also contains ordinary words ("today", "water"), so common English words are
removed with a word-frequency cut-off. A short allow-list restores drugs that are also
everyday words, and a deny-list removes lab analytes and other non-medications.
The filtered list is stored in resources/drug_names.txt so that runs are reproducible.
"""
import re
from functools import lru_cache

from scribe.utils import ROOT

DRUG_FILE = ROOT / "resources" / "drug_names.txt"


@lru_cache(maxsize=1)
def drug_names():
    lines = DRUG_FILE.read_text(encoding="utf-8").splitlines()
    return frozenset(line.strip() for line in lines if line.strip() and not line.startswith("#"))


def find_drugs(text):
    """Return the set of lower-case drug names mentioned in the text."""
    words = re.findall(r"[a-z][a-z\-]{3,}", text.lower())
    return {word for word in words if word in drug_names()}
