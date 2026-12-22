"""Rebuild resources/drug_names.txt from RxNorm. Only needed to refresh the list.

Needs `pip install wordfreq`. The allow/deny words were chosen from general knowledge and
from the train/valid notes only.
"""
import _path  # noqa: F401
import re

import requests
from wordfreq import zipf_frequency

from scribe.drugs import DRUG_FILE

URL = "https://rxnav.nlm.nih.gov/REST/displaynames.json"
COMMON_WORD_CUTOFF = 3.0  # Zipf scale: words at or above this are everyday English

ALLOW = """aspirin ibuprofen insulin penicillin morphine steroid steroids antibiotic antibiotics
statin melatonin multivitamin multivitamins celestone excedrin nsaid nsaids inhaler
anti-inflammatory anti-inflammatories immunosuppressant immunosuppressants testosterone
albuterol tylenol codeine viagra botox xanax""".split()
DENY = """creatinine aldosterone barium chromium preop tact folate caffeine nicotine cholesterol
glucose glutamate bilirubin albumin hemoglobin thyroxine latex pollen""".split()

terms = requests.get(URL, timeout=60).json()["displayTermsList"]["term"]
single = {t.lower() for t in terms if re.fullmatch(r"[A-Za-z][A-Za-z\-]{3,}", t)}
kept = {w for w in single if zipf_frequency(w, "en") < COMMON_WORD_CUTOFF}
kept = sorted((kept | set(ALLOW)) - set(DENY))

DRUG_FILE.parent.mkdir(exist_ok=True)
header = "# Single-word names from RxNorm (courtesy of the U.S. National Library of Medicine), filtered.\n"
DRUG_FILE.write_text(header + "\n".join(kept) + "\n", encoding="utf-8")
print(f"{len(single)} single-word RxNorm names -> {len(kept)} kept")
