"""MTS-Dialog (CC BY 4.0): short simulated conversations, each summarised as one note section.

Used only as extra training data. Each section is mapped to one of the five fields and passed through
the same transcript-support rules as the ACI-Bench targets.
"""
import csv
import hashlib
import re
import urllib.request

from scribe.grounding import ground_note
from scribe.schema import FIELDS, MISSING
from scribe.utils import ROOT

# Exam, lab, imaging, procedure and emergency-course sections have no field in this schema.
SECTION_TO_FIELD = {
    "CC": "chief_complaint",
    **dict.fromkeys(["GENHX", "PASTMEDICALHX", "FAM/SOCHX", "PASTSURGICAL", "ALLERGY", "ROS", "GYNHX",
                     "OTHER_HISTORY", "IMMUNIZATIONS"], "history"),
    "MEDICATIONS": "medications",
    **dict.fromkeys(["ASSESSMENT", "DIAGNOSIS"], "assessment"),
    **dict.fromkeys(["PLAN", "DISPOSITION"], "plan"),
}
SPEAKER = re.compile(r"^(Doctor|Patient|Guest_family|Guest_clinician)\s*:\s*", re.MULTILINE)


def _file(cfg):
    """Download the pinned CSV once and check that it is the expected one."""
    source = cfg["dataset"]["mts"]
    path = ROOT / "data" / "raw" / "mts_dialog_train.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(source["url"].format(revision=source["revision"]), path)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == source["sha256"], f"unexpected content in {path}"
    return path


def load_mts(cfg):
    """Rows of {sample_id, dialogue, field, text} in the speaker format ACI-Bench uses."""
    rows = []
    with open(_file(cfg), encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            field = SECTION_TO_FIELD.get(row["section_header"])
            if not field:
                continue
            dialogue = SPEAKER.sub(lambda m: f"[{m[1].split('_')[0].lower()}] ", row["dialogue"].replace("\r", ""))
            note = {**dict.fromkeys(FIELDS, MISSING), field: " ".join(row["section_text"].split()) or MISSING}
            text = ground_note(note, dialogue)[0][field]
            if text != MISSING:
                rows.append({"sample_id": f"mts::{row['ID']}", "dialogue": dialogue, "field": field, "text": text})
    return rows
