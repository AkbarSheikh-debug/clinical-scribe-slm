"""Loads ACI-Bench and turns each row into the record used by the rest of the project."""
import hashlib
import re

from datasets import load_dataset

from scribe.grounding import drop_denial_lists, ground_note
from scribe.parser import parse_note


def load_rows(cfg, group):
    """Raw rows for 'train', 'valid' or 'test', with official split names kept."""
    ds = cfg["dataset"]
    rows = []
    for subset in ds["subsets"]:
        for split in ds[group]:
            for row in load_dataset(ds["name"], subset, split=split, revision=ds["revision"]):
                rows.append({
                    "sample_id": f"{subset}::{row['encounter_id']}",
                    "subset": subset,
                    "split": split,
                    "dialogue": row["dialogue"],
                    "reference_note": row["note"],
                })
    return rows


def dialogue_hash(dialogue):
    """Hash of the letters and digits only, so formatting cannot hide a duplicate."""
    return hashlib.sha256(re.sub(r"[^a-z0-9]", "", dialogue.lower()).encode()).hexdigest()


def add_targets(row):
    """Add the parsed note, its transcript-supported version, and what was removed."""
    note, flags = parse_note(row["reference_note"])
    grounded, removed = ground_note(note, row["dialogue"])
    return {**row, "note": note, "grounded_note": grounded, "nolists_note": drop_denial_lists(grounded), "flags": flags, "removed_facts": removed}
