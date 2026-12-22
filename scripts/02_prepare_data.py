"""Build data/processed/{train,valid,test}.jsonl and report how the targets were made."""
import _path  # noqa: F401
import hashlib
from collections import Counter

from scribe.data import add_targets, load_rows
from scribe.schema import FIELDS, MISSING, to_json, validate_strict
from scribe.utils import ROOT, load_config, write_json, write_jsonl

cfg = load_config()
report = {"parser_sha256": {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest()
                            for f in ("scribe/parser.py", "scribe/grounding.py", "resources/drug_names.txt")}}

for group in ("train", "valid", "test"):
    rows = [add_targets(row) for row in load_rows(cfg, group)]
    excluded = []
    if group == "train":
        # The parser could not separate assessment from plan, so the target would be wrong.
        excluded = [r["sample_id"] for r in rows if "ambiguous_assessment_plan" in r["flags"]]
        rows = [r for r in rows if r["sample_id"] not in excluded]
    for row in rows:
        assert validate_strict(to_json(row["note"])) and validate_strict(to_json(row["grounded_note"]))
    write_jsonl(f"{cfg['paths']['data']}/{group}.jsonl", rows)

    report[group] = {
        "rows": len(rows),
        "excluded": excluded,
        "filled_fields": {f: sum(r["note"][f] != MISSING for r in rows) for f in FIELDS},
        "parser_flags": dict(Counter(flag for r in rows for flag in r["flags"])),
        "notes_with_unsupported_facts": sum(bool(r["removed_facts"]) for r in rows),
        "unsupported_facts_by_type": dict(Counter(f["type"] for r in rows for f in r["removed_facts"])),
        "words_before_grounding": sum(len(" ".join(r["note"].values()).split()) for r in rows),
        "words_after_grounding": sum(len(" ".join(r["grounded_note"].values()).split()) for r in rows),
    }
    print(group, report[group])

write_json("results/target_audit.json", report)
