"""List possible invented facts in the final model's test notes for a person to review.

The rules only shortlist. The five examples in the README were chosen by reading the full
dialogue of each candidate; they are stored in results/hallucination_examples.json.
"""
import _path  # noqa: F401

from scribe.grounding import note_facts, unheard_denials
from scribe.schema import FIELDS, parse_lenient
from scribe.utils import ROOT, load_config, read_json, read_jsonl, write_json

cfg = load_config()
selected = read_json("results/eval_valid.json")["selection"]["selected"]
rows = {r["sample_id"]: r for r in read_jsonl(f"{cfg['paths']['data']}/test.jsonl")}
candidates = []
for pred in read_jsonl(f"results/predictions/test_{selected}.jsonl"):
    row, note = rows[pred["sample_id"]], parse_lenient(pred["output"])
    if note is None:
        continue
    facts = note_facts(note, row["dialogue"]) + [
        {"field": field, "type": "denial", **found}
        for field in FIELDS for found in unheard_denials(note[field], row["dialogue"])]
    if facts:
        candidates.append({"sample_id": row["sample_id"], "flags": facts})

candidates.sort(key=lambda c: -len(c["flags"]))
write_json("results/hallucination_candidates.json", {"model": selected, "notes_flagged": len(candidates),
                                                      "candidates": candidates})
lines = ["# Possible unsupported facts (machine shortlist, not confirmed)\n"]
for c in candidates:
    lines.append(f"\n## {c['sample_id']}\n")
    lines += [f"- **{f['type']}** `{f['value']}` in *{f['field']}*: {f['sentence']}" for f in c["flags"]]
(ROOT / "results/hallucination_candidates.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"{len(candidates)} of {len(rows)} notes have at least one candidate")
