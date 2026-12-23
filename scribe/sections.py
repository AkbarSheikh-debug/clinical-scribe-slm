"""Joining the five one-field answers of section-by-section generation into one note."""
import json

from scribe.schema import FIELDS, to_json


def merge_sections(parts):
    """Join five one-field answers into one note. A part that cannot be read makes the note invalid."""
    try:
        note = {field: json.loads(part["output"])[field] for field, part in zip(FIELDS, parts)}
        assert all(isinstance(value, str) for value in note.values())
        output = to_json(note)
    except (json.JSONDecodeError, KeyError, TypeError, AssertionError):
        output = "\n".join(part["output"] for part in parts)
    return {"output": output, "output_tokens": sum(p["output_tokens"] for p in parts),
            "truncated": any(p["truncated"] for p in parts)}
