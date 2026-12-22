"""The 5-field output contract and the validators used to score model output."""
import json
import re

from pydantic import BaseModel, ConfigDict, StrictStr, ValidationError, field_validator

FIELDS = ["chief_complaint", "history", "medications", "assessment", "plan"]
MISSING = "None mentioned"


class ClinicalNote(BaseModel):
    """Exactly five non-empty string fields; anything extra is rejected."""

    model_config = ConfigDict(extra="forbid")

    chief_complaint: StrictStr
    history: StrictStr
    medications: StrictStr
    assessment: StrictStr
    plan: StrictStr

    @field_validator("*")
    @classmethod
    def not_blank(cls, value):
        if not value.strip():
            raise ValueError("field must not be blank")
        return value


def validate_strict(text):
    """Return the note as a dict, or None. No repair: this is the headline metric."""
    try:
        return ClinicalNote.model_validate(json.loads(text)).model_dump()
    except (json.JSONDecodeError, ValidationError, TypeError):
        return None


def _flatten(value):
    """Text of any JSON value, ignoring nested key names."""
    if isinstance(value, dict):
        return " ".join(_flatten(v) for v in value.values())
    if isinstance(value, list):
        return " ".join(_flatten(v) for v in value)
    return "" if value is None else str(value)


def parse_lenient(text):
    """Accept Markdown fences and nested values, as long as all five fields are present.

    The base model usually gives the right fields in the wrong shape. This keeps the comparison
    fair by scoring its content separately from its formatting.
    """
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    try:
        data = json.loads(match.group(0)) if match else None
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or any(field not in data for field in FIELDS):
        return None
    return {field: _flatten(data[field]).strip() or MISSING for field in FIELDS}


def to_json(note):
    """Canonical single-line JSON, always in the same key order."""
    return json.dumps({field: note[field] for field in FIELDS}, ensure_ascii=False)
