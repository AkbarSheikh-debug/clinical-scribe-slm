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


def validate_cleaned(text):
    """Diagnostic only: remove one outer Markdown fence, then validate strictly."""
    fenced = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", text, flags=re.DOTALL)
    return validate_strict(fenced.group(1) if fenced else text)


def to_json(note):
    """Canonical single-line JSON, always in the same key order."""
    return json.dumps({field: note[field] for field in FIELDS}, ensure_ascii=False)
