"""Rule-based mapping from a free-text ACI-Bench note to the 5-field JSON note.

The rules were written from the train and valid notes only, then frozen. The parser copies
text from the note and never writes new clinical content.

    chief_complaint  CHIEF COMPLAINT, or the first history sentence when there is none
    history          HPI plus medical, surgical, social, family and allergy history
                     (REVIEW OF SYSTEMS is used only when the note has no HPI)
    medications      what the patient takes now: the MEDICATIONS section, or sentences that
                     show an existing drug. New prescriptions belong to `plan`.
    assessment       ASSESSMENT / IMPRESSION, or the reasoning half of a combined section
    plan             PLAN and INSTRUCTIONS, or the action half of a combined section

Physical exam, vitals and results have no field in the 5-key schema, so they are left out.
"""
import re

from scribe.drugs import find_drugs
from scribe.schema import FIELDS, MISSING

# Heading as written in the note -> internal section name.
HEADINGS = {
    "CHIEF COMPLAINT": "cc", "CC": "cc", "REASON FOR VISIT": "cc",
    "HISTORY OF PRESENT ILLNESS": "hpi", "HPI": "hpi",
    "MEDICAL HISTORY": "history", "PAST MEDICAL HISTORY": "history", "PAST HISTORY": "history",
    "SURGICAL HISTORY": "history", "PAST SURGICAL HISTORY": "history",
    "SOCIAL HISTORY": "history", "FAMILY HISTORY": "history", "BIRTH HISTORY": "history",
    "ALLERGIES": "allergies",
    "MEDICATIONS": "medications", "CURRENT MEDICATIONS": "medications",
    "REVIEW OF SYSTEMS": "ros", "ROS": "ros",
    "PHYSICAL EXAM": "exam", "PHYSICAL EXAMINATION": "exam", "EXAM": "exam",
    "VITALS": "exam", "VITALS REVIEWED": "exam", "VITAL SIGNS": "exam",
    "RESULTS": "results",
    "ASSESSMENT": "assessment", "IMPRESSION": "assessment",
    "ASSESSMENT AND PLAN": "assessment_plan", "IMPRESSION AND PLAN": "assessment_plan",
    "PLAN": "plan", "INSTRUCTIONS": "plan", "PROCEDURE": "plan",
}

# Markers inside ASSESSMENT AND PLAN. Reasoning is assessment; every other marker is plan.
MARKER = re.compile(
    r"[-•]?\s*\b(Medical Reasoning|Medical Treatment|Additional Testing|Specialist Referrals?"
    r"|Patient Education and Counseling|Patient Agreements?)\s*:\s*", re.IGNORECASE)

# Not after a title ("Dr.") or a list number ("3.").
SENTENCE_END = re.compile(r"(?<!^\d\.)(?<!\s\d\.)(?<!\bDr\.)(?<!\bMr\.)(?<!\bMs\.)(?<!\bMrs\.)(?<=[.?!])\s+(?=[A-Z]|\d+\.\s+[A-Z])")


def tidy(text):
    return re.sub(r"\s+", " ", text).strip()


def sentences(text):
    """Split on line breaks and sentence ends, keeping titles such as 'Dr.' together."""
    return [s.strip() for line in text.splitlines() for s in SENTENCE_END.split(line) if s.strip()]


def split_sections(note):
    """Return [(section name, heading, text)] in the order they appear in the note."""
    sections, name, heading, lines = [], None, None, []
    for line in note.splitlines():
        key = line.strip().rstrip(":").strip()
        if key in HEADINGS:
            if name:
                sections.append((name, heading, "\n".join(lines).strip()))
            name, heading, lines = HEADINGS[key], key, []
        else:
            lines.append(line)
    if name:
        sections.append((name, heading, "\n".join(lines).strip()))
    return sections


def split_assessment_plan(text):
    """Split a combined section into (assessment, plan) with its explicit markers.

    Problem titles ("1. Hypertension.") go to the assessment and are repeated in the plan so
    that each action keeps its problem. Returns None when the text has no markers.
    """
    if not MARKER.search(text):
        return None
    assessment, plan = [], []
    for block in re.split(r"\n\s*\n", text):
        if not block.strip():
            continue
        pieces = MARKER.split(block)  # [before, marker, body, marker, body, ...]
        title = tidy(pieces[0])
        if title:
            assessment.append(title)
        actions = []
        for marker, body in zip(pieces[1::2], pieces[2::2]):
            target = assessment if marker.lower() == "medical reasoning" else actions
            if tidy(body):
                target.append(tidy(body))
        if actions:
            plan.append(tidy(" ".join(([title] if title else []) + actions)))
    return tidy(" ".join(assessment)), tidy(" ".join(plan))


NOT_CURRENT = re.compile(
    r"\b(allerg\w*|denies|reaction to|to itch|not taking|stopped taking|used to be)\b", re.IGNORECASE)
ONGOING = re.compile(r"\b(continue|refill|keep taking|stay on|remain on)\b", re.IGNORECASE)


def current_medications(history_text, plan_text):
    """Sentences showing a drug the patient already takes.

    From the history: any sentence that names a drug, unless it is a denial or an allergy.
    From the plan: only "continue" or "refill" sentences, because new orders are not current.
    """
    known = [s for s in sentences(history_text) if find_drugs(s) and not NOT_CURRENT.search(s)]
    known_drugs = find_drugs(" ".join(known))
    ongoing = [s for s in sentences(plan_text)
               if ONGOING.search(s) and find_drugs(s) - known_drugs]
    return " ".join(known + ongoing)


def reason_for_visit(history_text):
    """Shorten "X is a 46-year-old male who presents for evaluation of Y." to "Y."."""
    first = sentences(history_text)[0]
    match = re.search(r"\bpresents\b.*?\b(?:for|with)\s+(?:(?:an?|the)\s+)?(?:evaluation of\s+)?(.+)", first)
    reason = match.group(1) if match else first
    return reason[0].upper() + reason[1:]


def parse_note(note):
    """Return (five-field dict, flags describing any fallback rule that was used)."""
    flags, found = [], {}
    for name, _, text in split_sections(note):
        if text:
            found.setdefault(name, []).append(text)
    section = {name: "\n".join(parts) for name, parts in found.items()}

    history_parts = [section.get("hpi", ""), section.get("history", "")]
    if "hpi" not in section and "ros" in section:
        history_parts.append(section["ros"])
        flags.append("history_uses_ros")
    history = "\n".join(part for part in history_parts if part)

    chief_complaint = section.get("cc", "")
    if not chief_complaint and history:
        chief_complaint = reason_for_visit(history)
        flags.append("chief_complaint_from_history")

    assessment, plan = section.get("assessment", ""), section.get("plan", "")
    if MARKER.search(assessment):  # a few notes put a combined section under ASSESSMENT
        section["assessment_plan"], assessment = assessment, ""
    if "assessment_plan" in section:
        combined = split_assessment_plan(section["assessment_plan"])
        if combined is None:
            # No reliable boundary: keep all text in assessment instead of guessing.
            combined = (section["assessment_plan"], "")
            flags.append("ambiguous_assessment_plan")
        assessment = " ".join(filter(None, [assessment, combined[0]]))
        plan = " ".join(filter(None, [combined[1], plan]))

    medications = section.get("medications", "")
    if not medications:
        medications = current_medications(history, plan)
        flags.append("medications_from_text" if medications else "medications_missing")

    if "allergies" in section:
        history += "\nAllergies: " + section["allergies"]

    values = [chief_complaint, history, medications, assessment, plan]
    result = {field: tidy(value) or MISSING for field, value in zip(FIELDS, values)}
    flags += [f"{field}_empty" for field in FIELDS
              if result[field] == MISSING and field != "medications"]
    return result, flags
