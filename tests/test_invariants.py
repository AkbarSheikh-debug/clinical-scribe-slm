"""Fast checks of the rules that every reported number depends on. No GPU or download needed."""
import _path  # noqa: F401
import json

import pytest

from scribe.grounding import ground_note, guard, spoken_numbers, unheard_denials, unsupported_facts
from scribe.parser import parse_note, sentences
from scribe.prompts import SYSTEM_PROMPT, build_messages
from scribe.schema import FIELDS, MISSING, parse_lenient, to_json, validate_strict
from scribe.sections import merge_sections

GOOD = {"chief_complaint": "Cough.", "history": "Two days.", "medications": MISSING,
        "assessment": "Cold.", "plan": "Rest."}

NOTE = """CHIEF COMPLAINT

Knee pain.

MEDICAL HISTORY

The patient has diabetes and takes metformin.

PHYSICAL EXAM

Swelling of the knee.

ASSESSMENT AND PLAN

1. Knee pain.
- Medical Reasoning: Likely a sprain.
- Medical Treatment: Start Mobic 15 mg daily.

2. Diabetes.
- Medical Reasoning: Stable.
- Medical Treatment: Continue metformin.
"""


def test_strict_schema_accepts_only_the_exact_contract():
    assert validate_strict(to_json(GOOD)) == GOOD
    bad = [
        {k: v for k, v in GOOD.items() if k != "plan"},  # missing key
        {**GOOD, "exam": "Normal."},                      # extra key
        {**GOOD, "plan": None}, {**GOOD, "plan": "  "}, {**GOOD, "plan": ["Rest."]},
    ]
    assert all(validate_strict(json.dumps(note)) is None for note in bad)
    assert validate_strict("not json") is None and validate_strict("[]") is None


def test_lenient_parse_accepts_fences_and_nested_values_but_needs_all_fields():
    nested = {**GOOD, "plan": {"advice": ["Rest.", "Fluids."], "referrals": []}, "medications": []}
    fenced = f"```json\n{json.dumps(nested, indent=2)}\n```"
    assert validate_strict(fenced) is None
    assert parse_lenient(fenced) == {**GOOD, "plan": "Rest. Fluids.", "medications": MISSING}
    assert parse_lenient(json.dumps({"plan": "Rest."})) is None and parse_lenient("none") is None


def test_parser_maps_sections_and_splits_combined_plan():
    note, flags = parse_note(NOTE)
    assert note["chief_complaint"] == "Knee pain."
    assert "metformin" in note["medications"] and "Mobic" not in note["medications"]
    assert note["assessment"] == "1. Knee pain. Likely a sprain. 2. Diabetes. Stable."
    assert note["plan"] == "1. Knee pain. Start Mobic 15 mg daily. 2. Diabetes. Continue metformin."
    assert "Swelling" not in " ".join(note.values())
    assert list(note) == FIELDS and "medications_from_text" in flags


def test_sentence_split_keeps_titles_and_list_numbers():
    assert sentences("Saw Dr. Lee. He is well.") == ["Saw Dr. Lee.", "He is well."]
    assert sentences("1. Knee pain. 2. Diabetes.") == ["1. Knee pain.", "2. Diabetes."]


@pytest.mark.parametrize("speech, number", [
    ("one fifty over ninety", "150"), ("one twenty eight", "128"), ("five hundred milligrams", "500"),
    ("two . five of norvasc", "2.5"), ("point five centimeters", "0.5"), ("zero . zero five", "0.05"),
    ("ninety nine point seven", "99.7"), ("three to four hundreds", "300"), ("a pack and a half", "1.5"),
    ("twenty twenty one", "2021"), ("up to 6,000", "6000"),
])
def test_spoken_numbers(speech, number):
    assert number in spoken_numbers(speech)


def test_grounding_flags_only_facts_that_were_not_said():
    dialogue = "[doctor] hi alan so your left knee hurts [patient] yes i take cisplacin and two advil"
    text = "Alan Mitchell is a 69-year-old male with right knee pain. He takes cisplatin and 2 Advil and Lasix 40 mg."
    found = {(f["type"], f["value"]) for f in unsupported_facts(text, dialogue)}
    assert found == {("name", "Mitchell"), ("age", "69"), ("side", "right"), ("drug", "lasix"), ("number", "40")}


def test_denials_are_flagged_only_when_the_symptom_never_came_up():
    dialogue = "[doctor] any chest pain [patient] no"
    assert unheard_denials("She denies chest pain.", dialogue) == []
    assert unheard_denials("Denies fever and rash.", dialogue)[0]["value"] == "fever, rash"


def test_guard_removes_unheard_denials_keeps_lay_wording_and_reports_doses():
    note = dict.fromkeys(FIELDS, "Not mentioned.")
    note["history"] = "She denies fever, chills, or dyspnea. Denies headache. He denies a fall but admits pain."
    note["plan"] = "Start metformin 500 mg."
    cleaned, removed, warnings = guard(note, "[doctor] any fever or trouble breathing [patient] no , just metformin")
    assert cleaned["history"] == "She denies fever or dyspnea. He denies a fall but admits pain."
    assert [r["value"] for r in removed] == ["chills", "headache"]
    assert [(w["type"], w["value"]) for w in warnings] == [("number", "500")]


def test_grounded_target_keeps_the_sentence_but_not_the_invented_identity():
    note = {**GOOD, "history": "Alan Mitchell is a 69-year-old male with a cough. Mr. Mitchell feels tired."}
    grounded, removed = ground_note(note, "[patient] i have a cough and feel tired")
    assert grounded["history"] == "The patient is a male with a cough. The patient feels tired."
    assert {f["type"] for f in removed} == {"name", "age"}


def test_training_and_inference_share_the_same_prompt():
    train, infer = build_messages("hello", GOOD), build_messages("hello")
    assert train[:2] == infer and infer[0]["content"] == SYSTEM_PROMPT
    assert json.loads(train[2]["content"]) == GOOD


def test_five_section_answers_merge_into_one_note_and_a_bad_one_stays_invalid():
    parts = [{"output": json.dumps({f: GOOD[f]}), "output_tokens": 3, "truncated": False} for f in FIELDS]
    merged = merge_sections(parts)
    assert validate_strict(merged["output"]) == GOOD and merged["output_tokens"] == 15
    broken = merge_sections(parts[:4] + [{"output": "{\"plan\": ", "output_tokens": 2, "truncated": True}])
    assert validate_strict(broken["output"]) is None and broken["truncated"]
