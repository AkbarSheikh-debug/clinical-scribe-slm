"""The one prompt used by training, evaluation and serving."""
import json

from scribe.schema import to_json

SYSTEM_PROMPT = """You are a clinical documentation assistant. Convert the doctor-patient conversation into a structured clinical note.

Return exactly one JSON object with these five string keys and no others:
- chief_complaint: the main reason for the visit
- history: history of present illness and relevant past, social and family history
- medications: medications the patient currently takes
- assessment: the diagnoses or clinical impression
- plan: treatments, new prescriptions, tests, referrals, advice and follow-up

Use only facts stated in the conversation. Do not invent names, ages, dates, symptoms, medications, doses, findings or follow-up times. Keep negations and left/right exactly as stated. If a field is not covered in the conversation, use the string "None mentioned".

Return raw JSON only, without Markdown fences or extra text."""


# Variants compared in the ablation study; "v1" is the published prompt.
SYSTEM_PROMPTS = {
    "v1": SYSTEM_PROMPT,
    "strict_denials": SYSTEM_PROMPT + "\nWrite that the patient denies something only if the conversation asks "
                                      "about it and the patient says no. Never add a standard review of systems.",
}


# Section-by-section generation. The field is named after the conversation, so that the conversation
# stays at the front and a server can reuse it from its prompt cache for all five calls.
SECTION_SYSTEM_PROMPT = """You are a clinical documentation assistant. Read the doctor-patient conversation and write one section of a clinical note.

Use only facts stated in the conversation. Do not invent names, ages, dates, symptoms, medications, doses, findings or follow-up times. Keep negations and left/right exactly as stated.

Return exactly one JSON object with the single string key that is asked for. If the conversation does not cover it, use "None mentioned". Return raw JSON only."""

SECTIONS = {
    "chief_complaint": "the main reason for the visit",
    "history": "history of present illness and relevant past, social and family history",
    "medications": "medications the patient currently takes",
    "assessment": "the diagnoses or clinical impression",
    "plan": "treatments, new prescriptions, tests, referrals, advice and follow-up",
}


def build_messages(dialogue, note=None, prompt="v1", field=None):
    """Chat messages for one encounter (or one field of it); include the note only for training."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPTS[prompt]},
        {"role": "user", "content": f"Conversation:\n{dialogue.strip()}"},
    ]
    if field:
        messages[0]["content"] = SECTION_SYSTEM_PROMPT
        messages[1]["content"] += f'\n\nWrite the "{field}" section: {SECTIONS[field]}.'
    if note is not None:
        answer = json.dumps({field: note[field]}, ensure_ascii=False) if field else to_json(note)
        messages.append({"role": "assistant", "content": answer})
    return messages


def render(tokenizer, dialogue, note=None, prompt="v1", field=None):
    """Apply the model's chat template; without a note the text ends at the assistant turn."""
    return tokenizer.apply_chat_template(
        build_messages(dialogue, note, prompt, field), tokenize=False, add_generation_prompt=note is None,
        enable_thinking=False)  # only read by templates that have a reasoning mode, such as Qwen3
