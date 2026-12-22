"""The one prompt used by training, evaluation and serving."""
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


def build_messages(dialogue, note=None, prompt="v1"):
    """Chat messages for one encounter; include the note only for training."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPTS[prompt]},
        {"role": "user", "content": f"Conversation:\n{dialogue.strip()}"},
    ]
    if note is not None:
        messages.append({"role": "assistant", "content": to_json(note)})
    return messages


def render(tokenizer, dialogue, note=None, prompt="v1"):
    """Apply the model's chat template; without a note the text ends at the assistant turn."""
    return tokenizer.apply_chat_template(
        build_messages(dialogue, note, prompt), tokenize=False, add_generation_prompt=note is None,
        enable_thinking=False)  # only read by templates that have a reasoning mode, such as Qwen3
