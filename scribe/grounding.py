"""Checks whether facts in a note can be found in the conversation.

These are transparent string rules, not a clinical fact checker. They cover facts that can be
looked up reliably: patient names, ages, dates, numbers, drug names and body side. A flag means
"no support found in the transcript"; a person must still read the dialogue to confirm it.
"""
import re
from difflib import get_close_matches

from scribe.drugs import find_drugs
from scribe.parser import sentences
from scribe.schema import FIELDS, MISSING

UNITS = dict(zip("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                 "fourteen fifteen sixteen seventeen eighteen nineteen".split(), range(20)))
UNITS.update({"oh": 0, "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5})
TENS = dict(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10)))
SCALES = {"hundred": 100, "hundreds": 100, "thousand": 1000, "thousands": 1000}
OTHER = {"once": "1", "twice": "2", "couple": "2", "pair": "2", "both": "2", "half": "0.5", "dozen": "12"}
# Broad classes are paraphrased freely ("Motrin" -> "NSAIDs"), so they are not treated as facts.
DRUG_CLASSES = {"nsaid", "nsaids", "steroid", "steroids", "cortisone", "inhaler", "antibiotic",
                "antibiotics", "anti-inflammatory", "anti-inflammatories", "immunosuppressant",
                "immunosuppressants", "statin", "multivitamin", "multivitamins"}

NUMBER = re.compile(r"\d+(?:,\d{3})+|\d+(?:\.\d+)?|\.\d+")
AGE = re.compile(r"\b(\d{1,3})(?:[- ]years?[- ]old| y\.?o\.?)(?=\W|$)", re.IGNORECASE)
DATE = re.compile(r"(?:\b(?:in|on|from|of) (?:early |late )?)?\b\d{1,2}/(?:\d{1,2}/)?((?:19|20)\d\d)\b")
TITLE_NAME = re.compile(r"\b(?:Mr|Ms|Mrs|Miss)\.?\s+((?:[A-Z][a-z]+\s?){1,2})")
INTRO_NAME = re.compile(r"\b([A-Z][a-z]+ [A-Z][a-z]+)(?=,? (?:is|was) an? )")


def canonical(number):
    """'2,000' -> '2000', '7.20' -> '7.2', '.5' -> '0.5'."""
    return f"{float(number.replace(',', '')):.10f}".rstrip("0").rstrip(".")


def _readings(words):
    """Every plausible value of a run of number words ("one fifty" -> 51 and 150)."""
    total, current, pieces = 0, 0, []
    for word in words:
        if word in SCALES:
            current = max(current, 1) * SCALES[word]
            if SCALES[word] == 1000:
                total, current = total + current, 0
            pieces = None
            continue
        value = UNITS.get(word, TENS.get(word))
        current += value
        if pieces is not None:
            if pieces and pieces[-1] in TENS.values() and value < 10:
                pieces[-1] += value
            else:
                pieces.append(value)
    readings = {str(total + current)}
    if pieces:
        readings.add(str(int("".join(map(str, pieces)))))
    return readings


def _decimals(text):
    """"two point five", "two . five", "point five", "zero . zero five", "7 point 2"."""
    word = "|".join([*UNITS, *TENS])
    pattern = rf"(?:\b((?:(?:{word}) )*(?:{word})|\d+) )?(?:point|\.) ((?:(?:{word}|\d+)\b ?)+)"
    for left, right in re.findall(pattern, text):
        lefts = {"0"} if not left else {left} if left.isdigit() else _readings(left.split())
        digits = "".join(t if t.isdigit() else str(UNITS.get(t, TENS.get(t))) for t in right.split())
        for whole in lefts:
            for length in range(1, len(digits) + 1):
                yield canonical(f"{whole}.{digits[:length]}")


def spoken_numbers(dialogue):
    """All numbers in a transcript, spoken or written, in canonical form.

    Deliberately generous: a wrong extra reading only hides a flag, while a missing reading
    would accuse the note of inventing a number that was said.
    """
    text = re.sub(r"\s+", " ", dialogue.lower().replace("-", " "))
    found = {canonical(n) for n in NUMBER.findall(text)} | set(_decimals(text))
    tokens = re.findall(r"[a-z]+|\d+(?:\.\d+)?", text)
    found |= {OTHER[t] for t in tokens if t in OTHER}
    if "baby aspirin" in text:
        found.add("81")  # the standard low-dose tablet

    runs, run = [], []
    for token in [t for t in tokens if t != "and"] + [""]:
        if token in UNITS or token in TENS or token in SCALES:
            run.append(token)
        elif run:
            runs.append(run)
            run = []
    for run in runs:
        for start in range(len(run)):
            for end in range(start + 1, min(len(run), start + 7) + 1):
                found |= _readings(run[start:end])

    # "3 and a half", "year and a half", "a pack and a half"
    for before in re.findall(r"(\w+) and a half", text):
        value = before if before.isdigit() else UNITS.get(before, 1)
        found.add(f"{value}.5")
    # "5 hundred", and shared scales such as "three to four hundred"
    for first, second, scale in re.findall(r"(?:(\w+) (?:to|or) )?(\w+) (hundreds?|thousands?)\b", text):
        for token in (first, second):
            value = int(token) if token.isdigit() else UNITS.get(token)
            if value is not None:
                found.add(str(value * SCALES[scale]))
    return found


def unheard_drugs(text, dialogue):
    """Drugs in `text` that were not said, allowing for ASR spelling ("cisplacin")."""
    heard = set(re.findall(r"[a-z\-]{4,}", dialogue.lower()))
    missing = find_drugs(text) - DRUG_CLASSES - heard
    return {drug for drug in missing if not get_close_matches(drug, heard, n=1, cutoff=0.75)}


def patient_names(text):
    names = [m.strip() for m in TITLE_NAME.findall(text)] + INTRO_NAME.findall(text)
    return {part for name in names for part in name.split()}


def unsupported_facts(text, dialogue):
    """Return [{type, value, sentence}] for facts in `text` with no support in `dialogue`."""
    spoken = dialogue.lower()
    numbers = spoken_numbers(dialogue)
    names = {name for name in patient_names(text) if name.lower() not in spoken}
    facts = []
    for sentence in sentences(text):
        def add(kind, value):
            facts.append({"type": kind, "value": value, "sentence": sentence})

        for name in sorted(names):
            if re.search(rf"\b{name}\b", sentence):
                add("name", name)
        for age in AGE.findall(sentence):
            if canonical(age) not in numbers:
                add("age", age)
        for match in DATE.finditer(sentence):
            if match.group(1) not in numbers:
                add("date", match.group(0))
        body = re.sub(r"^\s*\d+\.\s", "", sentence)              # ignore list numbering
        body = re.sub(r"\d+:\d+|/10\b", "", DATE.sub("", AGE.sub("", body)))  # clock times, x/10
        body = re.sub(r"\b[A-Za-z]+-?\d+[A-Za-z]*\b", "", body)    # ignore codes: B12, A1c, L4
        for number in NUMBER.findall(body):
            if canonical(number) not in numbers and canonical(number) != "1":
                add("number", number)
        for drug in sorted(unheard_drugs(sentence, dialogue)):
            add("drug", drug)
        for side in ("left", "right"):
            if re.search(rf"\b{side}\b", sentence.lower()) and not re.search(rf"\b{side}\b", spoken):
                add("side", side)
    return facts


def note_facts(note, dialogue):
    """Run the check on every field of a 5-field note."""
    return [{"field": field, **fact} for field in FIELDS if note[field] != MISSING
            for fact in unsupported_facts(note[field], dialogue)]


# Filler words that follow "denies" and say nothing about which symptom is meant.
DENIAL_FILLER = set("""patient that this have been with from having other history current known while when
experiencing symptoms changes change loss pain""".split())


def unheard_denials(text, dialogue):
    """Find "denies X" where X never comes up in the conversation.

    Compares the first five letters of each word, so a synonym ("dyspnea" for "short of breath")
    is flagged by mistake. Use it to compare models and to shortlist, not as an exact count.
    """
    spoken, found = dialogue.lower(), []
    for sentence in sentences(text):
        match = re.search(r"\bden(?:ies|ied)\b(.*)", sentence, re.IGNORECASE)
        words = re.findall(r"[a-z]{4,}", match.group(1).lower()) if match else []
        missing = [w for w in words if w not in DENIAL_FILLER and w[:5] not in spoken]
        if missing:
            found.append({"value": ", ".join(missing), "sentence": sentence})
    return found


# Lay wording that shows a symptom came up although the note's medical word was never said.
LAY_TERMS = {
    r"dyspnea|orthopnea|respiratory": r"breath",
    r"dysuria|urinary|urination|hematuria|retention": r"urin|\bpee|bladder",
    r"emesis|vomit": r"vomit|throw(n|ing)? up|threw up",
    r"syncope|consciousness": r"pass(ed|ing)? out|faint|black(ed)? out|conscious",
    r"edema|swelling": r"swell|swollen",
    r"nausea": r"nause|queasy|sick to",
    r"diarrhea": r"diarrh|loose stool",
    r"fatigue|malaise": r"tired|exhaust|energy|fatigue",
    r"palpitation": r"racing|flutter|palpitat|skipping",
    r"headache": r"headache|head hurt|migraine",
    r"dizz|vertigo|lightheaded": r"dizz|light ?headed|vertigo|spinning",
    r"numbness|paresthesia|tingling": r"numb|tingl|pins and needles",
    r"weakness": r"\bweak",
    r"abdom|gastrointestinal": r"abdom|belly|stomach|tummy",
    r"hematochezia|melena|bowel|stool|defecation|constipation": r"stool|bowel|poop|constipat",
    r"rhinorrhea|congestion": r"runny|stuffy|congest",
    r"myalgia|arthralgia": r"\bache|joint|muscle",
    r"apnea": r"snor|stop(ped)? breathing|apnea",
    r"suicidal|homicidal": r"suicid|hurt (yourself|others)|harm",
    r"vision|visual": r"vision|blurr",
    r"elsewhere": r"\belse\b|\bother\b",
}
# Words that only qualify the next item ("upper or lower extremity weakness"): do not split there.
MODIFIERS = {"upper", "lower", "left", "right", "bilateral", "any", "recent"}
DENIAL_LIST = re.compile(r"^(?P<lead>(?:[A-Z][A-Za-z ]+: )?(?:(?:He|She|The patient|Patient) )?(?:[Aa]lso )?"
                         r"[Dd]en(?:ies|ied))\s+(?P<items>[^;:]+?)\.?$")


def came_up(item, dialogue):
    """True if anything in a denied item was mentioned, in medical or lay words."""
    item, spoken = item.lower(), dialogue.lower()
    if any(re.search(term, item) and re.search(lay, spoken) for term, lay in LAY_TERMS.items()):
        return True
    words = [w for w in re.findall(r"[a-z]{4,}", item) if w not in DENIAL_FILLER]
    # "waking" should match "wake" and "hearing" should match "hear".
    return not words or any(re.sub(r"ing$", "", w)[:5] in spoken for w in words)


def remove_unheard_denials(note, dialogue):
    """Remove denied symptoms that never came up in the conversation. Returns (note, removed).

    Only plain lists ("She denies fever, chills, or nausea.") are edited. Narrative sentences are
    left alone, because cutting part of one could change what it says.
    """
    grounded, removed = {}, []
    for field in FIELDS:
        kept_sentences, changed = [], False
        for sentence in sentences(note[field]):
            match = DENIAL_LIST.match(sentence)
            if not match or re.search(r"\b(but|however|although|though|except|endorses|admits|reports)\b",
                                      match["items"]):
                kept_sentences.append(sentence)
                continue
            items = [i for i in re.split(r",\s*(?:and |or )?|\s+(?:and|or)\s+", match["items"]) if i]
            if any(i.lower() in MODIFIERS for i in items):
                items = [match["items"]]
            kept = [i for i in items if came_up(i, dialogue)]
            if len(kept) == len(items):
                kept_sentences.append(sentence)
                continue
            changed = True
            removed += [{"field": field, "type": "denial", "value": i, "sentence": sentence}
                        for i in items if i not in kept]
            if kept:
                listed = kept[0] if len(kept) == 1 else " or ".join(
                    [", ".join(kept[:-1]), kept[-1]])
                kept_sentences.append(f"{match['lead']} {listed}.")
        grounded[field] = (" ".join(kept_sentences).strip() or MISSING) if changed else note[field]
    return grounded, removed


def ground_note(note, dialogue):
    """Remove unsupported facts from a training target. Returns (note, removed facts).

    Names become "The patient"; ages and dates are cut out, so the sentence survives. A sentence with
    an unsupported number, drug or side is dropped, because editing it could change its meaning.
    """
    removed = note_facts(note, dialogue)
    grounded = {}
    for field in FIELDS:
        text = note[field]
        facts = [f for f in removed if f["field"] == field]
        drop = {f["sentence"] for f in facts if f["type"] in ("number", "drug", "side")}
        text = " ".join(s for s in sentences(text) if s not in drop) if drop else text
        for age in {f["value"] for f in facts if f["type"] == "age"}:
            text = re.sub(rf"\b{age}(?:[- ]years?[- ]old| y\.?o\.?)\s*", "", text)
        for date in {f["value"] for f in facts if f["type"] == "date"}:
            text = re.sub(r"\s*" + re.escape(date), "", text)
        names = {f["value"] for f in facts if f["type"] == "name"}
        if names:
            either = "|".join(sorted(names))
            text = re.sub(rf"\b(?:(?:Mr|Ms|Mrs|Miss)\.?\s+)?(?:[A-Z][a-z]+\s+)?(?:{either})\b", "the patient", text)
            text = re.sub(r"(^|[.?!]\s+)the patient", r"\1The patient", text)
        grounded[field] = text.strip() or MISSING
    return grounded, removed


def drop_denial_lists(note):
    """Remove every plain "denies ..." list, heard or not (an ablation variant of the targets)."""
    cleaned = {}
    for field in FIELDS:
        parts = sentences(note[field])
        kept = [s for s in parts if not DENIAL_LIST.match(s)]
        cleaned[field] = note[field] if len(kept) == len(parts) else " ".join(kept).strip() or MISSING
    return cleaned


def guard(note, dialogue):
    """Safety check for a generated note, run after the model and before a person reads it.

    Unheard items are removed from plain "denies" lists. Numbers, drugs, names, ages, dates and body
    sides with no support are only reported, because deleting them could change the meaning.
    Returns (note, removed, warnings).
    """
    cleaned, removed = remove_unheard_denials(note, dialogue)
    return cleaned, removed, note_facts(cleaned, dialogue)
