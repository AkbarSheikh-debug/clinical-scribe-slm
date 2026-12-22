"""Scores one model's predictions: format, overlap with the reference, and grounding.

    strict_json            exactly five string fields, no repair
    five_fields_any_shape  all five fields present, allowing Markdown fences and nested values
    rouge_l                note overlap where output that fails strict_json scores 0
    rouge_l_content        note overlap of the text, whatever the format
"""
import random
import re
from statistics import mean, median

from rouge_score import rouge_scorer

from scribe.drugs import find_drugs
from scribe.grounding import unheard_denials, unheard_drugs, unsupported_facts
from scribe.schema import FIELDS, MISSING, parse_lenient, validate_strict

SCORER = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def rouge_l(reference, prediction):
    return SCORER.score(reference, prediction)["rougeL"].fmeasure


def note_text(note):
    """Note as plain text, one field per line."""
    return "\n".join(note[field] for field in FIELDS)


def output_text(output):
    """Text of any model output, valid or not, without JSON punctuation and key names."""
    note = parse_lenient(output)
    if note:
        return note_text(note)
    text = re.sub(r'"(?:' + "|".join(FIELDS) + r')"\s*:', "\n", output)
    return re.sub(r'```(?:json)?|[{}\[\]"]', " ", text)


def score_row(pred, row):
    """All per-example values; `pred` has the raw output and `row` has dialogue and reference."""
    output, reference, dialogue = pred["output"], row["note"], row["dialogue"]
    strict, lenient, text = validate_strict(output), parse_lenient(output), output_text(output)
    facts = unsupported_facts(text, dialogue)
    expected_drugs = find_drugs(note_text(reference)) - unheard_drugs(note_text(reference), dialogue)
    result = {
        "sample_id": row["sample_id"], "subset": row["subset"], "split": row["split"],
        "strict_json": strict is not None,
        "five_fields_any_shape": lenient is not None,
        "truncated": pred["truncated"],
        "rouge_l": rouge_l(note_text(reference), note_text(strict)) if strict else 0.0,
        "rouge_l_content": rouge_l(note_text(reference), text),
        "unsupported_facts": len({(f["type"], f["value"]) for f in facts}),
        "unsupported_types": sorted({f["type"] for f in facts}),
        "unheard_denials": len({d["sentence"] for d in unheard_denials(text, dialogue)}),
        "drugs_expected": len(expected_drugs),
        "drugs_found": len(expected_drugs & find_drugs(text)),
        "words": len(text.split()),
    }
    for field in FIELDS:
        if reference[field] != MISSING:
            result[f"rouge_l_{field}"] = rouge_l(reference[field], lenient[field]) if lenient else 0.0
    return result


def bootstrap_ci(values, seed=42, rounds=2000):
    """95% confidence interval of the mean, by resampling the examples."""
    rng = random.Random(seed)
    means = sorted(mean(rng.choices(values, k=len(values))) for _ in range(rounds))
    return [means[int(0.025 * rounds)], means[int(0.975 * rounds) - 1]]


def summarise(scores):
    """Averages over a list of score_row results."""
    def avg(key, rows=scores):
        return round(mean(float(r[key]) for r in rows), 4)

    valid = [r for r in scores if r["strict_json"]]
    summary = {
        "examples": len(scores),
        "strict_json": avg("strict_json"),
        "strict_json_ci95": [round(x, 4) for x in bootstrap_ci([float(r["strict_json"]) for r in scores])],
        "five_fields_any_shape": avg("five_fields_any_shape"),
        "truncated": sum(r["truncated"] for r in scores),
        "rouge_l": avg("rouge_l"),
        "rouge_l_ci95": [round(x, 4) for x in bootstrap_ci([r["rouge_l"] for r in scores])],
        "rouge_l_valid_only": avg("rouge_l", valid) if valid else None,
        "rouge_l_content": avg("rouge_l_content"),
        "rouge_l_content_ci95": [round(x, 4) for x in bootstrap_ci([r["rouge_l_content"] for r in scores])],
        "unsupported_facts_per_note": avg("unsupported_facts"),
        "notes_with_unsupported_facts": round(mean(r["unsupported_facts"] > 0 for r in scores), 4),
        "unheard_denials_per_note": avg("unheard_denials"),
        "notes_with_unheard_denials": round(mean(r["unheard_denials"] > 0 for r in scores), 4),
        "drug_recall": round(sum(r["drugs_found"] for r in scores) / max(1, sum(r["drugs_expected"] for r in scores)), 4),
        "median_words": median(r["words"] for r in scores),
        "rouge_l_by_field": {},
    }
    for field in FIELDS:
        values = [r[f"rouge_l_{field}"] for r in scores if f"rouge_l_{field}" in r]
        summary["rouge_l_by_field"][field] = {"rouge_l": round(mean(values), 4), "references": len(values)}
    return summary
