"""Score saved predictions. On valid, also pick which fine-tuned adapter is the final one.

    python scripts/05_score.py --split valid
    python scripts/05_score.py --split test
"""
import _path  # noqa: F401
import argparse
from collections import defaultdict

from scribe.grounding import guard
from scribe.metrics import bootstrap_ci, score_row, summarise
from scribe.schema import to_json, validate_strict
from scribe.utils import ROOT, load_config, read_jsonl, write_json

MAX_ROUGE_DROP = 0.03  # how much overlap we accept losing for fewer invented facts

parser = argparse.ArgumentParser()
parser.add_argument("--split", choices=["valid", "test"], required=True)
args = parser.parse_args()

cfg = load_config()
rows = read_jsonl(f"{cfg['paths']['data']}/{args.split}.jsonl")
report, scores = {}, {}


def guarded(pred, dialogue):
    """The same prediction after the safety check. Invalid JSON is left exactly as it was."""
    note = validate_strict(pred["output"])
    if note is None:
        return pred, 0
    cleaned, removed, _ = guard(note, dialogue)
    return {**pred, "output": to_json(cleaned) if removed else pred["output"]}, len(removed)


# The reference notes also contain facts nobody said; they show what a "perfect" copy would score.
reference = [score_row({"output": to_json(r["note"]), "truncated": False}, r) for r in rows]
reference = summarise(reference)
report["reference"] = {k: reference[k] for k in (
    "unsupported_facts_per_note", "notes_with_unsupported_facts", "unheard_denials_per_note",
    "notes_with_unheard_denials", "median_words")}
for name in ("base", "base_no_penalty", "raw", "grounded", "grounded_guard", "gguf", "gguf_guard"):
    source = name.removesuffix("_guard")
    path = f"results/predictions/{args.split}_{source}.jsonl"
    if not (ROOT / path).exists():
        continue
    preds = {p["sample_id"]: p for p in read_jsonl(path)}
    assert set(preds) == {r["sample_id"] for r in rows}, f"{path} covers different examples"
    changes = []
    if name != source:
        for row in rows:
            preds[row["sample_id"]], count = guarded(preds[row["sample_id"]], row["dialogue"])
            changes.append(count)
    scores[name] = [score_row(preds[row["sample_id"]], row) for row in rows]
    report[name] = summarise(scores[name])
    if changes:
        report[name]["notes_changed_by_guard"] = round(sum(c > 0 for c in changes) / len(changes), 4)
        report[name]["denied_items_removed"] = sum(changes)
    for key in ("split", "subset"):
        groups = defaultdict(list)
        for score in scores[name]:
            groups[score[key]].append(score)
        report[name][f"by_{key}"] = {
            group: {k: summarise(members)[k] for k in ("examples", "strict_json", "rouge_l", "unsupported_facts_per_note")}
            for group, members in sorted(groups.items())}

for name in sorted(set(scores) - {"base"}):
    for metric in ("rouge_l", "rouge_l_content", "unsupported_facts"):
        change = [new[metric] - old[metric] for new, old in zip(scores[name], scores["base"])]
        low, high = bootstrap_ci(change)
        report[name][f"{metric}_change_vs_base"] = {
            "mean": round(sum(change) / len(change), 4), "ci95": [round(low, 4), round(high, 4)]}

if args.split == "valid" and {"raw", "grounded"} <= set(report):
    raw, grounded = report["raw"], report["grounded"]
    keep = (grounded["unsupported_facts_per_note"] < raw["unsupported_facts_per_note"]
            and grounded["rouge_l"] >= raw["rouge_l"] - MAX_ROUGE_DROP
            and grounded["strict_json"] >= raw["strict_json"])
    report["selection"] = {
        "rule": "Use the grounded adapter if, on valid, it invents fewer facts, has at least the same "
                f"strict JSON rate, and loses at most {MAX_ROUGE_DROP} ROUGE-L. Otherwise use raw.",
        "selected": "grounded" if keep else "raw"}

if args.split == "valid" and {"grounded", "grounded_guard"} <= set(report):
    old, new = report["grounded"], report["grounded_guard"]
    report["guard_decision"] = {
        "rule": "Turn the safety check on if, on valid, fewer notes have an unheard denial, strict JSON does "
                f"not drop and ROUGE-L drops by at most {MAX_ROUGE_DROP}.",
        "enabled": (new["notes_with_unheard_denials"] < old["notes_with_unheard_denials"]
                    and new["strict_json"] >= old["strict_json"]
                    and new["rouge_l"] >= old["rouge_l"] - MAX_ROUGE_DROP)}

write_json(f"results/eval_{args.split}.json", report)
write_json(f"results/eval_{args.split}_per_example.json", scores)
columns = ["strict_json", "five_fields_any_shape", "rouge_l", "rouge_l_valid_only", "rouge_l_content",
           "unsupported_facts_per_note", "notes_with_unsupported_facts",
           "notes_with_unheard_denials", "drug_recall", "median_words", "truncated"]
for column in columns:
    print(f"{column:32}", *(f"{name}={report[name][column]}" for name in scores), sep="  ")
for name in scores:
    if "notes_changed_by_guard" in report[name]:
        print(name, "changed", report[name]["notes_changed_by_guard"], "items removed", report[name]["denied_items_removed"])
print(report.get("guard_decision", {}).get("enabled", ""))
print("reference", report["reference"])
print(report.get("selection", ""))
