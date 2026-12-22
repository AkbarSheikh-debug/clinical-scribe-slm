"""Check split sizes, leakage, headings and token lengths before any training.

Headings are read from train and valid only. For the test splits this script looks at counts,
duplicates and token lengths, never at note content.
"""
import _path  # noqa: F401
import re
from collections import Counter

import numpy as np
from transformers import AutoTokenizer

from scribe.data import dialogue_hash, load_rows
from scribe.parser import HEADINGS, parse_note
from scribe.prompts import render
from scribe.utils import load_config, write_json

cfg = load_config()
tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["name"])
groups = {name: load_rows(cfg, name) for name in ("train", "valid", "test")}

counts = {name: dict(Counter(f"{r['subset']}/{r['split']}" for r in rows)) for name, rows in groups.items()}
sizes = {name: len(rows) for name, rows in groups.items()}
assert sizes == {"train": 67, "valid": 20, "test": 120}, sizes

overlap = {}
for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
    for label, key in (("ids", lambda r: r["sample_id"]), ("dialogues", lambda r: dialogue_hash(r["dialogue"]))):
        overlap[f"{a}-{b} {label}"] = len({key(r) for r in groups[a]} & {key(r) for r in groups[b]})
assert not any(overlap.values()), overlap

headings, unknown = Counter(), Counter()
for row in groups["train"] + groups["valid"]:
    for line in row["reference_note"].splitlines():
        text = line.strip().rstrip(":").strip()
        if text in HEADINGS:
            headings[text] += 1
        elif re.fullmatch(r"[A-Z][A-Z /&-]{2,}", text):
            unknown[text] += 1


def percentiles(values):
    p = np.percentile(values, [0, 50, 90, 99, 100]).round().astype(int).tolist()
    return dict(zip(["min", "p50", "p90", "p99", "max"], p))


tokens = {}
for name, rows in groups.items():
    prompt = [len(tokenizer(render(tokenizer, r["dialogue"]))["input_ids"]) for r in rows]
    full = [len(tokenizer(render(tokenizer, r["dialogue"], parse_note(r["reference_note"])[0]))["input_ids"])
            for r in rows]
    target = [f - p for f, p in zip(full, prompt)]
    tokens[name] = {"prompt": percentiles(prompt), "target": percentiles(target), "prompt_and_target": percentiles(full),
                    "over_max_seq_length": sum(f > cfg["model"]["max_seq_length"] for f in full)}

report = {"sizes": sizes, "rows_per_subset_and_split": counts, "overlap_between_splits": overlap,
          "headings_train_valid": dict(headings.most_common()),
          "unmapped_uppercase_lines_train_valid": dict(unknown), "token_lengths": tokens}
write_json("results/dataset_audit.json", report)
print(sizes, overlap, tokens, dict(unknown), sep="\n")
