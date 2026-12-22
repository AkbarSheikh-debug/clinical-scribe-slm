"""Compare repetition penalties on the validation split (the test split is never used here).

Plain greedy decoding (penalty 1.0) made the fine-tuned models repeat one sentence until the
token limit. The chosen value is written by hand into configs/config.yaml for every model.
"""
import _path  # noqa: F401
import argparse

from scribe.generation import generate, load_model  # imports unsloth first

from scribe.metrics import score_row, summarise
from scribe.utils import ROOT, load_config, read_json, read_jsonl, write_json

parser = argparse.ArgumentParser()
parser.add_argument("--models", nargs="+", default=["base", "raw", "grounded"])
parser.add_argument("--penalties", nargs="+", type=float, default=[1.0, 1.05, 1.1, 1.15])
parser.add_argument("--window", type=int, default=256)
args = parser.parse_args()

cfg = load_config()
rows = read_jsonl(f"{cfg['paths']['data']}/valid.jsonl")
keep = ["strict_json", "five_fields_any_shape", "truncated", "rouge_l", "rouge_l_content",
        "unsupported_facts_per_note", "drug_recall", "median_words"]
out = "results/decoding_sweep.json"
report = read_json(out) if (ROOT / out).exists() else {}
for name in args.models:
    model, tokenizer = load_model(cfg, name)
    for penalty in args.penalties:
        preds, _ = generate(model, tokenizer, rows, cfg, penalty, args.window)
        summary = summarise([score_row(p, r) for p, r in zip(preds, rows)])
        report[f"{name} penalty={penalty} window={args.window}"] = {k: summary[k] for k in keep}
        print("RESULT", name, penalty, args.window, {k: summary[k] for k in keep}, flush=True)
        write_json(out, report)
    del model
