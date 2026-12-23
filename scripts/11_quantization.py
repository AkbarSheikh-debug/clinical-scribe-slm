"""Size, speed and quality of other quantization levels, measured on the validation split.

Needs the f16 GGUF from 07_export_gguf.py, a running Ollama server, and one Ollama model per level
made from deploy/Modelfile (see run_all.sh). Predictions come from
`08_serve.py --all --split valid --model clinical-scribe-<level> --name <level>`.
"""
import _path  # noqa: F401

from scribe.metrics import score_row, summarise
from scribe.utils import ROOT, load_config, read_json, read_jsonl, write_json

LEVELS = ["Q4_K_M", "Q5_K_M", "Q8_0", "f16"]
KEEP = ["strict_json", "rouge_l", "unsupported_facts_per_note", "notes_with_unheard_denials", "drug_recall"]

cfg = load_config()
rows = {r["sample_id"]: r for r in read_jsonl(f"{cfg['paths']['data']}/valid.jsonl")}
report = {}
for level in LEVELS:
    preds = read_jsonl(f"results/predictions/valid_{level}.jsonl")
    summary = summarise([score_row(p, rows[p["sample_id"]]) for p in preds])
    size = (ROOT / cfg["paths"]["models"] / f"clinical-scribe-{level}.gguf").stat().st_size
    report[level] = {"mib": round(size / 2**20, 1), **{k: summary[k] for k in KEEP},
                     **read_json(f"results/predictions/valid_{level}_speed.json")}
    print(level, report[level])
write_json("results/quantization.json", report)
