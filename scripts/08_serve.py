"""Query the quantized model through a local Ollama server.

    ollama create clinical-scribe -f deploy/Modelfile
    python scripts/08_serve.py            # one example request, saved with its response
    python scripts/08_serve.py --all      # every test example, to measure the cost of quantization

With mode: sections in the config, each note takes five requests, one per field.
"""
import _path  # noqa: F401
import argparse
import os
import time
from statistics import median

import requests

from scribe.prompts import build_messages
from scribe.schema import FIELDS, validate_strict
from scribe.sections import merge_sections
from scribe.utils import load_config, read_json, read_jsonl, write_json, write_jsonl

parser = argparse.ArgumentParser()
parser.add_argument("--all", action="store_true", help="every example of --split, saved as predictions")
parser.add_argument("--split", choices=["valid", "test"], default="test")
parser.add_argument("--name", default="gguf", help="with --all: save as results/predictions/<split>_<name>.jsonl")
parser.add_argument("--model", help="Ollama model (default: export.ollama_model)")
parser.add_argument("--sample", help="sample_id for the single request (default: shortest dialogue)")
args = parser.parse_args()

cfg = load_config()
url = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
rows = read_jsonl(f"{cfg['paths']['data']}/{args.split}.jsonl")
model = args.model or cfg["export"]["ollama_model"]
fields = FIELDS if cfg.get("mode") == "sections" else [None]


def call(dialogue, field):
    request = {
        "model": model, "stream": False,
        "messages": build_messages(dialogue, prompt=cfg.get("prompt", "v1"), field=field),
        "options": {"temperature": 0, "num_ctx": cfg["export"]["num_ctx"],
                    "num_predict": cfg["inference"]["max_new_tokens"], "seed": cfg["seed"],
                    "repeat_penalty": cfg["inference"]["repeat_penalty"],
                    "repeat_last_n": cfg["inference"]["repeat_last_n"]},
    }
    response = requests.post(f"{url}/api/chat", json=request, timeout=600)
    response.raise_for_status()
    return request, response.json()


def ask(dialogue):
    """One note: a single request, or one per field whose answers are merged."""
    start = time.time()
    calls = [call(dialogue, field) for field in fields]
    seconds = time.time() - start
    parts = [{"output": body["message"]["content"], "output_tokens": body["eval_count"],
              "truncated": body["done_reason"] != "stop"} for _, body in calls]
    answer = merge_sections(parts) if fields[0] else parts[0]
    generating = sum(body["eval_duration"] for _, body in calls) / 1e9
    return calls, answer, {"seconds": round(seconds, 2),
                           "output_tokens_per_second": round(answer["output_tokens"] / generating, 1)}


ask(rows[0]["dialogue"][:200])  # load the model first so timings exclude start-up
if args.all:
    preds, timing = [], []
    for number, row in enumerate(rows, start=1):
        _, answer, speed = ask(row["dialogue"])
        preds.append({"sample_id": row["sample_id"], **answer})
        timing.append(speed)
        if number % 20 == 0:
            print(f"{number}/{len(rows)}", flush=True)
    write_jsonl(f"results/predictions/{args.split}_{args.name}.jsonl", preds)
    write_json(f"results/predictions/{args.split}_{args.name}_speed.json", {
        "median_seconds_per_note": round(median(t["seconds"] for t in timing), 2),
        "median_output_tokens_per_second": round(median(t["output_tokens_per_second"] for t in timing), 1)})
else:
    row = next((r for r in rows if r["sample_id"] == args.sample), None) or min(rows, key=lambda r: len(r["dialogue"]))
    calls, answer, speed = ask(row["dialogue"])
    selected = read_json("results/eval_valid.json")["selection"]["selected"]
    pytorch = next(p for p in read_jsonl(f"results/predictions/{args.split}_{selected}.jsonl")
                   if p["sample_id"] == row["sample_id"])
    loaded = requests.get(f"{url}/api/ps", timeout=30).json()["models"]
    write_json("results/serving_example.json", {
        "sample_id": row["sample_id"], "endpoint": "POST /api/chat",
        "ollama_version": requests.get(f"{url}/api/version", timeout=30).json()["version"],
        "requests": [request for request, _ in calls],
        "responses": [body["message"]["content"] for _, body in calls],
        "note_json": answer["output"], "note": validate_strict(answer["output"]),
        "strict_json": validate_strict(answer["output"]) is not None,
        "stopped_cleanly": not answer["truncated"], "output_tokens": answer["output_tokens"], **speed,
        "loaded_size_mib": round(loaded[0]["size"] / 2**20), "loaded_vram_mib": round(loaded[0]["size_vram"] / 2**20),
        "pytorch_4bit_output": pytorch["output"],
        "same_text_as_pytorch": pytorch["output"].strip() == answer["output"].strip()})
    print(answer["output"])
