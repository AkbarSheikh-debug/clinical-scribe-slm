"""Query the quantized model through a local Ollama server.

    ollama create clinical-scribe -f deploy/Modelfile
    python scripts/08_serve.py            # one example request, saved with its response
    python scripts/08_serve.py --all      # every test example, to measure the cost of quantization
"""
import _path  # noqa: F401
import argparse
import os
import time
from statistics import median

import requests

from scribe.prompts import build_messages
from scribe.schema import validate_strict
from scribe.utils import load_config, read_json, read_jsonl, write_json, write_jsonl

parser = argparse.ArgumentParser()
parser.add_argument("--all", action="store_true")
parser.add_argument("--sample", help="sample_id for the single request (default: shortest test dialogue)")
args = parser.parse_args()

cfg = load_config()
url = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
rows = read_jsonl(f"{cfg['paths']['data']}/test.jsonl")


def ask(dialogue):
    request = {
        "model": cfg["export"]["ollama_model"], "messages": build_messages(dialogue), "stream": False,
        "options": {"temperature": 0, "num_ctx": cfg["export"]["num_ctx"],
                    "num_predict": cfg["inference"]["max_new_tokens"], "seed": cfg["seed"], "repeat_penalty": cfg["inference"]["repeat_penalty"],
                    "repeat_last_n": cfg["inference"]["repeat_last_n"]},
    }
    start = time.time()
    response = requests.post(f"{url}/api/chat", json=request, timeout=600)
    response.raise_for_status()
    return request, response.json(), time.time() - start


def speeds(body):
    return {"prompt_tokens": body["prompt_eval_count"], "output_tokens": body["eval_count"],
            "output_tokens_per_second": round(body["eval_count"] / (body["eval_duration"] / 1e9), 1)}


ask(rows[0]["dialogue"][:200])  # load the model first so timings exclude start-up
if args.all:
    preds, timing = [], []
    for number, row in enumerate(rows, start=1):
        _, body, seconds = ask(row["dialogue"])
        preds.append({"sample_id": row["sample_id"], "output": body["message"]["content"],
                      "output_tokens": body["eval_count"], "truncated": body["done_reason"] != "stop"})
        timing.append({"seconds": seconds, **speeds(body)})
        if number % 20 == 0:
            print(f"{number}/{len(rows)}", flush=True)
    write_jsonl("results/predictions/test_gguf.jsonl", preds)
    write_json("results/predictions/test_gguf_speed.json", {
        "median_seconds_per_note": round(median(t["seconds"] for t in timing), 2),
        "median_output_tokens_per_second": round(median(t["output_tokens_per_second"] for t in timing), 1)})
else:
    row = next((r for r in rows if r["sample_id"] == args.sample), None) or min(rows, key=lambda r: len(r["dialogue"]))
    request, body, seconds = ask(row["dialogue"])
    selected = read_json("results/eval_valid.json")["selection"]["selected"]
    pytorch = next(p for p in read_jsonl(f"results/predictions/test_{selected}.jsonl") if p["sample_id"] == row["sample_id"])
    loaded = requests.get(f"{url}/api/ps", timeout=30).json()["models"]
    answer = body["message"]["content"]
    write_json("results/serving_example.json", {
        "sample_id": row["sample_id"], "endpoint": "POST /api/chat",
        "ollama_version": requests.get(f"{url}/api/version", timeout=30).json()["version"],
        "request": request, "response": answer, "note": validate_strict(answer),
        "strict_json": validate_strict(answer) is not None, "stopped_cleanly": body["done_reason"] == "stop",
        "seconds": round(seconds, 2), **speeds(body),
        "loaded_size_mib": round(loaded[0]["size"] / 2**20), "loaded_vram_mib": round(loaded[0]["size_vram"] / 2**20),
        "pytorch_4bit_output": pytorch["output"], "same_text_as_pytorch": pytorch["output"].strip() == answer.strip()})
    print(answer)
