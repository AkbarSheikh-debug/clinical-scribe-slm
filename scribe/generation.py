"""Model loading and greedy decoding shared by evaluation and the decoding sweep."""
import json
import time

from unsloth import FastLanguageModel  # import before transformers

import torch
from transformers import LogitsProcessor, LogitsProcessorList

from scribe.prompts import render
from scribe.schema import FIELDS, to_json
from scribe.utils import ROOT


class RecentRepetitionPenalty(LogitsProcessor):
    """Repetition penalty over the last `window` tokens only.

    The built-in Hugging Face penalty also covers the whole prompt, which would discourage
    copying drug names and doses from the conversation. This version matches the
    repeat_penalty / repeat_last_n options of llama.cpp and Ollama, so serving behaves alike.
    """

    def __init__(self, penalty, window):
        self.penalty, self.window = penalty, window

    def __call__(self, input_ids, scores):
        recent = input_ids[:, -self.window:]
        values = scores.gather(1, recent)
        values = torch.where(values > 0, values / self.penalty, values * self.penalty)
        return scores.scatter(1, recent, values)


def load_model(cfg, name):
    """Load the base model or one of the fine-tuned adapters for inference."""
    source = cfg["model"]["name"] if name == "base" else str(ROOT / cfg["paths"]["models"] / f"adapter_{name}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        source, max_seq_length=cfg["export"]["num_ctx"], load_in_4bit=cfg["model"]["load_in_4bit"])
    FastLanguageModel.for_inference(model)
    tokenizer.padding_side = "left"  # generation continues from the right-hand end
    return model, tokenizer


def merge_sections(parts):
    """Join five one-field answers into one note. A part that cannot be read makes the note invalid."""
    try:
        note = {field: json.loads(part["output"])[field] for field, part in zip(FIELDS, parts)}
        assert all(isinstance(value, str) for value in note.values())
        output = to_json(note)
    except (json.JSONDecodeError, KeyError, TypeError, AssertionError):
        output = "\n".join(part["output"] for part in parts)
    return {"output": output, "output_tokens": sum(p["output_tokens"] for p in parts),
            "truncated": any(p["truncated"] for p in parts)}


def generate(model, tokenizer, rows, cfg, penalty=None, window=None):
    """Greedy decoding of every row. Returns (predictions in row order, seconds).

    In "sections" mode each row takes one call per field and the answers are merged into one note.
    """
    options = cfg["inference"]
    penalty = options["repeat_penalty"] if penalty is None else penalty
    window = options["repeat_last_n"] if window is None else window
    processors = LogitsProcessorList([RecentRepetitionPenalty(penalty, window)] if penalty != 1.0 else [])
    end_token = tokenizer.convert_tokens_to_ids("<|im_end|>")
    fields = FIELDS if cfg.get("mode") == "sections" else [None]

    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["dialogue"]))  # similar lengths together
    jobs = [(i, field) for i in order for field in fields]
    answers = {}
    start = time.time()
    for first in range(0, len(jobs), options["batch_size"]):
        batch = jobs[first:first + options["batch_size"]]
        inputs = tokenizer([render(tokenizer, rows[i]["dialogue"], prompt=cfg.get("prompt", "v1"), field=field)
                            for i, field in batch], return_tensors="pt", padding=True,
                           add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            outputs = model.generate(
                **inputs, max_new_tokens=options["max_new_tokens"], logits_processor=processors,
                do_sample=False, temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
                eos_token_id=end_token, pad_token_id=tokenizer.pad_token_id)
        for job, tokens in zip(batch, outputs[:, inputs["input_ids"].shape[1]:].tolist()):
            finished = end_token in tokens
            tokens = tokens[:tokens.index(end_token)] if finished else tokens
            answers[job] = {"output": tokenizer.decode(tokens), "output_tokens": len(tokens),
                            "truncated": not finished}
        print(f"{min(first + options['batch_size'], len(jobs))}/{len(jobs)}", flush=True)
    seconds = time.time() - start

    results = []
    for i, row in enumerate(rows):
        parts = [answers[i, field] for field in fields]
        results.append({"sample_id": row["sample_id"], **(merge_sections(parts) if fields[0] else parts[0])})
    return results, seconds
