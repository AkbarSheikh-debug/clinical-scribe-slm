"""Preference training (DPO) against invented facts, on top of an already fine-tuned adapter.

The adapter writes several notes for each training conversation. Where the transcript-support rules
remove something from a note, the cleaned note is preferred and the original is rejected. Only
training conversations are used.

    python scripts/10_preference.py --from-run combined_s42 --run dpo_s42
"""
import _path  # noqa: F401
import argparse
import json
import shutil
import time

from unsloth import FastLanguageModel  # import before trl/transformers

import torch
from datasets import Dataset
from transformers import LogitsProcessorList
from trl import DPOConfig, DPOTrainer

from scribe.generation import RecentRepetitionPenalty
from scribe.grounding import ground_note, remove_unheard_denials
from scribe.prompts import render
from scribe.schema import FIELDS, MISSING, to_json, validate_strict
from scribe.utils import ROOT, apply_overrides, load_config, read_jsonl, seed_everything, write_json, write_jsonl

parser = argparse.ArgumentParser()
parser.add_argument("--from-run", required=True, help="adapter to start from: models/adapter_<name>")
parser.add_argument("--run", required=True)
parser.add_argument("--set", action="append", help="override a config value, as in 03_train.py")
args = parser.parse_args()

cfg = apply_overrides(load_config(), args.set)
seed_everything(cfg["seed"])
options, inference = cfg["preference"], cfg["inference"]
sections = cfg["mode"] == "sections"
prompt_name = cfg.get("prompt", "v1")
source = ROOT / cfg["paths"]["models"] / f"adapter_{args.from_run}"

model, tokenizer = FastLanguageModel.from_pretrained(
    str(source), max_seq_length=cfg["export"]["num_ctx"], load_in_4bit=cfg["model"]["load_in_4bit"])
end_token = tokenizer.convert_tokens_to_ids("<|im_end|>")


def parse(text, field):
    """The model's answer as a five-field note, or None."""
    if not field:
        return validate_strict(text)
    try:
        value = json.loads(text)[field]
    except (json.JSONDecodeError, KeyError, TypeError):
        return None
    return {**dict.fromkeys(FIELDS, MISSING), field: value} if isinstance(value, str) and value.strip() else None


def cleaned(note, dialogue):
    note, _ = ground_note(note, dialogue)
    return remove_unheard_denials(note, dialogue)[0]


def completion(dialogue, note, field):
    """The text after the prompt, exactly as supervised training saw it."""
    prompt = render(tokenizer, dialogue, prompt=prompt_name, field=field)
    full = render(tokenizer, dialogue, note, prompt_name, field)
    assert full.startswith(prompt)
    return prompt, full[len(prompt):].rstrip("\n")


# 1. Sample notes for the training conversations and keep the ones the rules had to change.
FastLanguageModel.for_inference(model)
tokenizer.padding_side = "left"
rows = read_jsonl(f"{cfg['paths']['data']}/train.jsonl")
jobs = [(row, field) for row in rows for field in (FIELDS if sections else [None])]
processors = LogitsProcessorList([RecentRepetitionPenalty(inference["repeat_penalty"], inference["repeat_last_n"])])
saved = ROOT / f"results/ablation/{args.run}/pairs.jsonl"
pairs, sampled = {}, 0
if saved.exists():  # sampling is the slow part; reuse it after an interrupted run
    pairs = {(p["prompt"], p["rejected"]): p for p in read_jsonl(f"results/ablation/{args.run}/pairs.jsonl")}
    sampled, jobs = len(jobs) * options["samples"], []
for first in range(0, len(jobs), inference["batch_size"]):
    batch = jobs[first:first + inference["batch_size"]]
    inputs = tokenizer([render(tokenizer, r["dialogue"], prompt=prompt_name, field=f) for r, f in batch],
                       return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    with torch.inference_mode():
        outputs = model.generate(
            **inputs, max_new_tokens=inference["max_new_tokens"], logits_processor=processors, do_sample=True,
            temperature=options["temperature"], top_p=0.95, num_return_sequences=options["samples"],
            repetition_penalty=1.0, eos_token_id=end_token, pad_token_id=tokenizer.pad_token_id)
    for number, tokens in enumerate(outputs[:, inputs["input_ids"].shape[1]:].tolist()):
        row, field = batch[number // options["samples"]]
        sampled += 1
        note = parse(tokenizer.decode(tokens[:tokens.index(end_token)]), field) if end_token in tokens else None
        if note is None:
            continue
        better = cleaned(note, row["dialogue"])
        if better == note or (field and better[field] == MISSING):
            continue
        prompt, chosen = completion(row["dialogue"], better, field)
        rejected = completion(row["dialogue"], note, field)[1]
        pairs[prompt, rejected] = {"prompt": prompt, "chosen": chosen, "rejected": rejected}
    print(f"sampled {sampled}, preference pairs {len(pairs)}", flush=True)
assert len(pairs) >= 10, "too few pairs to train on"

write_jsonl(f"results/ablation/{args.run}/pairs.jsonl", list(pairs.values()))

# 2. Continue training the adapter. DPOTrainer keeps a frozen copy of it, named "ref", as the reference.
FastLanguageModel.for_training(model)
for name, parameter in model.named_parameters():
    parameter.requires_grad = "lora_" in name and ".default." in name
tokenizer.padding_side = "right"

trainer = DPOTrainer(
    model=model, processing_class=tokenizer, train_dataset=Dataset.from_list(list(pairs.values())),
    args=DPOConfig(
        output_dir=str(ROOT / cfg["paths"]["models"] / f"checkpoints_{args.run}"), beta=options["beta"],
        per_device_train_batch_size=1, gradient_accumulation_steps=4, num_train_epochs=options["epochs"],
        learning_rate=options["learning_rate"], lr_scheduler_type="cosine", warmup_steps=2,
        optim=cfg["training"]["optimizer"], max_length=None, bf16=True, gradient_checkpointing=True,
        save_strategy="no", logging_steps=1, seed=cfg["seed"], report_to="none"))
torch.cuda.reset_peak_memory_stats()
start = time.time()
trainer.train()
seconds = time.time() - start

target = ROOT / cfg["paths"]["models"] / f"adapter_{args.run}"
model.save_pretrained(target, selected_adapters=["default"])
tokenizer.save_pretrained(target)
shutil.rmtree(target / "ref", ignore_errors=True)
history = [h for h in trainer.state.log_history if "loss" in h]
write_json(f"results/ablation/{args.run}/training.json", {
    "base_model": cfg["model"]["name"], "start_adapter": args.from_run, "method": "DPO",
    "pairs": len(pairs), "sampled_notes": sampled, "preference": options, "best_epoch": options["epochs"],
    "training_seconds": round(seconds, 1), "first_loss": history[0]["loss"], "last_loss": history[-1]["loss"],
    "peak_vram_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2)})
print(f"DPO done: {len(pairs)} pairs, {seconds:.0f}s")
